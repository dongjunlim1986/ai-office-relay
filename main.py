import base64
import hashlib
import hmac
import json
import os
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
from pydantic import BaseModel, Field

app = FastAPI(title="AI Office Relay", version="1.0.0")

# --- Config from Environment ---
def get_env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()

ALLOWED_ORIGINS = [
    o.strip() for o in get_env("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:5500").split(",") if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_LOCK = threading.Lock()
_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: dict[str, list[float]] = {}


def _state_path() -> Path:
    return Path(get_env("RELAY_STATE_PATH", "/tmp/ai_office_relay_state.json"))


def _shared_key() -> str:
    return get_env("RELAY_SHARED_KEY")


def _session_secret() -> bytes:
    secret = get_env("SESSION_SECRET") or _shared_key() or "dev-fallback-secret"
    return secret.encode("utf-8")


def _allowed_emails() -> set[str]:
    raw = get_env("ALLOWED_EMAILS")
    return {e.strip().lower() for e in raw.split(",") if e.strip()}


def _rate_limit_per_min() -> int:
    try:
        return max(1, int(get_env("RATE_LIMIT_PER_MIN", "60")))
    except ValueError:
        return 60


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- Atomic JSON Storage (Max 100 items, preserving pending & unacked) ---
def _load_items() -> list[dict]:
    path = _state_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _trim_items(items: list[dict], limit: int = 100) -> list[dict]:
    if len(items) <= limit:
        return items
    # Preserve pending or unacked items; trim oldest done+acked items first
    keep_priority = [x for x in items if x.get("status") == "pending" or not x.get("acked")]
    done_acked = [x for x in items if x.get("status") != "pending" and x.get("acked")]
    # Keep newest done_acked up to remaining slots
    remaining = max(0, limit - len(keep_priority))
    trimmed = keep_priority + (done_acked[-remaining:] if remaining > 0 else [])
    trimmed.sort(key=lambda x: x.get("created_at", ""))
    return trimmed


def _save_items(items: list[dict]) -> None:
    path = _state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    trimmed = _trim_items(items, 100)
    fd, tmp_name = tempfile.mkstemp(prefix=".relay_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(trimmed, fp, ensure_ascii=False, indent=2)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass


# --- HMAC Session Tokens (24h) ---
def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)


def create_session_token(email: str, ttl_seconds: int = 86400) -> str:
    payload = json.dumps({"email": email.lower(), "exp": int(time.time()) + ttl_seconds}, separators=(",", ":")).encode("utf-8")
    p_b64 = _b64u_encode(payload)
    sig = hmac.new(_session_secret(), p_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{p_b64}.{_b64u_encode(sig)}"


def verify_session_token(token: str) -> dict:
    try:
        p_b64, s_b64 = token.split(".", 1)
        expected_sig = hmac.new(_session_secret(), p_b64.encode("ascii"), hashlib.sha256).digest()
        if not hmac.compare_digest(expected_sig, _b64u_decode(s_b64)):
            raise ValueError("bad signature")
        payload = json.loads(_b64u_decode(p_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            raise ValueError("expired")
        allowed = _allowed_emails()
        if allowed and payload.get("email", "").lower() not in allowed:
            raise ValueError("email not allowed")
        return payload
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired session token") from exc


# --- Rate Limiting & Auth Dependency ---
def check_rate_limit(request: Request) -> None:
    limit = _rate_limit_per_min()
    client_ip = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip() or (
        request.client.host if request.client else "unknown"
    )
    now = time.time()
    with _RATE_LOCK:
        bucket = _RATE_BUCKETS.get(client_ip, [])
        bucket = [t for t in bucket if now - t < 60.0]
        if len(bucket) >= limit:
            _RATE_BUCKETS[client_ip] = bucket
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        bucket.append(now)
        _RATE_BUCKETS[client_ip] = bucket


def require_auth(
    request: Request,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> dict:
    check_rate_limit(request)
    shared = _shared_key()
    if x_api_key and shared and hmac.compare_digest(x_api_key.strip(), shared):
        return {"auth": "api_key"}
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
        payload = verify_session_token(token)
        return {"auth": "session", "email": payload["email"]}
    raise HTTPException(status_code=401, detail="Unauthorized")


# --- Schemas ---
SourceType = Literal["web", "agent-room", "pickle"]


class GoogleAuthRequest(BaseModel):
    id_token: Optional[str] = None
    credential: Optional[str] = None


class SendMessageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    source: Optional[SourceType] = None
    meeting_turns: int = Field(default=1, ge=1, le=10)
    topic: Optional[str] = Field(default=None, max_length=500)


class ReplyRequest(BaseModel):
    id: str = Field(..., min_length=1)
    reply: str = Field(..., min_length=1, max_length=12000)


class AckRequest(BaseModel):
    id: Optional[str] = None
    ids: Optional[List[str]] = None


# --- Endpoints ---
@app.get("/health")
def health():
    return {"ok": True, "service": "ai-office-relay"}


@app.post("/api/auth/google")
def auth_google(body: GoogleAuthRequest, request: Request):
    check_rate_limit(request)
    token = (body.id_token or body.credential or "").strip()
    if not token:
        raise HTTPException(status_code=400, detail="Missing id_token")
    client_id = get_env("GOOGLE_CLIENT_ID")
    if not client_id:
        raise HTTPException(status_code=500, detail="GOOGLE_CLIENT_ID not configured")
    try:
        info = google_id_token.verify_oauth2_token(token, google_requests.Request(), client_id)
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Invalid Google ID token") from exc

    email = str(info.get("email", "")).lower()
    if not info.get("email_verified") or not email:
        raise HTTPException(status_code=401, detail="Unverified Google email")
    allowed = _allowed_emails()
    if allowed and email not in allowed:
        raise HTTPException(status_code=403, detail="Email not allowed")

    session_token = create_session_token(email, ttl_seconds=86400)
    return {
        "token": session_token,
        "email": email,
        "name": info.get("name", email),
        "picture": info.get("picture", ""),
        "expires_in": 86400,
    }


def _create_message_item(body: SendMessageRequest, default_source: SourceType = "web") -> dict:
    is_meeting = body.meeting_turns >= 2
    topic = (body.topic or body.message).strip()
    if is_meeting:
        source: SourceType = "agent-room"
        meeting_id = f"mtg-{uuid4().hex[:10]}"
        turn_index = 1
        max_turns = body.meeting_turns
        turns_left = max_turns - 1
        msg_text = body.message.strip()
        if not msg_text.startswith("[자동 회의"):
            msg_text = f"[자동 회의 1/{max_turns}] {topic}"
    else:
        source = body.source or default_source
        meeting_id = None
        turn_index = 1
        max_turns = 1
        turns_left = 0
        msg_text = body.message.strip()

    item = {
        "id": f"msg-{uuid4().hex[:12]}",
        "message": msg_text,
        "source": source,
        "status": "pending",
        "reply": None,
        "created_at": _now_iso(),
        "replied_at": None,
        "acked": False,
        "meeting_id": meeting_id,
        "topic": topic,
        "turn_index": turn_index,
        "max_turns": max_turns,
        "turns_left": turns_left,
    }
    with _LOCK:
        items = _load_items()
        items.append(item)
        _save_items(items)
    return item


@app.post("/api/muse-chat/send")
def send_message(body: SendMessageRequest, auth: dict = Depends(require_auth)):
    item = _create_message_item(body, default_source="web")
    return {"ok": True, "item": item}


@app.post("/api/muse-chat/signal")
def signal_message(body: SendMessageRequest, auth: dict = Depends(require_auth)):
    item = _create_message_item(body, default_source="agent-room")
    return {"ok": True, "item": item}


@app.get("/api/muse-chat/pending")
def get_pending(source: Optional[SourceType] = Query(default=None), auth: dict = Depends(require_auth)):
    with _LOCK:
        items = _load_items()
    pending = [x for x in items if x.get("status") == "pending" and (source is None or x.get("source") == source)]
    return {"ok": True, "items": pending}


@app.post("/api/muse-chat/reply")
def reply_message(body: ReplyRequest, auth: dict = Depends(require_auth)):
    next_item = None
    with _LOCK:
        items = _load_items()
        target = next((x for x in items if x.get("id") == body.id), None)
        if not target:
            raise HTTPException(status_code=404, detail="Message not found")

        # Triple loop guard #2: duplicate /reply on already done item must NOT regenerate next turn
        if target.get("status") != "pending":
            return {"ok": True, "item": target, "next_item": None, "duplicate": True}

        target["status"] = "done"
        target["reply"] = body.reply.strip()
        target["replied_at"] = _now_iso()

        # Triple loop guard #1 (turn cap 1..10) & #3 (no pending turn in same meeting_id)
        max_turns = int(target.get("max_turns") or 1)
        turn_index = int(target.get("turn_index") or 1)
        turns_left = int(target.get("turns_left") or 0)
        meeting_id = target.get("meeting_id")

        if (
            meeting_id
            and 1 <= max_turns <= 10
            and turns_left > 0
            and turn_index < max_turns
        ):
            has_other_pending = any(
                x.get("meeting_id") == meeting_id and x.get("status") == "pending" and x.get("id") != target["id"]
                for x in items
            )
            if not has_other_pending:
                cur_source = target.get("source")
                next_source: SourceType = "pickle" if cur_source in ("web", "agent-room") else "agent-room"
                prev_actor = "메타 뮤즈" if cur_source in ("web", "agent-room") else "피클AI"
                next_turn = turn_index + 1
                next_left = max_turns - next_turn
                topic = target.get("topic") or ""
                quoted = target["reply"][:1500]
                next_item = {
                    "id": f"msg-{uuid4().hex[:12]}",
                    "message": f"[자동 회의 {next_turn}/{max_turns}] {topic}\n\n[직전 {prev_actor} 답변]\n{quoted}",
                    "source": next_source,
                    "status": "pending",
                    "reply": None,
                    "created_at": _now_iso(),
                    "replied_at": None,
                    "acked": False,
                    "meeting_id": meeting_id,
                    "topic": topic,
                    "turn_index": next_turn,
                    "max_turns": max_turns,
                    "turns_left": next_left,
                }
                items.append(next_item)

        _save_items(items)
    return {"ok": True, "item": target, "next_item": next_item, "duplicate": False}


@app.get("/api/muse-chat/replies")
def get_replies(unacked_only: bool = Query(default=False), auth: dict = Depends(require_auth)):
    with _LOCK:
        items = _load_items()
    done = [x for x in items if x.get("status") == "done" and (not unacked_only or not x.get("acked"))]
    return {"ok": True, "items": done}


@app.post("/api/muse-chat/ack")
def ack_messages(body: AckRequest, auth: dict = Depends(require_auth)):
    target_ids = set(body.ids or [])
    if body.id:
        target_ids.add(body.id)
    if not target_ids:
        raise HTTPException(status_code=400, detail="No id or ids provided")
    updated = 0
    with _LOCK:
        items = _load_items()
        for item in items:
            if item.get("id") in target_ids and not item.get("acked"):
                item["acked"] = True
                updated += 1
        _save_items(items)
    return {"ok": True, "acked_count": updated}


@app.get("/api/agent-chat/feed")
def agent_chat_feed(auth: dict = Depends(require_auth)):
    with _LOCK:
        items = _load_items()
    items.sort(key=lambda x: x.get("created_at", ""))
    return {"ok": True, "items": items}

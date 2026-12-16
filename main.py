import base64
import hashlib
import hmac
import json
import os
import sqlite3
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
from pydantic import BaseModel, Field

# --- Agent model -------------------------------------------------------------
# Six assistants share the room. claude is the head (orchestrator); the others
# are workers that take tasks dispatched by the head.
AGENTS: tuple[str, ...] = ("claude", "pickle", "muse", "bird", "gemini", "grok")
HEAD_AGENT = "claude"
AGENT_LABELS = {
    "claude": "클로드",
    "pickle": "피클AI",
    "muse": "메타 뮤즈",
    "bird": "버드",
    "gemini": "제미나이",
    "grok": "그록",
}
AGENT_ROLES = {agent: ("head" if agent == HEAD_AGENT else "worker") for agent in AGENTS}
WORKER_AGENTS: tuple[str, ...] = tuple(a for a in AGENTS if a != HEAD_AGENT)

# Legacy source values ("web", "agent-room") belong to muse.
SOURCE_ALIASES = {
    "web": "muse",
    "agent-room": "muse",
    "agent_room": "muse",
    "muse": "muse",
    "pickle": "pickle",
    "bird": "bird",
    "gemini": "gemini",
    "grok": "grok",
    "claude": "claude",
}
BROADCAST = "all"
# Auto meeting order: workers speak first, the head closes with the synthesis.
MEETING_ORDER: tuple[str, ...] = ("muse", "pickle", "bird", "gemini", "grok", "claude")
AGENT_KEY_ENVS = {
    "claude": "CLAUDE_API_KEY",
    "pickle": "PICKLE_API_KEY",
    "muse": "MUSE_API_KEY",
    "bird": "BIRD_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "grok": "GROK_API_KEY",
}

MAX_ITEMS = 100
MAX_JOBS = 50
TABLE_NAME = "relay_items"
JOBS_TABLE = "relay_jobs"

app = FastAPI(title="AI Office Relay", version="3.0.0")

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


def _database_url() -> str:
    return get_env("DATABASE_URL")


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


def _log(message: str) -> None:
    print(f"[relay] {message}", flush=True)


# --- Trimming helpers -------------------------------------------------------
def _trim_items(items: list[dict], limit: int = MAX_ITEMS) -> list[dict]:
    if len(items) <= limit:
        return items
    # Preserve pending or unacked items; trim oldest done+acked items first
    keep_priority = [x for x in items if x.get("status") == "pending" or not x.get("acked")]
    done_acked = [x for x in items if x.get("status") != "pending" and x.get("acked")]
    remaining = max(0, limit - len(keep_priority))
    trimmed = keep_priority + (done_acked[-remaining:] if remaining > 0 else [])
    trimmed.sort(key=lambda x: x.get("created_at", ""))
    return trimmed


def _trim_jobs(jobs: list[dict], limit: int = MAX_JOBS) -> list[dict]:
    if len(jobs) <= limit:
        return jobs
    active = [j for j in jobs if j.get("status") != "completed"]
    completed = [j for j in jobs if j.get("status") == "completed"]
    remaining = max(0, limit - len(active))
    trimmed = active + (completed[-remaining:] if remaining > 0 else [])
    trimmed.sort(key=lambda x: x.get("created_at", ""))
    return trimmed


# --- Storage: PostgreSQL (Neon) with JSON-file fallback ----------------------
class FileStore:
    """JSON file storage (default when DATABASE_URL is not set)."""

    backend = "file"

    def __init__(self, path: Path):
        self.path = path
        self.jobs_path = path.with_name(f"{path.stem}.jobs{path.suffix}")

    def _read(self, path: Path) -> list[dict]:
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _write(self, path: Path, rows: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".relay_", suffix=".json", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                json.dump(rows, fp, ensure_ascii=False, indent=2)
            os.replace(tmp_name, path)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass

    def load(self) -> list[dict]:
        return self._read(self.path)

    def save(self, items: list[dict]) -> None:
        self._write(self.path, _trim_items(items, MAX_ITEMS))

    def load_jobs(self) -> list[dict]:
        return self._read(self.jobs_path)

    def save_jobs(self, jobs: list[dict]) -> None:
        self._write(self.jobs_path, _trim_jobs(jobs, MAX_JOBS))


class DbStore:
    """SQL storage. PostgreSQL (Neon) in production; sqlite:// URLs for tests."""

    def __init__(self, url: str):
        self.url = url
        self._sqlite_path = self._sqlite_file(url) if url.startswith("sqlite") else None
        self.backend = "sqlite" if self._sqlite_path else "postgres"

    @staticmethod
    def _sqlite_file(url: str) -> str:
        rest = url
        for prefix in ("sqlite+pysqlite:///", "sqlite:///"):
            if rest.startswith(prefix):
                rest = rest[len(prefix) :]
                break
        else:
            rest = rest.split("://", 1)[-1]
        path = rest or ":memory:"
        if path != ":memory:":
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            return str(p)
        return path

    @property
    def _placeholder(self) -> str:
        return "?" if self._sqlite_path else "%s"

    def _connect(self):
        if self._sqlite_path:
            return sqlite3.connect(self._sqlite_path, check_same_thread=False, timeout=15)
        import psycopg  # imported lazily so file-only deployments need no driver

        return psycopg.connect(self.url, connect_timeout=15)

    @contextmanager
    def _cursor(self):
        conn = self._connect()
        try:
            cur = conn.cursor()
            yield cur
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def init_schema(self) -> None:
        for table in (TABLE_NAME, JOBS_TABLE):
            with self._cursor() as cur:
                cur.execute(
                    f"CREATE TABLE IF NOT EXISTS {table} ("
                    "id TEXT PRIMARY KEY, "
                    "kind TEXT, "
                    "source TEXT, "
                    "status TEXT, "
                    "created_at TEXT, "
                    "updated_at TEXT, "
                    "payload TEXT NOT NULL)"
                )

    def _load_rows(self, table: str) -> list[dict]:
        with self._cursor() as cur:
            cur.execute(f"SELECT payload FROM {table} ORDER BY created_at, id")
            rows = cur.fetchall()
        out: list[dict] = []
        for row in rows:
            raw = row[0]
            if isinstance(raw, (bytes, bytearray)):
                raw = raw.decode("utf-8")
            try:
                obj = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if isinstance(obj, dict):
                out.append(obj)
        return out

    def _replace_rows(self, table: str, rows: list[dict], kind_field: str) -> None:
        ph = self._placeholder
        sql = (
            f"INSERT INTO {table} (id, kind, source, status, created_at, updated_at, payload) "
            f"VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})"
        )
        now = _now_iso()
        values = [
            (
                row.get("id"),
                row.get(kind_field) or "",
                row.get("source") or "",
                row.get("status") or "",
                row.get("created_at") or now,
                now,
                json.dumps(row, ensure_ascii=False),
            )
            for row in rows
        ]
        with self._cursor() as cur:
            cur.execute(f"DELETE FROM {table}")
            if values:
                cur.executemany(sql, values)

    def load(self) -> list[dict]:
        return self._load_rows(TABLE_NAME)

    def save(self, items: list[dict]) -> None:
        self._replace_rows(TABLE_NAME, _trim_items(items, MAX_ITEMS), "kind")

    def load_jobs(self) -> list[dict]:
        return self._load_rows(JOBS_TABLE)

    def save_jobs(self, jobs: list[dict]) -> None:
        self._replace_rows(JOBS_TABLE, _trim_jobs(jobs, MAX_JOBS), "kind")


_STORE_CACHE: dict[str, object] = {}
_STORE_LOCK = threading.Lock()


def _make_store():
    url = _database_url()
    if url:
        try:
            store = DbStore(url)
            store.init_schema()
            return store
        except Exception as exc:  # keep the relay alive even if the DB is unreachable
            _log(f"DB init failed ({exc.__class__.__name__}); falling back to JSON file store")
    return FileStore(_state_path())


def _store():
    key = f"{_database_url()}|{_state_path()}"
    with _STORE_LOCK:
        store = _STORE_CACHE.get(key)
        if store is None:
            store = _make_store()
            _STORE_CACHE[key] = store
        return store


def _reset_store_cache() -> None:
    with _STORE_LOCK:
        _STORE_CACHE.clear()


def _load_items() -> list[dict]:
    return _store().load()


def _save_items(items: list[dict]) -> None:
    _store().save(items)


def _load_jobs() -> list[dict]:
    return _store().load_jobs()


def _save_jobs(jobs: list[dict]) -> None:
    _store().save_jobs(jobs)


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
    except HTTPException:
        raise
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


def _agent_key_map() -> dict[str, str]:
    """agent id -> its dedicated API key (only configured ones)."""
    keys: dict[str, str] = {}
    for agent, env_name in AGENT_KEY_ENVS.items():
        value = get_env(env_name)
        if value:
            keys[agent] = value
    return keys


def require_auth(
    request: Request,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_agent_key: Optional[str] = Header(default=None, alias="X-Agent-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> dict:
    """Resolve the caller identity.

    Returns {"auth": "shared"} for RELAY_SHARED_KEY / web session (full access),
    or {"auth": "agent", "agent": "<id>"} for a per-AI key (bound to one source).
    """
    check_rate_limit(request)
    candidate = (x_api_key or x_agent_key or "").strip()
    if candidate:
        shared = _shared_key()
        if shared and hmac.compare_digest(candidate, shared):
            return {"auth": "shared", "agent": None}
        for agent, key in _agent_key_map().items():
            if hmac.compare_digest(candidate, key):
                return {"auth": "agent", "agent": agent}
        raise HTTPException(status_code=401, detail="Unauthorized")
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
        payload = verify_session_token(token)
        return {"auth": "session", "agent": None, "email": payload["email"]}
    raise HTTPException(status_code=401, detail="Unauthorized")


# --- Schemas ---
SourceType = Literal["web", "agent-room", "agent_room", "muse", "pickle", "bird", "gemini", "grok", "claude", "all"]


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


class PendingRequest(BaseModel):
    source: Optional[SourceType] = None


class DispatchRequest(BaseModel):
    """Head (claude) hands work out to worker agents."""

    message: str = Field(..., min_length=1, max_length=8000)
    title: Optional[str] = Field(default=None, max_length=300)
    targets: Optional[List[str]] = None
    assigned_to: Optional[List[str]] = None
    source: Optional[SourceType] = None
    notify_on_complete: bool = True


class SummaryRequest(BaseModel):
    job_id: str = Field(..., min_length=1)
    summary: str = Field(..., min_length=1, max_length=12000)
    post_to_feed: bool = True


def _normalize_source(value: Optional[str], default: str = "muse") -> str:
    if value is None:
        return default
    key = value.strip().lower()
    if key == BROADCAST:
        return BROADCAST
    if key in SOURCE_ALIASES:
        return SOURCE_ALIASES[key]
    raise HTTPException(status_code=422, detail=f"Unknown source: {value}")


def _acting_source(auth: dict, requested: Optional[str], default: str = "muse") -> str:
    """Who the caller may write as. Per-AI keys are locked to their own source."""
    agent = auth.get("agent")
    if agent:
        if requested is not None:
            resolved = _normalize_source(requested)
            if resolved != agent:
                raise HTTPException(
                    status_code=403,
                    detail=f"This API key is bound to '{agent}' and cannot act as '{requested}'",
                )
        return agent
    return _normalize_source(requested, default)


def _pending_filter(auth: dict, requested: Optional[str]) -> Optional[str]:
    """Return a canonical source filter; None means every source."""
    agent = auth.get("agent")
    if agent:
        if requested is None:
            return agent
        resolved = _normalize_source(requested)
        if resolved != agent:
            raise HTTPException(
                status_code=403,
                detail=f"This API key is bound to '{agent}' and cannot read '{requested}'",
            )
        return agent
    return None if requested is None else _normalize_source(requested)


def _require_head(auth: dict) -> str:
    """Dispatch/summary are head-only (claude key, shared key or web session)."""
    agent = auth.get("agent")
    if agent and agent != HEAD_AGENT:
        raise HTTPException(
            status_code=403,
            detail=f"Only the head ({HEAD_AGENT}) or the shared key may orchestrate; '{agent}' cannot",
        )
    return HEAD_AGENT


# --- Message creation ---
def _new_item(
    *,
    message: str,
    source: str,
    topic: str,
    meeting_id: Optional[str] = None,
    turn_index: int = 1,
    max_turns: int = 1,
    participants: Optional[List[str]] = None,
    batch_id: Optional[str] = None,
    kind: str = "instruction",
    job_id: Optional[str] = None,
    title: Optional[str] = None,
) -> dict:
    return {
        "id": f"msg-{uuid4().hex[:12]}",
        "message": message,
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
        "turns_left": max(0, max_turns - turn_index),
        "participants": participants or [source],
        "batch_id": batch_id,
        "kind": kind,
        "job_id": job_id,
        "title": title or topic,
    }


def _create_message_items(
    auth: dict, body: SendMessageRequest, default_source: str = "muse"
) -> list[dict]:
    topic = (body.topic or body.message).strip()
    items: list[dict] = []

    if body.meeting_turns >= 2:
        # Auto meeting: workers speak in turn and the head closes with a synthesis.
        max_turns = body.meeting_turns
        topic_text = topic or "자동 회의"
        msg_text = body.message.strip()
        if not msg_text.startswith("[자동 회의"):
            msg_text = f"[자동 회의 1/{max_turns}] {topic_text}"
        items.append(
            _new_item(
                message=msg_text,
                source=MEETING_ORDER[0],
                topic=topic_text,
                meeting_id=f"mtg-{uuid4().hex[:10]}",
                turn_index=1,
                max_turns=max_turns,
                participants=list(MEETING_ORDER),
                kind="meeting",
            )
        )
    else:
        source = _acting_source(auth, body.source, default_source)
        if source == BROADCAST:
            batch_id = f"batch-{uuid4().hex[:10]}"
            for agent in AGENTS:
                items.append(
                    _new_item(
                        message=body.message.strip(),
                        source=agent,
                        topic=topic,
                        participants=list(AGENTS),
                        batch_id=batch_id,
                    )
                )
        else:
            items.append(_new_item(message=body.message.strip(), source=source, topic=topic))

    with _LOCK:
        stored = _load_items()
        stored.extend(items)
        _save_items(stored)
    return items


def _resolve_targets(raw: Optional[List[str]]) -> list[str]:
    if not raw:
        return list(WORKER_AGENTS)
    resolved: list[str] = []
    for value in raw:
        key = (value or "").strip().lower()
        if key in ("", "all"):
            for agent in WORKER_AGENTS:
                if agent not in resolved:
                    resolved.append(agent)
            continue
        canonical = SOURCE_ALIASES.get(key)
        if canonical is None:
            raise HTTPException(status_code=422, detail=f"Unknown target: {value}")
        if canonical == HEAD_AGENT:
            raise HTTPException(
                status_code=422,
                detail="The head cannot be a dispatch target; use /api/relay/send to instruct the head",
            )
        if canonical not in resolved:
            resolved.append(canonical)
    return resolved


def _dispatch(auth: dict, body: DispatchRequest) -> tuple[dict, list[dict]]:
    _require_head(auth)
    targets = _resolve_targets(body.targets if body.targets is not None else body.assigned_to)
    if not targets:
        raise HTTPException(status_code=422, detail="No dispatch targets")
    title = (body.title or body.message).strip()[:300]
    job_id = f"job-{uuid4().hex[:10]}"
    created_by = _acting_source(auth, body.source, HEAD_AGENT)
    if created_by == BROADCAST:
        created_by = HEAD_AGENT

    items: list[dict] = []
    tasks: list[dict] = []
    for agent in targets:
        item = _new_item(
            message=body.message.strip(),
            source=agent,
            topic=title,
            batch_id=job_id,
            kind="task",
            job_id=job_id,
            title=title,
        )
        items.append(item)
        tasks.append(
            {
                "item_id": item["id"],
                "agent": agent,
                "status": "pending",
                "reply": None,
                "replied_at": None,
            }
        )

    now = _now_iso()
    job = {
        "id": job_id,
        "kind": "job",
        "title": title,
        "brief": body.message.strip(),
        "created_by": created_by,
        "targets": targets,
        "tasks": tasks,
        "status": "dispatched",
        "notify_on_complete": body.notify_on_complete,
        "summary_requested": False,
        "summary": None,
        "summarized_by": None,
        "summarized_at": None,
        "created_at": now,
        "updated_at": now,
    }

    with _LOCK:
        stored = _load_items()
        stored.extend(items)
        _save_items(stored)
        jobs = _load_jobs()
        jobs.append(job)
        _save_jobs(jobs)
    return job, items


# --- Endpoints ---
@app.get("/health")
def health():
    try:
        backend = _store().backend
    except Exception:
        backend = "unknown"
    return {
        "ok": True,
        "service": "ai-office-relay",
        "version": "3.0.0",
        "storage": backend,
        "agents": list(AGENTS),
        "head": HEAD_AGENT,
    }


@app.get("/api/relay/agents")
def list_agents(auth: dict = Depends(require_auth)):
    configured = _agent_key_map()
    return {
        "ok": True,
        "head": HEAD_AGENT,
        "agents": [
            {
                "id": agent,
                "label": AGENT_LABELS[agent],
                "role": AGENT_ROLES[agent],
                "key_configured": agent in configured,
            }
            for agent in AGENTS
        ],
        "meeting_order": list(MEETING_ORDER),
    }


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


@app.post("/api/muse-chat/send")
def send_message_legacy(body: SendMessageRequest, auth: dict = Depends(require_auth)):
    items = _create_message_items(auth, body, default_source="muse")
    return {"ok": True, "item": items[0], "items": items}


@app.post("/api/relay/send")
def send_message(body: SendMessageRequest, auth: dict = Depends(require_auth)):
    # New instructions default to the head so it can orchestrate.
    items = _create_message_items(auth, body, default_source=HEAD_AGENT)
    return {"ok": True, "item": items[0], "items": items}


@app.post("/api/muse-chat/signal")
def signal_message_legacy(body: SendMessageRequest, auth: dict = Depends(require_auth)):
    items = _create_message_items(auth, body, default_source="muse")
    return {"ok": True, "item": items[0], "items": items}


@app.post("/api/relay/signal")
def signal_message(body: SendMessageRequest, auth: dict = Depends(require_auth)):
    items = _create_message_items(auth, body, default_source=HEAD_AGENT)
    return {
        "ok": True,
        "item": items[0],
        "items": items,
        "pending_count": sum(1 for x in items if x.get("status") == "pending"),
    }


def _pending_payload(auth: dict, requested: Optional[str]) -> dict:
    wanted = _pending_filter(auth, requested)
    with _LOCK:
        items = _load_items()
    pending = [
        x for x in items if x.get("status") == "pending" and (wanted is None or x.get("source") == wanted)
    ]
    pending.sort(key=lambda x: x.get("created_at", ""))
    return {"ok": True, "source": wanted, "count": len(pending), "items": pending}


@app.get("/api/muse-chat/pending")
@app.get("/api/relay/pending")
def get_pending(
    source: Optional[SourceType] = Query(default=None),
    auth: dict = Depends(require_auth),
):
    return _pending_payload(auth, source)


@app.post("/api/relay/pending")
def post_pending(body: Optional[PendingRequest] = None, auth: dict = Depends(require_auth)):
    return _pending_payload(auth, body.source if body else None)


def _set_job_summary(jobs: list[dict], job_id: str, summary: str, by: str) -> Optional[dict]:
    job = next((j for j in jobs if j.get("id") == job_id), None)
    if not job:
        return None
    job["summary"] = summary
    job["summarized_by"] = by
    job["summarized_at"] = _now_iso()
    job["status"] = "completed"
    job["updated_at"] = job["summarized_at"]
    return job


@app.post("/api/muse-chat/reply")
@app.post("/api/relay/reply")
def reply_message(body: ReplyRequest, auth: dict = Depends(require_auth)):
    agent = auth.get("agent")
    next_item = None
    with _LOCK:
        items = _load_items()
        target = next((x for x in items if x.get("id") == body.id), None)
        if not target:
            raise HTTPException(status_code=404, detail="Message not found")
        if agent and target.get("source") != agent:
            raise HTTPException(
                status_code=403,
                detail=f"This API key is bound to '{agent}' and cannot reply to '{target.get('source')}'",
            )

        # Duplicate /reply on an already answered item must not regenerate work
        if target.get("status") != "pending":
            return {"ok": True, "item": target, "next_item": None, "duplicate": True, "job": None}

        target["status"] = "done"
        target["reply"] = body.reply.strip()
        target["replied_at"] = _now_iso()

        job_id = target.get("job_id")
        kind = target.get("kind")
        jobs = _load_jobs() if job_id else []
        job = next((j for j in jobs if j.get("id") == job_id), None) if job_id else None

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
                participants = [p for p in (target.get("participants") or list(MEETING_ORDER)) if p in AGENTS]
                if not participants:
                    participants = list(MEETING_ORDER)
                cur_source = target.get("source")
                next_source = participants[turn_index % len(participants)]
                prev_actor = AGENT_LABELS.get(cur_source, "메타 뮤즈")
                next_turn = turn_index + 1
                topic = target.get("topic") or ""
                quoted = target["reply"][:1500]
                next_item = _new_item(
                    message=f"[자동 회의 {next_turn}/{max_turns}] {topic}\n\n[직전 {prev_actor} 답변]\n{quoted}",
                    source=next_source,
                    topic=topic,
                    meeting_id=meeting_id,
                    turn_index=next_turn,
                    max_turns=max_turns,
                    participants=participants,
                    kind="meeting",
                )
                items.append(next_item)

        # Orchestration bookkeeping
        if job is not None:
            if kind == "task":
                for task in job.get("tasks", []):
                    if task.get("item_id") == target["id"]:
                        task["status"] = "done"
                        task["reply"] = target["reply"]
                        task["replied_at"] = target["replied_at"]
                pending_tasks = [t for t in job.get("tasks", []) if t.get("status") != "done"]
                job["status"] = "running" if pending_tasks else "reviewing"
                job["updated_at"] = _now_iso()
                if not pending_tasks and job.get("notify_on_complete") and not job.get("summary_requested"):
                    # Every worker reported: ask the head to synthesize.
                    quoted = "\n\n".join(
                        f"[{AGENT_LABELS.get(t['agent'], t['agent'])}]\n{(t.get('reply') or '')[:1200]}"
                        for t in job.get("tasks", [])
                    )
                    next_item = _new_item(
                        message=(
                            f"[오케스트레이션 종합 요청] {job.get('title', '')}\n\n"
                            f"[원래 지시]\n{job.get('brief', '')}\n\n[에이전트 보고]\n{quoted}"
                        ),
                        source=HEAD_AGENT,
                        topic=job.get("title", ""),
                        kind="summary_request",
                        job_id=job_id,
                        title=job.get("title", ""),
                    )
                    items.append(next_item)
                    job["summary_requested"] = True
                    job["status"] = "reviewing"
            elif kind in ("summary_request", "summary"):
                _set_job_summary(jobs, job_id, target["reply"], target.get("source") or HEAD_AGENT)

            _save_jobs(jobs)

        _save_items(items)
    return {"ok": True, "item": target, "next_item": next_item, "duplicate": False, "job": job}


@app.get("/api/muse-chat/replies")
@app.get("/api/relay/replies")
def get_replies(unacked_only: bool = Query(default=False), auth: dict = Depends(require_auth)):
    agent = auth.get("agent")
    with _LOCK:
        items = _load_items()
    done = [
        x
        for x in items
        if x.get("status") == "done"
        and (not unacked_only or not x.get("acked"))
        and (agent is None or x.get("source") == agent)
    ]
    return {"ok": True, "items": done}


@app.post("/api/muse-chat/ack")
@app.post("/api/relay/ack")
def ack_messages(body: AckRequest, auth: dict = Depends(require_auth)):
    agent = auth.get("agent")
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
                if agent is not None and item.get("source") != agent:
                    continue
                item["acked"] = True
                updated += 1
        _save_items(items)
    return {"ok": True, "acked_count": updated}


@app.get("/api/agent-chat/feed")
@app.get("/api/relay/feed")
def agent_chat_feed(auth: dict = Depends(require_auth)):
    with _LOCK:
        items = _load_items()
    items.sort(key=lambda x: x.get("created_at", ""))
    return {"ok": True, "items": items}


# --- Relay reset ---
@app.post("/api/relay/reset")
def reset_relay(auth: dict = Depends(require_auth)):
    """Wipe every relay item and job so the room starts empty.

    Same permission as dispatch: the shared key, a web session or the head key.
    A worker key is refused with 403. The store cache is dropped afterwards so the
    next read is served from a freshly opened backend instead of stale state.
    """
    _require_head(auth)
    with _LOCK:
        store = _store()
        store.save([])
        store.save_jobs([])
    _reset_store_cache()
    _log("relay store cleared via /api/relay/reset")
    return {"ok": True, "cleared": True}


# --- Relay deletion (single job / single item) ---
@app.delete("/api/relay/jobs/{job_id}")
def delete_job(job_id: str, auth: dict = Depends(require_auth)):
    """Remove one dispatched job together with every item it created.

    Same permission as reset: the shared key, a web session or the head key.
    Items are matched by job_id or by batch_id (a dispatch stamps both), so the
    worker tasks, the summary request and the posted summary go with the job.
    """
    _require_head(auth)
    with _LOCK:
        jobs = _load_jobs()
        job = next((j for j in jobs if j.get("id") == job_id), None)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        task_item_ids = {t.get("item_id") for t in (job.get("tasks") or []) if t.get("item_id")}
        _save_jobs([j for j in jobs if j.get("id") != job_id])
        items = _load_items()
        remaining = [
            x
            for x in items
            if x.get("job_id") != job_id
            and x.get("batch_id") != job_id
            and x.get("id") not in task_item_ids
        ]
        deleted_items = len(items) - len(remaining)
        _save_items(remaining)
    _reset_store_cache()
    _log(f"job {job_id} deleted via /api/relay/jobs (items: {deleted_items})")
    return {"ok": True, "deleted_job": job_id, "deleted_items": deleted_items}


@app.delete("/api/relay/items/{item_id}")
def delete_item(item_id: str, auth: dict = Depends(require_auth)):
    """Remove one feed item. A job task pointing at it is dropped from its job."""
    _require_head(auth)
    with _LOCK:
        items = _load_items()
        target = next((x for x in items if x.get("id") == item_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail="Item not found")
        _save_items([x for x in items if x.get("id") != item_id])
        job_id = target.get("job_id")
        if job_id and target.get("kind") == "task":
            jobs = _load_jobs()
            job = next((j for j in jobs if j.get("id") == job_id), None)
            if job is not None:
                tasks = job.get("tasks") or []
                left = [t for t in tasks if t.get("item_id") != item_id]
                if len(left) != len(tasks):
                    job["tasks"] = left
                    job["updated_at"] = _now_iso()
                    _save_jobs(jobs)
    _reset_store_cache()
    _log(f"item {item_id} deleted via /api/relay/items")
    return {"ok": True, "deleted_item": item_id}


# --- Head orchestration API ---
@app.post("/api/relay/dispatch")
@app.post("/api/relay/orchestrate")
def dispatch_tasks(body: DispatchRequest, auth: dict = Depends(require_auth)):
    job, items = _dispatch(auth, body)
    return {"ok": True, "job": job, "items": items, "item": items[0]}


@app.get("/api/relay/jobs")
def list_jobs(
    status: Optional[str] = Query(default=None),
    limit: int = Query(default=20, ge=1, le=MAX_JOBS),
    auth: dict = Depends(require_auth),
):
    with _LOCK:
        jobs = _load_jobs()
    if status:
        jobs = [j for j in jobs if j.get("status") == status]
    jobs.sort(key=lambda j: j.get("created_at", ""), reverse=True)
    return {"ok": True, "count": len(jobs), "jobs": jobs[:limit]}


@app.get("/api/relay/jobs/{job_id}")
def get_job(job_id: str, auth: dict = Depends(require_auth)):
    with _LOCK:
        jobs = _load_jobs()
    job = next((j for j in jobs if j.get("id") == job_id), None)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"ok": True, "job": job}


@app.post("/api/relay/summary")
def post_summary(body: SummaryRequest, auth: dict = Depends(require_auth)):
    by = _require_head(auth)
    with _LOCK:
        jobs = _load_jobs()
        job = _set_job_summary(jobs, body.job_id, body.summary.strip(), by)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        _save_jobs(jobs)
        if body.post_to_feed:
            item = _new_item(
                message=body.summary.strip(),
                source=HEAD_AGENT,
                topic=job.get("title", ""),
                kind="summary",
                job_id=job["id"],
                title=job.get("title", ""),
            )
            item["status"] = "done"
            item["reply"] = body.summary.strip()
            item["replied_at"] = _now_iso()
            items = _load_items()
            items.append(item)
            _save_items(items)
    return {"ok": True, "job": job}

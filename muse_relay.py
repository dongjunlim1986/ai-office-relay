"""
메타 뮤즈용 AI 비서실 릴레이 헬퍼
환경변수 RELAY_SHARED_KEY 와 AI_OFFICE_RELAY_URL 만 읽어서 사용합니다.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request


def _config():
    key = os.environ.get("RELAY_SHARED_KEY", "").strip()
    base = os.environ.get("AI_OFFICE_RELAY_URL", "").strip().rstrip("/")
    if not key:
        raise RuntimeError("환경변수 RELAY_SHARED_KEY 가 설정되지 않았습니다.")
    if not base:
        raise RuntimeError("환경변수 AI_OFFICE_RELAY_URL 이 설정되지 않았습니다.")
    return base, key


def _req(method: str, path: str, payload: dict | None = None) -> dict:
    base, key = _config()
    url = f"{base}{path}"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {
        "X-API-Key": key,
        "Accept": "application/json",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def signal(message: str, source: str = "agent-room", meeting_turns: int = 1, topic: str | None = None) -> dict:
    payload = {"message": message, "source": source, "meeting_turns": meeting_turns}
    if topic:
        payload["topic"] = topic
    return _req("POST", "/api/muse-chat/signal", payload)


def pending(source: str | None = "agent-room") -> dict:
    qs = f"?source={urllib.parse.quote(source)}" if source else ""
    return _req("GET", f"/api/muse-chat/pending{qs}")


def reply(item_id: str, reply_text: str) -> dict:
    return _req("POST", "/api/muse-chat/reply", {"id": item_id, "reply": reply_text})


def feed() -> dict:
    return _req("GET", "/api/agent-chat/feed")


def main():
    parser = argparse.ArgumentParser(description="Meta Muse AI Office Relay Helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sig = sub.add_parser("signal")
    p_sig.add_argument("message")
    p_sig.add_argument("--source", default="agent-room")
    p_sig.add_argument("--turns", type=int, default=1)
    p_sig.add_argument("--topic", default=None)

    p_pen = sub.add_parser("pending")
    p_pen.add_argument("--source", default="agent-room")

    p_rep = sub.add_parser("reply")
    p_rep.add_argument("id")
    p_rep.add_argument("text")

    sub.add_parser("feed")

    args = parser.parse_args()
    if args.cmd == "signal":
        out = signal(args.message, args.source, args.turns, args.topic)
    elif args.cmd == "pending":
        out = pending(args.source or None)
    elif args.cmd == "reply":
        out = reply(args.id, args.text)
    else:
        out = feed()
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(json.dumps({"ok": False, "error": str(err)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)

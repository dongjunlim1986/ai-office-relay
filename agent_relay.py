"""AI 비서실 릴레이 범용 헬퍼 (claude · pickle · muse · bird · gemini · grok).

사용 예:
    export AI_OFFICE_RELAY_URL=https://<relay-host>
    export CLAUDE_API_KEY=<vault value>       # 각 AI는 자기 키만 갖는다
    python agent_relay.py --agent claude pending
    python agent_relay.py --agent claude dispatch "주말 나들이 후보 조사" --targets pickle,bird
    python agent_relay.py --agent pickle reply <item-id> "조사 결과..."
    python agent_relay.py --agent claude jobs --status reviewing
    python agent_relay.py --agent claude summary <job-id> "최종 종합..."

키 조회 순서: --api-key > {AGENT}_API_KEY > RELAY_SHARED_KEY(관리자용 전체 권한)
값은 절대 코드/문서/커밋에 넣지 말고 환경변수나 금고에서 주입한다.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

AGENTS = ("claude", "pickle", "muse", "bird", "gemini", "grok")
KEY_ENV = {
    "claude": "CLAUDE_API_KEY",
    "pickle": "PICKLE_API_KEY",
    "muse": "MUSE_API_KEY",
    "bird": "BIRD_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "grok": "GROK_API_KEY",
}


def _config(agent: str, api_key: str | None):
    base = os.environ.get("AI_OFFICE_RELAY_URL", "").strip().rstrip("/")
    key = (api_key or os.environ.get(KEY_ENV.get(agent, ""), "") or os.environ.get("RELAY_SHARED_KEY", "")).strip()
    if not base:
        raise RuntimeError("환경변수 AI_OFFICE_RELAY_URL 이 설정되지 않았습니다.")
    if not key:
        raise RuntimeError(f"{KEY_ENV.get(agent, agent + '_API_KEY')} (또는 RELAY_SHARED_KEY) 가 설정되지 않았습니다.")
    return base, key


def _req(agent: str, api_key: str | None, method: str, path: str, payload: dict | None = None) -> dict:
    base, key = _config(agent, api_key)
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"X-API-Key": key, "Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{base}{path}", data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc


def pending(agent, api_key, source=None):
    src = source if source is not None else agent
    qs = f"?source={urllib.parse.quote(src)}" if src and src != "all" else ""
    return _req(agent, api_key, "GET", f"/api/relay/pending{qs}")


def reply(agent, api_key, item_id, text):
    return _req(agent, api_key, "POST", "/api/relay/reply", {"id": item_id, "reply": text})


def say(agent, api_key, message, to=None, turns=1, topic=None):
    payload = {"message": message, "meeting_turns": turns}
    target = to or agent
    if target != "self":
        payload["source"] = target
    if topic:
        payload["topic"] = topic
    return _req(agent, api_key, "POST", "/api/relay/send", payload)


def dispatch(agent, api_key, message, targets=None, title=None, notify=True):
    payload = {"message": message, "notify_on_complete": notify}
    if targets:
        payload["targets"] = [t.strip() for t in targets.split(",") if t.strip()]
    if title:
        payload["title"] = title
    return _req(agent, api_key, "POST", "/api/relay/dispatch", payload)


def jobs(agent, api_key, status=None):
    qs = f"?status={urllib.parse.quote(status)}" if status else ""
    return _req(agent, api_key, "GET", f"/api/relay/jobs{qs}")


def job(agent, api_key, job_id):
    return _req(agent, api_key, "GET", f"/api/relay/jobs/{urllib.parse.quote(job_id)}")


def summary(agent, api_key, job_id, text):
    return _req(agent, api_key, "POST", "/api/relay/summary", {"job_id": job_id, "summary": text})


def feed(agent, api_key):
    return _req(agent, api_key, "GET", "/api/relay/feed")


def build_parser():
    parser = argparse.ArgumentParser(description="AI Office Relay helper (6 assistants)")
    parser.add_argument("--agent", default=os.environ.get("AI_OFFICE_AGENT", "muse"), choices=AGENTS)
    parser.add_argument("--api-key", default=None, help="키 직접 지정(권장하지 않음: 환경변수 사용)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pen = sub.add_parser("pending", help="내 큐 조회")
    p_pen.add_argument("--source", default=None)

    p_rep = sub.add_parser("reply", help="항목에 답장/보고")
    p_rep.add_argument("id")
    p_rep.add_argument("text")

    p_say = sub.add_parser("say", help="메시지 보내기")
    p_say.add_argument("message")
    p_say.add_argument("--to", default=None, help="all | claude | pickle | muse | bird | gemini | grok")
    p_say.add_argument("--turns", type=int, default=1)
    p_say.add_argument("--topic", default=None)

    p_dis = sub.add_parser("dispatch", help="[헤드 전용] 하위 에이전트에게 작업 배분")
    p_dis.add_argument("message")
    p_dis.add_argument("--targets", default=None, help="쉼표 구분 (기본: 모든 워커)")
    p_dis.add_argument("--title", default=None)
    p_dis.add_argument("--no-notify", action="store_true")

    p_jobs = sub.add_parser("jobs", help="오케스트레이션 작업 목록")
    p_jobs.add_argument("--status", default=None, help="dispatched|running|reviewing|completed")

    p_job = sub.add_parser("job", help="작업 상세")
    p_job.add_argument("id")

    p_sum = sub.add_parser("summary", help="[헤드 전용] 작업 최종 종합")
    p_sum.add_argument("id")
    p_sum.add_argument("text")

    sub.add_parser("feed", help="방 전체 대화")
    return parser


def main():
    args = build_parser().parse_args()
    a, k = args.agent, args.api_key
    if args.cmd == "pending":
        out = pending(a, k, args.source)
    elif args.cmd == "reply":
        out = reply(a, k, args.id, args.text)
    elif args.cmd == "say":
        out = say(a, k, args.message, args.to, args.turns, args.topic)
    elif args.cmd == "dispatch":
        out = dispatch(a, k, args.message, args.targets, args.title, not args.no_notify)
    elif args.cmd == "jobs":
        out = jobs(a, k, args.status)
    elif args.cmd == "job":
        out = job(a, k, args.id)
    elif args.cmd == "summary":
        out = summary(a, k, args.id, args.text)
    else:
        out = feed(a, k)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(json.dumps({"ok": False, "error": str(err)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)

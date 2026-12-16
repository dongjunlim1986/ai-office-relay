"""Tests for the 6-assistant room (claude head + pickle / muse / bird / gemini / grok).

Covers: all six agents, per-AI key + source isolation, broadcast,
6-way meeting rotation, head orchestration (dispatch -> worker reports ->
head summary), and PostgreSQL/file storage fallback (items + jobs).
"""
import json
import sqlite3
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

import main as relay

client = TestClient(relay.app)

SHARED = "test-shared-key-32-chars-minimum-len"
SHARED_HEADERS = {"X-API-Key": SHARED}
KEYS = {
    "claude": "claude-agent-key-0001",
    "pickle": "pickle-agent-key-0001",
    "muse": "muse-agent-key-0001",
    "bird": "bird-agent-key-0001",
    "gemini": "gemini-agent-key-0001",
    "grok": "grok-agent-key-0001",
}


def _h(agent):
    return {"X-API-Key": KEYS[agent]}


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("RELAY_STATE_PATH", str(tmp_path / "relay_state.json"))
    monkeypatch.setenv("RELAY_SHARED_KEY", SHARED)
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "test-client-id.apps.googleusercontent.com")
    monkeypatch.setenv("ALLOWED_EMAILS", "owner@example.com")
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "500")
    for name in ("DATABASE_URL", *relay.AGENT_KEY_ENVS.values()):
        monkeypatch.delenv(name, raising=False)
    relay._RATE_BUCKETS.clear()
    relay._reset_store_cache()
    yield
    relay._reset_store_cache()


def _send(source=None, message="안녕", turns=1, headers=None, path="/api/relay/send"):
    payload = {"message": message, "meeting_turns": turns}
    if source is not None:
        payload["source"] = source
    return client.post(path, json=payload, headers=headers or SHARED_HEADERS)


# --- 1. Six agents ----------------------------------------------------------
def test_six_agents_are_listed_with_head_role():
    data = client.get("/api/relay/agents", headers=SHARED_HEADERS).json()
    assert data["head"] == "claude"
    assert [a["id"] for a in data["agents"]] == ["claude", "pickle", "muse", "bird", "gemini", "grok"]
    roles = {a["id"]: a["role"] for a in data["agents"]}
    assert roles["claude"] == "head"
    assert all(roles[a] == "worker" for a in ("pickle", "muse", "bird", "gemini", "grok"))
    assert data["meeting_order"] == ["muse", "pickle", "bird", "gemini", "grok", "claude"]
    assert all(a["key_configured"] is False for a in data["agents"])


def test_bird_gemini_and_grok_receive_and_reply():
    for agent in ("bird", "gemini", "grok"):
        item = _send(agent, f"{agent} 지시").json()["item"]
        assert item["source"] == agent
        assert client.get(f"/api/relay/pending?source={agent}", headers=SHARED_HEADERS).json()["count"] == 1
        rep = client.post("/api/relay/reply", json={"id": item["id"], "reply": f"{agent} 답변"}, headers=SHARED_HEADERS)
        assert rep.status_code == 200

    feed = client.get("/api/relay/feed", headers=SHARED_HEADERS).json()["items"]
    assert [(x["source"], x["reply"]) for x in feed] == [
        ("bird", "bird 답변"),
        ("gemini", "gemini 답변"),
        ("grok", "grok 답변"),
    ]


def test_legacy_source_aliases_map_to_muse():
    assert _send("agent-room", "레거시").json()["item"]["source"] == "muse"
    assert _send("web", "웹").json()["item"]["source"] == "muse"


def test_new_instruction_defaults_to_head_but_legacy_endpoint_keeps_muse():
    # New relay API: unlabelled instruction goes to the head (claude)
    assert _send(None, "새 지시").json()["item"]["source"] == "claude"
    # Legacy muse-chat API keeps its old default
    assert _send(None, "옛 지시", path="/api/muse-chat/send").json()["item"]["source"] == "muse"


def test_post_pending_body_variant_works():
    _send("pickle", "바디 조회")
    r = client.post("/api/relay/pending", json={"source": "pickle"}, headers=SHARED_HEADERS)
    assert r.status_code == 200
    assert r.json()["count"] == 1


# --- 2. Per-AI key + source isolation ---------------------------------------
def test_six_dedicated_keys_are_bound_to_their_own_source(monkeypatch):
    for agent, key in KEYS.items():
        monkeypatch.setenv(relay.AGENT_KEY_ENVS[agent], key)

    for agent in relay.AGENTS:
        assert _send(agent, f"{agent} 지시").status_code == 200

    for agent in relay.AGENTS:
        body = client.get("/api/relay/pending", headers=_h(agent)).json()
        assert body["source"] == agent
        assert body["count"] == 1
        assert body["items"][0]["source"] == agent

    # Reading someone else's queue is refused
    assert client.get("/api/relay/pending?source=muse", headers=_h("pickle")).status_code == 403
    assert client.get("/api/relay/pending?source=all", headers=_h("pickle")).status_code == 403
    assert client.get("/api/relay/pending?source=claude", headers=_h("gemini")).status_code == 403

    # Impersonating another source on send/signal is refused
    assert client.post("/api/relay/send", json={"message": "위장", "source": "muse"}, headers=_h("pickle")).status_code == 403
    assert client.post("/api/relay/signal", json={"message": "위장", "source": "bird"}, headers=_h("claude")).status_code == 403
    assert client.post("/api/relay/signal", json={"message": "위장", "source": "all"}, headers=_h("pickle")).status_code == 403

    # Replying to another agent's message is refused
    muse_item = client.get("/api/relay/pending", headers=_h("muse")).json()["items"][0]
    assert client.post("/api/relay/reply", json={"id": muse_item["id"], "reply": "가로채기"}, headers=_h("bird")).status_code == 403
    assert client.post("/api/relay/reply", json={"id": muse_item["id"], "reply": "뮤즈 답변"}, headers=_h("muse")).status_code == 200

    # Sending without a source uses the key's own identity
    assert client.post("/api/relay/send", json={"message": "내 이름으로"}, headers=_h("gemini")).json()["item"]["source"] == "gemini"

    # X-Agent-Key header works the same way
    r = client.get("/api/relay/pending", headers={"X-Agent-Key": KEYS["bird"]})
    assert r.status_code == 200
    assert all(x["source"] == "bird" for x in r.json()["items"])

    # Key env map covers every agent, including GROK_API_KEY
    assert relay.AGENT_KEY_ENVS["grok"] == "GROK_API_KEY"
    assert client.get("/api/relay/agents", headers=SHARED_HEADERS).json()["agents"][-1]["key_configured"] is True

    # grok key isolation: own queue only, no impersonation, no hijack
    grok_pending = client.get("/api/relay/pending", headers=_h("grok")).json()
    assert grok_pending["source"] == "grok"
    assert client.get("/api/relay/pending?source=gemini", headers=_h("grok")).status_code == 403
    assert client.get("/api/relay/pending?source=all", headers=_h("grok")).status_code == 403
    assert client.post("/api/relay/send", json={"message": "위장", "source": "gemini"}, headers=_h("grok")).status_code == 403
    gemini_item = client.get("/api/relay/pending", headers=_h("gemini")).json()["items"][0]
    assert client.post("/api/relay/reply", json={"id": gemini_item["id"], "reply": "가로채기"}, headers=_h("grok")).status_code == 403
    assert client.post("/api/relay/send", json={"message": "그록 발신"}, headers=_h("grok")).json()["item"]["source"] == "grok"

    # Unknown key 401, shared key keeps full access
    assert client.get("/api/relay/pending", headers={"X-API-Key": "nope"}).status_code == 401
    assert client.get("/api/relay/pending?source=muse", headers=SHARED_HEADERS).status_code == 200
    assert client.get("/api/relay/pending", headers=SHARED_HEADERS).json()["source"] is None


# --- 3. Broadcast and meeting -----------------------------------------------
def test_broadcast_all_creates_one_item_per_agent():
    items = _send("all", "다들 봐주세요").json()["items"]
    assert len(items) == 6
    assert sorted(x["source"] for x in items) == ["bird", "claude", "gemini", "grok", "muse", "pickle"]
    assert len({x["batch_id"] for x in items}) == 1
    assert all(x["participants"] == list(relay.AGENTS) for x in items)


def test_six_agent_meeting_rotation_closes_with_head():
    t1 = _send(message="연말 정산 점검", turns=6).json()["item"]
    assert t1["source"] == "muse"
    assert t1["participants"] == ["muse", "pickle", "bird", "gemini", "grok", "claude"]

    order = [t1["source"]]
    current = t1
    while True:
        rep = client.post("/api/relay/reply", json={"id": current["id"], "reply": f"{current['source']} 의견"}, headers=SHARED_HEADERS)
        nxt = rep.json()["next_item"]
        if nxt is None:
            break
        order.append(nxt["source"])
        current = nxt

    assert order == ["muse", "pickle", "bird", "gemini", "grok", "claude"]
    feed = client.get("/api/relay/feed", headers=SHARED_HEADERS).json()["items"]
    assert len(feed) == 6
    assert all(x["status"] == "done" for x in feed)


def test_worker_key_cannot_take_another_agents_meeting_turn(monkeypatch):
    monkeypatch.setenv("PICKLE_API_KEY", KEYS["pickle"])
    monkeypatch.setenv("GROK_API_KEY", KEYS["grok"])
    t1 = _send(message="회의", turns=6).json()["item"]  # muse's turn
    assert client.post("/api/relay/reply", json={"id": t1["id"], "reply": "끼어들기"}, headers=_h("pickle")).status_code == 403
    assert client.post("/api/relay/reply", json={"id": t1["id"], "reply": "끼어들기"}, headers=_h("grok")).status_code == 403


# --- 4. Head orchestration: dispatch -> reports -> summary ------------------
def _dispatch(targets=None, message="주말 나들이 후보를 조사해 주세요", title="주말 나들이", headers=None, **extra):
    payload = {"message": message, "title": title, "notify_on_complete": True}
    if targets is not None:
        payload["targets"] = targets
    payload.update(extra)
    return client.post("/api/relay/dispatch", json=payload, headers=headers or SHARED_HEADERS)


def test_head_dispatch_workers_report_and_head_summarizes(monkeypatch):
    for agent, key in KEYS.items():
        monkeypatch.setenv(relay.AGENT_KEY_ENVS[agent], key)

    res = _dispatch(["pickle", "bird"], headers=_h("claude"))
    assert res.status_code == 200
    job = res.json()["job"]
    assert job["status"] == "dispatched"
    assert job["created_by"] == "claude"
    assert job["targets"] == ["pickle", "bird"]
    assert [t["agent"] for t in job["tasks"]] == ["pickle", "bird"]

    # Each worker sees its own task in its queue
    pickle_task = client.get("/api/relay/pending", headers=_h("pickle")).json()["items"][0]
    bird_task = client.get("/api/relay/pending", headers=_h("bird")).json()["items"][0]
    assert pickle_task["job_id"] == job["id"]
    assert pickle_task["kind"] == "task"
    # Untargeted agents get nothing
    assert client.get("/api/relay/pending", headers=_h("gemini")).json()["count"] == 0

    # Worker keys cannot orchestrate
    assert _dispatch(["muse"], headers=_h("pickle")).status_code == 403

    # First report -> job running, no summary request yet
    r1 = client.post("/api/relay/reply", json={"id": pickle_task["id"], "reply": "피클: 후보 3곳 조사함"}, headers=_h("pickle"))
    assert r1.status_code == 200
    assert r1.json()["job"]["status"] == "running"
    assert r1.json()["next_item"] is None

    # Last report -> job reviewing + summary request lands in claude's queue
    r2 = client.post("/api/relay/reply", json={"id": bird_task["id"], "reply": "버드: 실내 2곳 확인"}, headers=_h("bird"))
    assert r2.status_code == 200
    assert r2.json()["job"]["status"] == "reviewing"
    assert r2.json()["next_item"]["kind"] == "summary_request"
    assert r2.json()["next_item"]["source"] == "claude"

    claude_pending = client.get("/api/relay/pending", headers=_h("claude")).json()["items"]
    req = [x for x in claude_pending if x["kind"] == "summary_request"][0]
    assert "피클: 후보 3곳 조사함" in req["message"]
    assert "버드: 실내 2곳 확인" in req["message"]

    # Head replies with the synthesis -> job completed and stored
    final = client.post(
        "/api/relay/reply",
        json={"id": req["id"], "reply": "최종안: 토요일 10시 A카페 → B키즈카페 (버드 확인 반영)"},
        headers=_h("claude"),
    )
    assert final.status_code == 200
    assert final.json()["job"]["status"] == "completed"
    assert final.json()["job"]["summary"].startswith("최종안:")
    assert final.json()["job"]["summarized_by"] == "claude"

    # A second report after closing does not reopen the job
    dup = client.post("/api/relay/reply", json={"id": req["id"], "reply": "재종합"}, headers=_h("claude"))
    assert dup.json()["duplicate"] is True
    assert dup.json()["job"] is None

    listed = client.get("/api/relay/jobs", headers=_h("claude")).json()
    assert listed["count"] == 1
    assert listed["jobs"][0]["status"] == "completed"
    assert client.get(f"/api/relay/jobs/{job['id']}", headers=_h("pickle")).status_code == 200


def test_dispatch_defaults_to_all_workers_and_summary_endpoint():
    res = _dispatch(headers=SHARED_HEADERS)  # no targets -> every worker
    job = res.json()["job"]
    assert job["targets"] == ["pickle", "muse", "bird", "gemini", "grok"]

    # assigned_to is accepted as an alias for targets
    res2 = _dispatch(assigned_to=["gemini"], headers=SHARED_HEADERS)
    assert res2.json()["job"]["targets"] == ["gemini"]

    # The head itself cannot be a dispatch target
    assert _dispatch(["claude"], headers=SHARED_HEADERS).status_code == 422

    # Head closes the job through the explicit summary endpoint
    r = client.post(
        "/api/relay/summary",
        json={"job_id": job["id"], "summary": "종합: 다섯 명 보고 취합 완료"},
        headers=SHARED_HEADERS,
    )
    assert r.status_code == 200
    assert r.json()["job"]["status"] == "completed"
    assert r.json()["job"]["summary"] == "종합: 다섯 명 보고 취합 완료"

    feed = client.get("/api/relay/feed", headers=SHARED_HEADERS).json()["items"]
    summary_items = [x for x in feed if x["kind"] == "summary"]
    assert len(summary_items) == 1
    assert summary_items[0]["source"] == "claude"


def test_worker_cannot_post_summary(monkeypatch):
    monkeypatch.setenv("PICKLE_API_KEY", KEYS["pickle"])
    monkeypatch.setenv("GROK_API_KEY", KEYS["grok"])
    job = _dispatch(["pickle"], headers=SHARED_HEADERS).json()["job"]
    r = client.post("/api/relay/summary", json={"job_id": job["id"], "summary": "월권"}, headers=_h("pickle"))
    assert r.status_code == 403
    r_grok = client.post("/api/relay/summary", json={"job_id": job["id"], "summary": "월권"}, headers=_h("grok"))
    assert r_grok.status_code == 403


def test_grok_worker_joins_head_orchestration(monkeypatch):
    for agent, key in KEYS.items():
        monkeypatch.setenv(relay.AGENT_KEY_ENVS[agent], key)

    # A worker key (grok) cannot orchestrate
    assert _dispatch(["muse"], headers=_h("grok")).status_code == 403

    res = _dispatch(["gemini", "grok", "pickle"], headers=_h("claude"))
    assert res.status_code == 200
    job = res.json()["job"]
    assert job["targets"] == ["gemini", "grok", "pickle"]
    assert [t["agent"] for t in job["tasks"]] == ["gemini", "grok", "pickle"]

    grok_task = client.get("/api/relay/pending", headers=_h("grok")).json()["items"][0]
    assert grok_task["job_id"] == job["id"]
    assert grok_task["kind"] == "task"
    # Untargeted workers (muse, bird) get nothing
    assert client.get("/api/relay/pending", headers=_h("muse")).json()["count"] == 0
    assert client.get("/api/relay/pending", headers=_h("bird")).json()["count"] == 0

    for agent, reply in (("gemini", "제미나이 보고"), ("pickle", "피클 보고")):
        task = client.get("/api/relay/pending", headers=_h(agent)).json()["items"][0]
        r = client.post("/api/relay/reply", json={"id": task["id"], "reply": reply}, headers=_h(agent))
        assert r.status_code == 200
        assert r.json()["job"]["status"] == "running"

    # grok reports last -> job reviewing + summary request to claude
    last = client.post(
        "/api/relay/reply",
        json={"id": grok_task["id"], "reply": "그록 보고: 최신 조건 확인"},
        headers=_h("grok"),
    )
    assert last.status_code == 200
    assert last.json()["job"]["status"] == "reviewing"
    req_item = last.json()["next_item"]
    assert req_item["kind"] == "summary_request"
    assert req_item["source"] == "claude"
    assert "그록 보고: 최신 조건 확인" in req_item["message"]
    assert "[그록]" in req_item["message"]

    final = client.post(
        "/api/relay/reply",
        json={"id": req_item["id"], "reply": "최종 종합: 세 워커 보고 반영"},
        headers=_h("claude"),
    )
    assert final.status_code == 200
    assert final.json()["job"]["status"] == "completed"
    assert final.json()["job"]["summarized_by"] == "claude"
    stored = client.get(f"/api/relay/jobs/{job['id']}", headers=_h("grok")).json()["job"]
    assert stored["tasks"][1]["agent"] == "grok"
    assert stored["tasks"][1]["reply"] == "그록 보고: 최신 조건 확인"


def test_notify_on_complete_false_skips_summary_request():
    job = _dispatch(["bird"], notify_on_complete=False, headers=SHARED_HEADERS).json()["job"]
    task = client.get("/api/relay/pending?source=bird", headers=SHARED_HEADERS).json()["items"][0]
    rep = client.post("/api/relay/reply", json={"id": task["id"], "reply": "보고"}, headers=SHARED_HEADERS)
    assert rep.json()["next_item"] is None
    assert rep.json()["job"]["status"] == "reviewing"
    assert rep.json()["job"]["summary_requested"] is False


# --- 5. Storage: file fallback, SQL roundtrip of items + jobs ---------------
def test_file_storage_is_used_without_database_url():
    assert client.get("/health").json()["storage"] == "file"
    _send("bird", "파일에 저장")
    state_file = relay._state_path()
    assert state_file.exists()
    assert json.loads(state_file.read_text(encoding="utf-8"))[0]["source"] == "bird"

    job = _dispatch(["pickle"], headers=SHARED_HEADERS).json()["job"]
    jobs_file = state_file.with_name(f"{state_file.stem}.jobs{state_file.suffix}")
    assert jobs_file.exists()
    assert json.loads(jobs_file.read_text(encoding="utf-8"))[0]["id"] == job["id"]

    relay._reset_store_cache()
    assert client.get("/api/relay/pending?source=bird", headers=SHARED_HEADERS).json()["count"] == 1
    assert client.get(f"/api/relay/jobs/{job['id']}", headers=SHARED_HEADERS).status_code == 200


def test_database_url_persists_items_and_jobs_in_sql(tmp_path, monkeypatch):
    db_file = tmp_path / f"relay_{uuid4().hex}.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    relay._reset_store_cache()
    assert client.get("/health").json()["storage"] == "sqlite"

    item = _send("gemini", "DB에 저장").json()["item"]
    job = _dispatch(["gemini"], headers=SHARED_HEADERS).json()["job"]

    relay._reset_store_cache()
    pending = client.get("/api/relay/pending?source=gemini", headers=SHARED_HEADERS).json()
    assert pending["count"] == 2
    assert {x["id"] for x in pending["items"]} == {item["id"], job["tasks"][0]["item_id"]}
    assert client.get(f"/api/relay/jobs/{job['id']}", headers=SHARED_HEADERS).json()["job"]["title"] == job["title"]

    # The JSON state file is not used while the DB is active
    assert not relay._state_path().exists()

    conn = sqlite3.connect(db_file)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        item_rows = conn.execute("SELECT id, source, status, payload FROM relay_items ORDER BY created_at").fetchall()
        job_rows = conn.execute("SELECT id, status, payload FROM relay_jobs").fetchall()
    finally:
        conn.close()
    assert {"relay_items", "relay_jobs"} <= tables
    assert len(item_rows) == 2
    assert item_rows[0][0] == item["id"]
    assert item_rows[0][1] == "gemini"
    assert json.loads(item_rows[0][3])["message"] == "DB에 저장"
    assert job_rows[0][0] == job["id"]
    assert job_rows[0][1] == "dispatched"


def test_full_orchestration_roundtrip_survives_reload(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / f'replay_{uuid4().hex}.db'}")
    relay._reset_store_cache()

    job = _dispatch(["pickle"], headers=SHARED_HEADERS).json()["job"]
    task = client.get("/api/relay/pending?source=pickle", headers=SHARED_HEADERS).json()["items"][0]
    rep = client.post("/api/relay/reply", json={"id": task["id"], "reply": "피클 보고"}, headers=SHARED_HEADERS)
    req = rep.json()["next_item"]
    client.post("/api/relay/reply", json={"id": req["id"], "reply": "클로드 종합"}, headers=SHARED_HEADERS)

    relay._reset_store_cache()
    stored = client.get(f"/api/relay/jobs/{job['id']}", headers=SHARED_HEADERS).json()["job"]
    assert stored["status"] == "completed"
    assert stored["summary"] == "클로드 종합"
    assert stored["tasks"][0]["reply"] == "피클 보고"


def test_broken_database_falls_back_to_file(monkeypatch):
    class BrokenDbStore:
        backend = "postgres"

        def __init__(self, url):
            raise RuntimeError("connection refused")

    monkeypatch.setenv("DATABASE_URL", "postgresql://user:secret@127.0.0.1:1/neon")
    monkeypatch.setattr(relay, "DbStore", BrokenDbStore)
    relay._reset_store_cache()

    assert client.get("/health").json()["storage"] == "file"
    assert _send("muse", "폴백 저장").status_code == 200
    relay._reset_store_cache()
    assert client.get("/api/relay/pending?source=muse", headers=SHARED_HEADERS).json()["count"] == 1

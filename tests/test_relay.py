import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import main as relay


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    state_file = tmp_path / "relay_state.json"
    monkeypatch.setenv("RELAY_STATE_PATH", str(state_file))
    monkeypatch.setenv("RELAY_SHARED_KEY", "test-shared-key-32-chars-minimum-len")
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "test-client-id.apps.googleusercontent.com")
    monkeypatch.setenv("ALLOWED_EMAILS", "owner@example.com")
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "100")
    for name in ("DATABASE_URL", "PICKLE_API_KEY", "MUSE_API_KEY", "GEMINI_API_KEY", "GROK_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    relay._RATE_BUCKETS.clear()
    relay._reset_store_cache()
    yield
    relay._reset_store_cache()


client = TestClient(relay.app)
API_HEADERS = {"X-API-Key": "test-shared-key-32-chars-minimum-len"}


def test_auth_required_and_api_key_works():
    r = client.get("/api/muse-chat/pending")
    assert r.status_code == 401

    r_bad = client.get("/api/muse-chat/pending", headers={"X-API-Key": "wrong-key"})
    assert r_bad.status_code == 401

    r_ok = client.get("/api/muse-chat/pending", headers=API_HEADERS)
    assert r_ok.status_code == 200
    assert r_ok.json()["items"] == []


def test_google_login_issues_24h_session_token():
    mock_info = {
        "email": "owner@example.com",
        "email_verified": True,
        "name": "Dongjun",
        "picture": "https://example.com/p.png",
    }
    with patch("main.google_id_token.verify_oauth2_token", return_value=mock_info):
        res = client.post("/api/auth/google", json={"id_token": "fake-google-token"})
    assert res.status_code == 200
    data = res.json()
    assert data["expires_in"] == 86400
    token = data["token"]

    feed_res = client.get("/api/agent-chat/feed", headers={"Authorization": f"Bearer {token}"})
    assert feed_res.status_code == 200

    # Disallowed email -> 403
    with patch("main.google_id_token.verify_oauth2_token", return_value={**mock_info, "email": "stranger@example.com"}):
        res_403 = client.post("/api/auth/google", json={"id_token": "fake"})
    assert res_403.status_code == 403


def test_meeting_turns_out_of_range_returns_422():
    r0 = client.post("/api/muse-chat/send", json={"message": "hi", "meeting_turns": 0}, headers=API_HEADERS)
    assert r0.status_code == 422

    r11 = client.post("/api/muse-chat/send", json={"message": "hi", "meeting_turns": 11}, headers=API_HEADERS)
    assert r11.status_code == 422


def test_auto_meeting_4_turns_and_duplicate_reply_guard():
    # Turn 1: starts with muse (legacy "agent-room" is normalized to "muse")
    r1 = client.post(
        "/api/muse-chat/send",
        json={"message": "이번 주 마케팅 전략", "meeting_turns": 4},
        headers=API_HEADERS,
    )
    assert r1.status_code == 200
    t1 = r1.json()["item"]
    assert t1["source"] == "muse"
    assert t1["turn_index"] == 1
    assert t1["max_turns"] == 4
    assert t1["turns_left"] == 3
    assert t1["message"].startswith("[자동 회의 1/4]")

    # Reply to Turn 1 -> queues Turn 2 for pickle
    rep1 = client.post("/api/muse-chat/reply", json={"id": t1["id"], "reply": "뮤즈 1안입니다."}, headers=API_HEADERS)
    assert rep1.status_code == 200
    t2 = rep1.json()["next_item"]
    assert t2 is not None
    assert t2["source"] == "pickle"
    assert t2["turn_index"] == 2
    assert t2["turns_left"] == 2
    assert "[자동 회의 2/4]" in t2["message"]
    assert "뮤즈 1안입니다." in t2["message"]

    # Duplicate reply on Turn 1 must NOT create another Turn 2
    dup1 = client.post("/api/muse-chat/reply", json={"id": t1["id"], "reply": "중복 답변"}, headers=API_HEADERS)
    assert dup1.status_code == 200
    assert dup1.json()["duplicate"] is True
    assert dup1.json()["next_item"] is None

    # Reply Turn 2 (pickle) -> queues Turn 3 (gemini: the workers rotate, then the head)
    rep2 = client.post("/api/muse-chat/reply", json={"id": t2["id"], "reply": "피클 2안입니다."}, headers=API_HEADERS)
    t3 = rep2.json()["next_item"]
    assert t3["source"] == "gemini"
    assert t3["turn_index"] == 3
    assert t3["turns_left"] == 1
    assert "피클 2안입니다." in t3["message"]

    # Reply Turn 3 (gemini) -> queues Turn 4 (grok)
    rep3 = client.post("/api/muse-chat/reply", json={"id": t3["id"], "reply": "제미나이 3안입니다."}, headers=API_HEADERS)
    t4 = rep3.json()["next_item"]
    assert t4["source"] == "grok"
    assert t4["turn_index"] == 4
    assert t4["turns_left"] == 0

    # Reply Turn 4 -> meeting ends (next_item is None)
    rep4 = client.post("/api/muse-chat/reply", json={"id": t4["id"], "reply": "그록 4안입니다."}, headers=API_HEADERS)
    assert rep4.json()["next_item"] is None

    feed = client.get("/api/agent-chat/feed", headers=API_HEADERS).json()["items"]
    assert len(feed) == 4
    assert all(x["status"] == "done" for x in feed)


def test_reset_clears_feed_and_jobs():
    sent = client.post("/api/relay/send", json={"message": "남겨둘 메시지"}, headers=API_HEADERS)
    assert sent.status_code == 200
    dispatched = client.post(
        "/api/relay/dispatch", json={"message": "할 일", "targets": ["pickle"]}, headers=API_HEADERS
    )
    assert dispatched.status_code == 200

    assert client.get("/api/relay/feed", headers=API_HEADERS).json()["items"]
    assert client.get("/api/relay/jobs", headers=API_HEADERS).json()["count"] == 1
    assert client.get("/api/relay/pending", headers=API_HEADERS).json()["count"] == 2

    reset = client.post("/api/relay/reset", headers=API_HEADERS)
    assert reset.status_code == 200
    assert reset.json() == {"ok": True, "cleared": True}

    assert client.get("/api/relay/feed", headers=API_HEADERS).json()["items"] == []
    assert client.get("/api/relay/jobs", headers=API_HEADERS).json()["count"] == 0
    assert client.get("/api/relay/pending", headers=API_HEADERS).json()["count"] == 0

    # A second reset on an already empty room is still fine.
    assert client.post("/api/relay/reset", headers=API_HEADERS).json() == {"ok": True, "cleared": True}


def test_reset_requires_auth_and_refuses_worker_key(monkeypatch):
    monkeypatch.setenv("PICKLE_API_KEY", "pickle-worker-key-for-tests-only")
    worker_headers = {"X-API-Key": "pickle-worker-key-for-tests-only"}

    # Seeded work must survive a rejected reset attempt.
    assert client.post("/api/relay/send", json={"message": "보존 확인"}, headers=API_HEADERS).status_code == 200

    assert client.post("/api/relay/reset").status_code == 401
    assert client.post("/api/relay/reset", headers={"X-API-Key": "wrong-key"}).status_code == 401
    assert client.post("/api/relay/reset", headers=worker_headers).status_code == 403

    assert len(client.get("/api/relay/feed", headers=API_HEADERS).json()["items"]) == 1


def test_reset_clears_sql_db_store(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'relay.db'}")
    relay._reset_store_cache()

    assert client.get("/health").json()["storage"] == "sqlite"
    assert client.post("/api/relay/send", json={"message": "DB에 남는 메시지"}, headers=API_HEADERS).status_code == 200
    assert client.post(
        "/api/relay/dispatch", json={"message": "DB 할 일", "targets": ["muse"]}, headers=API_HEADERS
    ).status_code == 200
    assert client.get("/api/relay/feed", headers=API_HEADERS).json()["items"]

    reset = client.post("/api/relay/reset", headers=API_HEADERS)
    assert reset.status_code == 200
    assert reset.json() == {"ok": True, "cleared": True}

    # Read back through a newly built store (no cache) to prove the tables are empty.
    relay._reset_store_cache()
    assert client.get("/api/relay/feed", headers=API_HEADERS).json()["items"] == []
    assert client.get("/api/relay/jobs", headers=API_HEADERS).json()["count"] == 0


def test_delete_job_removes_job_and_its_items():
    dispatched = client.post(
        "/api/relay/dispatch",
        json={"message": "주말 나들이 조사", "title": "나들이", "targets": ["pickle", "muse"]},
        headers=API_HEADERS,
    )
    assert dispatched.status_code == 200
    job = dispatched.json()["job"]
    # One unrelated instruction must survive the job deletion.
    assert client.post("/api/relay/send", json={"message": "남길 메시지"}, headers=API_HEADERS).status_code == 200
    assert len(client.get("/api/relay/feed", headers=API_HEADERS).json()["items"]) == 3

    res = client.delete(f"/api/relay/jobs/{job['id']}", headers=API_HEADERS)
    assert res.status_code == 200
    assert res.json() == {"ok": True, "deleted_job": job["id"], "deleted_items": 2}

    assert client.get("/api/relay/jobs", headers=API_HEADERS).json()["count"] == 0
    left = client.get("/api/relay/feed", headers=API_HEADERS).json()["items"]
    assert len(left) == 1
    assert left[0]["message"] == "남길 메시지"
    assert client.get("/api/relay/pending", headers=API_HEADERS).json()["count"] == 1

    # Deleting the same job again is a 404, not a silent success.
    assert client.delete(f"/api/relay/jobs/{job['id']}", headers=API_HEADERS).status_code == 404


def test_delete_item_removes_only_that_item_and_drops_job_task():
    dispatched = client.post(
        "/api/relay/dispatch", json={"message": "할 일", "targets": ["pickle"]}, headers=API_HEADERS
    )
    assert dispatched.status_code == 200
    job = dispatched.json()["job"]
    task_item = dispatched.json()["items"][0]
    sent = client.post("/api/relay/send", json={"message": "남길 메시지"}, headers=API_HEADERS).json()["item"]

    res = client.delete(f"/api/relay/items/{task_item['id']}", headers=API_HEADERS)
    assert res.status_code == 200
    assert res.json() == {"ok": True, "deleted_item": task_item["id"]}

    feed = client.get("/api/relay/feed", headers=API_HEADERS).json()["items"]
    assert [x["id"] for x in feed] == [sent["id"]]

    # The job itself stays, but the deleted task is no longer in its pipeline.
    job_after = client.get(f"/api/relay/jobs/{job['id']}", headers=API_HEADERS).json()["job"]
    assert job_after["tasks"] == []

    # Deleting an instruction item does not touch jobs.
    assert client.delete(f"/api/relay/items/{sent['id']}", headers=API_HEADERS).status_code == 200
    assert client.get("/api/relay/feed", headers=API_HEADERS).json()["items"] == []
    assert client.get(f"/api/relay/jobs/{job['id']}", headers=API_HEADERS).status_code == 200
    assert client.delete(f"/api/relay/items/{sent['id']}", headers=API_HEADERS).status_code == 404
    assert client.delete("/api/relay/items/msg-doesnotexist", headers=API_HEADERS).status_code == 404


def test_delete_requires_auth_and_refuses_worker_key(monkeypatch):
    monkeypatch.setenv("PICKLE_API_KEY", "pickle-worker-key-for-tests-only")
    worker_headers = {"X-API-Key": "pickle-worker-key-for-tests-only"}

    dispatched = client.post(
        "/api/relay/dispatch", json={"message": "보존 대상", "targets": ["pickle"]}, headers=API_HEADERS
    )
    job = dispatched.json()["job"]
    item_id = dispatched.json()["items"][0]["id"]

    job_path = f"/api/relay/jobs/{job['id']}"
    item_path = f"/api/relay/items/{item_id}"
    for path in (job_path, item_path):
        assert client.delete(path).status_code == 401
        assert client.delete(path, headers={"X-API-Key": "wrong-key"}).status_code == 401
        assert client.delete(path, headers=worker_headers).status_code == 403

    # Rejected attempts must leave the room untouched.
    assert client.get("/api/relay/jobs", headers=API_HEADERS).json()["count"] == 1
    assert len(client.get("/api/relay/feed", headers=API_HEADERS).json()["items"]) == 1


def test_delete_job_on_sql_db_store(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'relay.db'}")
    relay._reset_store_cache()
    assert client.get("/health").json()["storage"] == "sqlite"

    job = client.post(
        "/api/relay/dispatch", json={"message": "DB 삭제", "targets": ["muse"]}, headers=API_HEADERS
    ).json()["job"]
    assert client.post("/api/relay/send", json={"message": "DB 남길 메시지"}, headers=API_HEADERS).status_code == 200

    res = client.delete(f"/api/relay/jobs/{job['id']}", headers=API_HEADERS)
    assert res.status_code == 200
    assert res.json()["deleted_items"] == 1

    # Read back through a freshly built store to prove the rows are gone in the DB.
    relay._reset_store_cache()
    assert client.get("/api/relay/jobs", headers=API_HEADERS).json()["count"] == 0
    left = client.get("/api/relay/feed", headers=API_HEADERS).json()["items"]
    assert [x["message"] for x in left] == ["DB 남길 메시지"]


def test_rate_limit_returns_429(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "3")
    relay._RATE_BUCKETS.clear()
    for _ in range(3):
        assert client.get("/api/muse-chat/pending", headers=API_HEADERS).status_code == 200
    assert client.get("/api/muse-chat/pending", headers=API_HEADERS).status_code == 429

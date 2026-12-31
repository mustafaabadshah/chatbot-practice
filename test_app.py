"""The chatbot with a pretend AI model: no key, no internet and no cost."""
import json
import os
import sqlite3
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

os.environ["CHATS_FILE"] = os.path.join(tempfile.mkdtemp(), "chats.sqlite3")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

import app as chatbot  # noqa: E402

client = TestClient(chatbot.app)


class PretendModel:
    seen = []

    def invoke(self, messages):
        PretendModel.seen = messages
        return AIMessage(f"<think>hm</think>I have {len(messages) - 1} messages.",
                         usage_metadata={"input_tokens": 12, "output_tokens": 5, "total_tokens": 17})


@pytest.fixture
def ready(monkeypatch):
    for name in chatbot.KEYS:
        monkeypatch.setenv(name, "pretend")
    monkeypatch.setattr(chatbot, "make_model", PretendModel)
    return str(uuid.uuid4())


def ask(thread, message="Hello"):
    return client.post("/chat", json={"message": message, "thread": thread})


def test_it_is_healthy_and_has_a_page():
    assert client.get("/health").json() == {"status": "ok"}
    assert "<form>" in client.get("/").text


def test_it_answers_and_remembers_only_its_own_chat(ready):
    assert ask(ready).json() == {"answer": "I have 1 messages."}
    assert ask(ready, "Again").json() == {"answer": "I have 3 messages."}
    assert ask(str(uuid.uuid4())).json() == {"answer": "I have 1 messages."}
    assert PretendModel.seen[0].type == "system"


def test_a_chat_is_still_there_after_a_restart(ready, monkeypatch):
    ask(ready, "Remember me")
    monkeypatch.setattr(chatbot, "chats", chatbot.open_chats(os.environ["CHATS_FILE"]))
    assert client.get(f"/chat/{ready}").json()["messages"][0] == {"role": "you", "text": "Remember me"}


def test_it_says_which_key_is_missing(monkeypatch):
    for name in chatbot.KEYS:
        monkeypatch.delenv(name, raising=False)
    found = ask(str(uuid.uuid4()))
    assert found.status_code == 503 and "OPENAI_API_KEY" in found.json()["detail"]


def test_a_model_error_never_repeats_the_key(ready, monkeypatch, caplog):
    def broken():
        raise RuntimeError("wrong key: pretend-value-1234")

    monkeypatch.setattr(chatbot, "make_model", broken)
    found = ask(ready)
    assert found.status_code == 502 and "pretend-value" not in found.text + caplog.text


def test_a_database_error_says_the_database_is_down(ready, monkeypatch, caplog):
    import psycopg

    def broken_database(*args):  # the app calls chats.invoke with two arguments
        raise psycopg.OperationalError("connection failed: password=pretend-secret-1234")

    monkeypatch.setattr(chatbot.chats, "invoke", broken_database)
    found = ask(ready)
    assert found.status_code == 503
    assert "database does not answer" in found.json()["detail"] and "try again in a few minutes" in found.json()["detail"]
    assert "The AI model did not answer" not in found.text
    assert "pretend-secret" not in found.text + caplog.text


def test_it_finds_the_right_document_also_for_a_follow_up(ready, monkeypatch, tmp_path):
    (tmp_path / "price-list.txt").write_text("A blue teapot costs 40 rupees.", encoding="utf-8")
    (tmp_path / "returns.txt").write_text("Broken cups can be returned within 14 days.", encoding="utf-8")
    monkeypatch.setattr(chatbot, "documents", chatbot.open_documents(tmp_path))
    ask(ready, 'What does the "blue" teapot cost?')
    assert '<document name="price-list">' in PretendModel.seen[0].text and "returned" not in PretendModel.seen[0].text
    ask(ready, "Really?")
    assert "40 rupees" in PretendModel.seen[0].text
    ask(str(uuid.uuid4()), "???")
    assert "<document" not in PretendModel.seen[0].text


def test_the_daily_limit_and_the_numbers_hold_no_text(ready, monkeypatch, tmp_path):
    monkeypatch.setattr(chatbot, "numbers", chatbot.open_numbers(str(tmp_path / "numbers.sqlite3")))
    monkeypatch.setenv("DAILY_LIMIT", "1")
    assert ask(ready, "my secret question").status_code == 200
    assert ask(ready).status_code == 429
    assert client.get("/numbers").json() == {"answers": []}  # it could still be running
    chatbot.numbers.execute("UPDATE answers SET at = at - 200")
    [row] = client.get("/numbers").json()["answers"]
    assert (row["ok"], row["tokens_in"], row["tokens_out"]) == (1, 12, 5) and "secret" not in str(row)
    assert client.get(f"/numbers?after={row['id']}").json() == {"answers": []}


def test_the_test_questions_can_be_used():
    for item in json.loads(Path("questions.json").read_text(encoding="utf-8")):
        assert item["ask"] and (item.get("must") or item.get("must_not"))


def test_the_limit_counts_in_sqlite_when_there_is_no_redis(ready, monkeypatch, tmp_path):
    monkeypatch.setattr(chatbot, "numbers", chatbot.open_numbers(str(tmp_path / "numbers.sqlite3")))
    monkeypatch.setattr(chatbot, "limit_store", None)
    monkeypatch.setenv("DAILY_LIMIT", "1")
    assert ask(ready).status_code == 200
    assert ask(ready).status_code == 429


def test_a_redis_error_falls_back_to_the_sqlite_count(ready, monkeypatch, tmp_path):
    monkeypatch.setattr(chatbot, "numbers", chatbot.open_numbers(str(tmp_path / "numbers.sqlite3")))


    class BrokenRedis:
        def incr(self, key):
            raise RuntimeError("redis is down")

    monkeypatch.setattr(chatbot, "limit_store", BrokenRedis())
    monkeypatch.setenv("DAILY_LIMIT", "1")
    assert ask(ready).status_code == 200
    assert ask(ready).status_code == 429  # the limit still holds while Redis is down


def test_the_worker_writes_a_daily_summary(tmp_path, monkeypatch):
    import worker

    numbers_file = tmp_path / "numbers.sqlite3"
    monkeypatch.setattr(worker, "NUMBERS", str(numbers_file))
    monkeypatch.setattr(worker, "SUMMARIES", tmp_path / "summaries")
    numbers = sqlite3.connect(numbers_file)
    numbers.execute("CREATE TABLE answers (id INTEGER PRIMARY KEY AUTOINCREMENT, at INTEGER NOT NULL, "
                    "ok INTEGER NOT NULL DEFAULT 0, seconds REAL NOT NULL DEFAULT 0, "
                    "tokens_in INTEGER NOT NULL DEFAULT 0, tokens_out INTEGER NOT NULL DEFAULT 0)")
    # A row inside the day that just ended, so the summary of that day counts it.
    day_start = int(time.time()) // (24 * 60 * 60) * (24 * 60 * 60)
    numbers.execute("INSERT INTO answers (at, ok, seconds, tokens_in, tokens_out) VALUES (?, 1, 2.0, 10, 4)",
                    (day_start - 100,))
    numbers.commit()
    numbers.close()
    path = worker.write_summary(day_start)
    text = path.read_text(encoding="utf-8")
    assert "Questions asked: 1" in text and "Answers that worked: 1" in text and "Tokens used: 10 in, 4 out" in text
    # The file and its header carry the date of the day it describes, in UTC, not of the day after.
    yesterday = datetime.fromtimestamp(day_start - 24 * 60 * 60, timezone.utc).date()
    assert path.stem == str(yesterday) and f"Daily summary for {yesterday}" in text

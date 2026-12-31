"""The chatbot with a pretend AI model: no key, no internet and no cost."""
import os
import tempfile
import uuid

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
        return AIMessage(f"<think>hm</think>I have {len(messages) - 1} messages.")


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

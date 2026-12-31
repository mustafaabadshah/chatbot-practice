"""A small chatbot with a memory. Chatbot template by MercurivOps.

What it should do is in instructions.md, and what it knows is in facts.md. Both are plain text you can change.
The keys come from the environment and are never written here.
"""
import logging
import os
import re
import sqlite3
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from pydantic import BaseModel, Field

HERE = Path(__file__).parent
CHATS = os.environ.get("CHATS_FILE", "/data/chats.sqlite3")
KEYS = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL")
REMEMBERED = 20  # messages sent to the model each time; older ones stay saved
THREAD = r"^[0-9a-f-]{36}$"
logger = logging.getLogger("uvicorn.error")
app = FastAPI(title="Chatbot")


class Question(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread: str = Field(pattern=THREAD)


def make_model():
    """Built for each answer, so the app starts and says what is missing even before the keys are there."""
    return ChatOpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=os.environ["OPENAI_BASE_URL"],
                      model=os.environ["OPENAI_MODEL"], temperature=0.2, max_tokens=2000, timeout=60, max_retries=1)


def instructions() -> str:
    wanted, facts = ((HERE / name).read_text(encoding="utf-8") for name in ("instructions.md", "facts.md"))
    return f"{wanted}\n\nThe facts you may use:\n<facts>\n{facts[:20_000]}\n</facts>"


def answer(state: MessagesState):
    recent = state["messages"][-REMEMBERED:]
    said = make_model().invoke([SystemMessage(instructions()), *recent])
    # Some models write their thinking into the answer. People should only see the answer.
    said.content = re.sub(r"<think>.*?(</think>|$)", "", said.text, flags=re.DOTALL).strip()
    if not said.content:
        raise ValueError("The model sent an empty answer.")
    return {"messages": [said]}


def open_chats(path: str):
    graph = StateGraph(MessagesState)
    graph.add_node("answer", answer)
    graph.add_edge(START, "answer")
    graph.add_edge("answer", END)
    return graph.compile(checkpointer=SqliteSaver(sqlite3.connect(path, check_same_thread=False)))


chats = open_chats(CHATS)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def page():
    return FileResponse(HERE / "page.html")


@app.get("/chat/{thread}")
def history(thread: str):
    if not re.fullmatch(THREAD, thread):
        raise HTTPException(404, "There is no such chat.")
    found = chats.get_state({"configurable": {"thread_id": thread}}).values.get("messages", [])
    return {"messages": [{"role": "you" if item.type == "human" else "bot", "text": item.text} for item in found]}


@app.post("/chat")
def chat(question: Question):
    if missing := [name for name in KEYS if not os.environ.get(name)]:
        raise HTTPException(503, f"This chatbot still needs {', '.join(missing)}.")
    try:
        state = chats.invoke({"messages": [HumanMessage(question.message)]},
                             {"configurable": {"thread_id": question.thread}})
    except Exception as error:
        # Only the kind of error: its text can repeat parts of the key.
        logger.error("The model did not answer: %s %s", type(error).__name__, getattr(error, "status_code", ""))
        raise HTTPException(502, "The AI model did not answer. Check the key and the model name.") from None
    return {"answer": state["messages"][-1].text}

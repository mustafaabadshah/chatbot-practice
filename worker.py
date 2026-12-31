"""A worker of its own: once a day it writes a summary of the day that just ended.

It reads only the numbers (how many questions, how many worked, time and tokens), never a question or an answer.
It runs until it is stopped, sleeps between its jobs, writes an error down and goes on, and never blocks the web program.
"""
import logging
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("worker")
CHATS = os.environ.get("CHATS_FILE", "/data/chats.sqlite3")
NUMBERS = str(Path(CHATS).with_name("numbers.sqlite3"))
SUMMARIES = Path(os.environ.get("SUMMARIES_DIR", "/data/summaries"))
DAY = 24 * 60 * 60
SLEEP = 60 * 60  # check once an hour; the summary of a finished day is written again, which is safe


def summarize(day_start: int, day_end: int) -> str:
    """The numbers of one day, as plain text. Never a question or an answer.
    The header names the day the numbers describe: the day before day_end."""
    numbers = sqlite3.connect(NUMBERS, check_same_thread=False)
    rows = numbers.execute("SELECT ok, seconds, tokens_in, tokens_out FROM answers WHERE at >= ? AND at < ?",
                           (day_start, day_end)).fetchall()
    numbers.close()
    asked = len(rows)
    worked = sum(1 for row in rows if row[0])
    seconds = sum(row[1] for row in rows)
    tokens_in = sum(row[2] for row in rows)
    tokens_out = sum(row[3] for row in rows)
    average = round(seconds / worked, 2) if worked else 0
    return (f"Daily summary for {datetime.fromtimestamp(day_start, timezone.utc).date()}\n"
            f"Questions asked: {asked}\n"
            f"Answers that worked: {worked}\n"
            f"Average time per answer: {average} seconds\n"
            f"Tokens used: {tokens_in} in, {tokens_out} out\n")


def write_summary(day_start: int) -> Path:
    """Write the summary of the day that ended at day_start. Returns the file it wrote.
    The file carries the date of the day it describes, not of the day after."""
    SUMMARIES.mkdir(parents=True, exist_ok=True)
    path = SUMMARIES / f"{datetime.fromtimestamp(day_start - DAY, timezone.utc).date()}.txt"
    path.write_text(summarize(day_start - DAY, day_start), encoding="utf-8")
    return path


def run_once(now: float | None = None) -> Path:
    """Write the summary of the day that just ended."""
    now = time.time() if now is None else now
    path = write_summary(int(now) // DAY * DAY)
    logger.info("Wrote the daily summary: %s", path)
    return path


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    while True:
        try:
            run_once()
        except Exception as error:  # an error must never stop the worker
            logger.error("The daily summary failed: %s %s", type(error).__name__, error)
        time.sleep(SLEEP)


if __name__ == "__main__":
    main()

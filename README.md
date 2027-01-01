# chatbot-practice

A small chatbot with a memory. It answers questions about your company using facts you write in plain text files.

## What it does

- Answers questions from `facts.md` and the text files in `documents/`.
- Remembers each conversation separately (per thread), so visitors do not see each other's chats.
- Uses an AI model (OpenAI-compatible) to understand and answer questions.
- Has a daily limit so one visitor cannot use up all your tokens.
- Saves every chat in a SQLite file (or Postgres when `DATABASE_URL` is set).
- Runs a background worker that writes a daily summary of questions asked and tokens used.

## How to run it

### With Docker (recommended)

```bash
# Build the image
docker build -t chatbot-practice .

# Run it (replace the key values with your own)
docker run -d -p 8080:8080 \
  -e OPENAI_API_KEY=your-key-here \
  -e OPENAI_BASE_URL=https://api.openai.com/v1 \
  -e OPENAI_MODEL=gpt-4o-mini \
  -v chatbot-data:/data \
  --name chatbot chatbot-practice
```

The app listens on port 8080. Open http://localhost:8080 in your browser.

### Without Docker (local development)

```bash
# Install dependencies
pip install -r requirements.txt

# Set your keys (replace with your own values)
export OPENAI_API_KEY=your-key-here
export OPENAI_BASE_URL=https://api.openai.com/v1
export OPENAI_MODEL=gpt-4o-mini

# Start the app
uvicorn app:app --host 0.0.0.0 --port 8080
```

## Settings and keys

All settings come from environment variables. The app starts and tells you which key is missing even before you set them.

| Variable | Required | What it does |
|---|---|---|
| `OPENAI_API_KEY` | Yes | Your AI model API key. |
| `OPENAI_BASE_URL` | Yes | The API endpoint (e.g. `https://api.openai.com/v1`). |
| `OPENAI_MODEL` | Yes | The model name (e.g. `gpt-4o-mini`). |
| `DAILY_LIMIT` | No | Max questions per 24 hours across all visitors. Default: 200. |
| `DATABASE_URL` | No | Postgres connection string. When set, chats are saved in Postgres instead of SQLite. |
| `REDIS_URL` | No | Redis connection string. When set, the daily limit is counted in Redis for speed. |
| `CHATS_FILE` | No | Path to the SQLite chat file. Default: `/data/chats.sqlite3`. |

**Where to set them:**
- **Docker:** use `-e` flags as shown above, or a `.env` file with `docker run --env-file .env`.
- **Local:** `export` in your shell, or a `.env` file loaded by your process manager.
- **MercurivOps:** type them under 'Settings and keys' in the app's box. They are stored encrypted and given to the app only when it starts.

Never write keys or passwords in `app.py`, `facts.md`, or any file that goes into the repository.

## How to run the tests

The tests use a pretend AI model — no real key, no internet, and no cost.

```bash
# Install test dependencies
pip install -r requirements-dev.txt

# Run all tests
pytest
```

The tests cover: health check, chat memory, document search, daily limit, error handling (missing keys, model errors, database errors), and the background worker's daily summary.

## What the chatbot knows

- `facts.md` — facts the chatbot may always tell people (opening hours, prices, contact info).
- `documents/` — text files (`.txt`) the chatbot searches when a question matches. Only the few pieces that fit the question are sent to the model.
- `instructions.md` — how the chatbot should behave (tone, rules, what to do when it does not know).

All are plain text you can change. Edit them and restart the app to see the effect.

## Project structure

```
app.py              — the web app (FastAPI)
worker.py           — background worker for daily summaries
page.html           — the chat page
instructions.md     — chatbot behaviour rules
facts.md             — facts the chatbot may share
documents/          — searchable text files
test_app.py        — tests
requirements.txt    — runtime dependencies
requirements-dev.txt — test dependencies
Dockerfile         — container build
Procfile           — worker process definition
```

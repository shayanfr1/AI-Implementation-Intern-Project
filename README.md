# Blue Canary AI Copilot

A Streamlit app that helps support agents summarize tickets, classify intent, and draft replies using a local knowledge base.

## Features
- Load support tickets from `data/tickets.csv`.
- Load knowledge base text from `kb/kb.md`.
- Select a ticket and view its body.
- Generate AI assistance: summary bullets, intent classification, and draft reply using KB facts when possible.
- Edit the drafted reply and copy/download it.

## Project Structure
- `app.py` — Streamlit UI
- `src/model.py` — AI model wrapper (OpenAI/Anthropic or rule-based fallback)
- `data/tickets.csv` — Sample ticket data
- `kb/kb.md` — Knowledge base text
- `requirements.txt` — Python dependencies

## Setup
1. Create a virtual environment and install dependencies:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. (Optional) Set API keys for higher-quality AI responses:
- OpenAI: set environment variable `OPENAI_API_KEY`
- Anthropic: set environment variable `ANTHROPIC_API_KEY`

You can also create a `.env` file in the project root:
```env
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
OPENAI_MODEL=gpt-4o-mini
ANTHROPIC_MODEL=claude-3-5-sonnet-latest
```

If no keys are provided, the app falls back to a simple, local heuristic model to produce summaries, classifications, and replies.

## Run
```bash
streamlit run app.py
```

Open the URL that Streamlit prints (usually `http://localhost:8501`).

## Notes
- The app reads from `data/tickets.csv` and `kb/kb.md`. Replace them with your real data as needed.
- Classification labels: `billing`, `installation`, `bug`, `feature-request`, `account`, `other`.

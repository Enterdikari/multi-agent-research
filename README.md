# Multi-Agent Research Pipeline

An autonomous research system that decomposes any question into sub-tasks, runs parallel web searches, critiques source quality, and synthesises a structured analytical report — all streamed live to a web dashboard.

## Architecture

```
User Query
    │
    ▼
┌─────────┐     Breaks query into 4–5 focused sub-questions
│ Planner │
└────┬────┘
     │
     ▼
┌────────────┐  Runs all sub-questions as parallel web searches
│ Researcher │  (async, simultaneous)
└─────┬──────┘
      │
      ▼
┌────────┐      Scores research quality (0–100), identifies gaps
│ Critic │◄──┐  and contradictions. Triggers re-research if score < 70.
└────┬───┘   │
     │        └─── [if gaps found, max 2 iterations]
     ▼
┌────────┐      Synthesises findings into a structured markdown report
│ Writer │      with executive summary, analysis, comparison tables,
└────────┘      recommendations, and cited sources
```

**Agents are orchestrated using [LangGraph](https://github.com/langchain-ai/langgraph). Research results stream to the frontend in real time via Server-Sent Events.**

## Stack

| Layer | Technology |
|---|---|
| Agent orchestration | LangGraph |
| LLM | Groq (llama-3.3-70b-versatile) |
| Web search | Tavily API |
| Backend | FastAPI + Server-Sent Events |
| Frontend | Vanilla HTML/CSS/JS |

## Cost

| Service | Free Tier |
|---|---|
| Groq | Unlimited (rate-limited) |
| Tavily | 1,000 searches / month |
| Hosting | Vercel / Railway free tier |

**Approximate cost for typical usage: $0–3/month.**

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Enterdikari/multi-agent-research.git
cd multi-agent-research
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` with your API keys:

```env
GROQ_API_KEY=your_groq_api_key       # console.groq.com — free
TAVILY_API_KEY=your_tavily_api_key   # app.tavily.com — 1000 free searches/month
```

### 4. Run

```bash
python -m uvicorn api:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000).

## Example Queries

- *What are the best vector databases for production RAG in 2025?*
- *Compare GPT-4o, Claude 3.5 Sonnet, and Gemini 1.5 Pro for enterprise use*
- *What is the current state of AI agents and autonomous systems?*
- *How do I reduce hallucinations in production LLM systems?*

## Project Structure

```
multi-agent-research/
├── agents/
│   ├── planner.py       # Decomposes query into sub-questions
│   ├── researcher.py    # Parallel async web search
│   ├── critic.py        # Quality evaluation and gap detection
│   └── writer.py        # Report synthesis
├── frontend/
│   └── index.html       # Live agent dashboard (SSE-driven)
├── state.py             # LangGraph shared state definition
├── pipeline.py          # Graph construction and compilation
├── api.py               # FastAPI server with streaming endpoint
└── requirements.txt
```

## API

### `POST /research/stream`

Streams the research pipeline as Server-Sent Events.

**Request:**
```json
{ "query": "Your research question" }
```

**Event types:**

| Event | Payload |
|---|---|
| `log` | `{ agent, message, detail, timestamp }` |
| `critique` | `{ quality_score, needs_more, gaps, strengths }` |
| `report` | `{ report }` (final markdown report) |
| `done` | `{ message }` |
| `error` | `{ message }` |

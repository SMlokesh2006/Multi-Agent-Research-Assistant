# 🔬 Multi-Agent Research Assistant

A portfolio-grade multi-agent research assistant built with **LangGraph**, **Gemini Flash**, and **Tavily**. The system uses a Supervisor agent to orchestrate four specialized sub-agents through a shared state, producing comprehensive research reports with citations.

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square&logo=python)
![LangGraph](https://img.shields.io/badge/LangGraph-0.4+-green?style=flat-square)
![Gemini](https://img.shields.io/badge/Gemini-Flash-orange?style=flat-square&logo=google)
![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)

---

## ✨ Features

### Core Architecture
- **Supervisor Agent** — Plans tasks and routes to sub-agents using tool-calling
- **Source Selector** — Routes each sub-question to `web`, `arxiv`, and/or `edgar` (structured LLM + keyword-heuristic fallback, or forced via API)
- **Web Searcher & Content Reader** — Finds relevant web pages via Tavily and extracts/chunks content
- **arXiv Retriever** — Queries `export.arxiv.org` Atom API (1 req / 3s), creates `SourceDocument(source_type="arxiv")`, chunks abstracts (and optional HTML full text)
- **SEC EDGAR Retriever** — Resolves tickers/companies via SEC `company_tickers.json`, searches `efts.sec.gov`, and extracts key 10-K/10-Q/8-K sections (Item 1A, Item 7/2 MD&A, Item 1)
- **Analyst** — Extracts key insights and claims linked to verified `chunk_id`s across all source types
- **Writer** — Produces structured markdown reports with verifiable inline citations (`[S1]`, `[S1-C2]`) and code-generated type-specific references
- **Critic** — Evaluates drafts using structured output (`overall_score`, `verdict`, `issues`, `claim_checks`), enforces literal/entailed numeric verification and `CRITIC_MIN_SUPPORT_RATE`, and drives a bounded revision loop (`MAX_REVISIONS`)

### Advanced Capabilities
- 🔄 **Parallel Execution** — LangGraph's Send API for concurrent agent work
- 👤 **Human-in-the-Loop** — Checkpoint-based pausing for user clarification
- 📡 **Real-time Streaming** — SSE-powered live updates to the web UI
- 💾 **Cross-session Memory** — SQLite persistence for research history
- 📊 **LangSmith Evaluation** — LLM-as-judge scoring for output quality
- ⚡ **Rate Limiting** — Token-bucket limiter for free tier API compliance
- 🗄️ **Response Caching** — SQLite cache to minimize redundant API calls

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                    FastAPI Server                     │
│              (SSE Streaming + HITL API)              │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────┐
│                 LangGraph StateGraph                  │
│                                                      │
│  START ──▶ Supervisor ──▶ Source Selector                │
│                              ├──▶ Web Searcher ───┐      │
│                              ├──▶ arXiv Retriever ─┼──▶ Content Reader ──▶ Evidence Guard
│                              └──▶ EDGAR Retriever ─┘      │                     │
│                                                           │            ┌────────┴────────┐
│                                                           │         (empty)          (ok)
│                                                           │            ▼                 ▼
│                                                           │           END             Analyst
│                                                           │                              │
│                                                           │         Writer ◀── Gap Checker
│                                                           │           │   ▲
│                                                           │           ▼   │ revise
│                                                           │          Critic ──▶ END
│                                                      │
│  ┌────────────────────────────────────────────────┐  │
│  │          ResearchState (Shared State)           │  │
│  │  query | sources | evidence | claims |         │  │
│  │  analysis | report | critique_history |        │  │
│  │  citation_support_rate | human_feedback        │  │
│  └────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────┘
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
    ┌──────────┐ ┌──────────┐ ┌──────────┐
    │  Gemini  │ │  Tavily  │ │  SQLite  │
    │  Flash   │ │  Search  │ │  Store   │
    └──────────┘ └──────────┘ └──────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- [Gemini API key](https://aistudio.google.com/) (free tier works)
- [Tavily API key](https://tavily.com/) (1,000 free credits/month)

### Installation

#### Windows (PowerShell)

```powershell
# Clone the repository
git clone https://github.com/yourusername/multi-agent-research-assistant.git
cd multi-agent-research-assistant

# Create .venv and install dependencies
.\run.ps1 install

# Configure API keys
Copy-Item .env.example .env
# Edit .env with your API keys
```

#### Linux / macOS

```bash
# Clone the repository
git clone https://github.com/yourusername/multi-agent-research-assistant.git
cd multi-agent-research-assistant

# Install dependencies
pip install -e ".[dev]"

# Configure API keys
cp .env.example .env
# Edit .env with your API keys
```

### Run the Web UI

```powershell
# Windows (PowerShell)
.\run.ps1 dev
# Open http://127.0.0.1:8000 in your browser
```

```bash
# Linux / macOS
make dev
# Open http://localhost:8000 in your browser
```

### Run via CLI

```powershell
# Windows (PowerShell)
.\run.ps1 cli
# Or directly:
.\.venv\Scripts\python.exe -m src.cli "Compare RAG vs fine-tuning for domain-specific LLM applications"
```

```bash
# Linux / macOS
make cli
# Or directly:
python -m src.cli "Compare RAG vs fine-tuning for domain-specific LLM applications"
```

---

## 📁 Project Structure

```
├── src/
│   ├── config.py              # Configuration & env vars
│   ├── state.py               # ResearchState TypedDict + data models
│   ├── graph.py               # LangGraph StateGraph construction
│   ├── persistence.py         # SQLite checkpointing & session memory
│   ├── server.py              # FastAPI streaming server
│   ├── cli.py                 # CLI interface
│   ├── evaluation.py          # LangSmith LLM-as-judge
│   ├── agents/
│   │   ├── supervisor.py      # Orchestrator with tool-calling
│   │   ├── source_selector.py # Lightweight web/arXiv/EDGAR router
│   │   ├── web_searcher.py    # Tavily search agent
│   │   ├── arxiv_retriever.py # arXiv Atom API retriever
│   │   ├── edgar_retriever.py # SEC EDGAR filing & section retriever
│   │   ├── content_reader.py  # Tavily Extract + fallback scraper + chunker
│   │   ├── analyst.py         # Insight extraction & chunk-linked claims
│   │   ├── gap_checker.py     # Pre-writer research gap evaluation
│   │   ├── writer.py          # Report generator, citation validator & revisions
│   │   └── critic.py          # Structured draft critic & support scoring
│   └── utils/
│       ├── rate_limiter.py    # Token-bucket rate limiter
│       └── cache.py           # SQLite response cache with TTL
├── frontend/
│   ├── index.html             # Single-page application
│   ├── styles.css             # Dark mode + glassmorphism design
│   └── app.js                 # SSE streaming + HITL interaction
├── tests/
├── pyproject.toml
├── Makefile
└── .env.example
```

---

## 🔧 Configuration

All configuration is done via environment variables or `.env` file:

| Variable | Required | Default | Description |
|:---|:---|:---|:---|
| `GOOGLE_API_KEY` | ✅ | — | Gemini API key |
| `TAVILY_API_KEY` | ✅ | — | Tavily API key |
| `LANGSMITH_API_KEY` | ❌ | — | Enables tracing & evaluation |
| `GEMINI_MODEL` | ❌ | `gemini-3.5-flash-lite` | Model to use |
| `GEMINI_RPM_LIMIT` | ❌ | `15` | Requests per minute limit |
| `CACHE_TTL_HOURS` | ❌ | `24` | Search cache TTL |
| `MAX_REVISIONS` | ❌ | `2` | Maximum Critic → Writer revision passes |
| `CRITIC_MIN_SUPPORT_RATE` | ❌ | `0.8` | Minimum citation support rate required to approve |
| `ARXIV_MAX_RESULTS` | ❌ | `5` | Max arXiv papers fetched per query |
| `ARXIV_CATEGORIES` | ❌ | `""` | Optional comma-separated arXiv categories (e.g. `cs.CL,cs.IR`) |
| `ARXIV_FETCH_FULLTEXT` | ❌ | `false` | Fetch full HTML sections from `arxiv.org/html/<id>` |
| `ARXIV_RECENCY_BIAS` | ❌ | `false` | Sort arXiv results by `submittedDate` instead of relevance |
| `ARXIV_CACHE_TTL_HOURS` | ❌ | `24` | arXiv cache TTL |
| `ARXIV_MIN_INTERVAL_SECONDS` | ❌ | `3.0` | Minimum seconds between arXiv API requests |
| `SEC_USER_AGENT` | ⚠️ | — | Required by SEC EDGAR when querying filings (must include contact email) |
| `EDGAR_MAX_RESULTS` | ❌ | `3` | Max SEC filings fetched per query |
| `EDGAR_MAX_CHUNKS_PER_FILING` | ❌ | `15` | Max evidence chunks retained per SEC filing |
| `EDGAR_CACHE_TTL_HOURS` | ❌ | `720` | SEC filing cache TTL |
| `EDGAR_RPS_LIMIT` | ❌ | `5.0` | SEC EDGAR requests-per-second cap |

### Example Queries Across Sources
- **Web + arXiv**: `"Compare RAG vs fine-tuning benchmarks for domain-specific LLMs"`
- **arXiv**: `"Recent papers on Speculative Decoding and KV-cache compression methods"`
- **SEC EDGAR**: `"What supply chain risk factors and revenue drivers did Apple (AAPL) report in its 10-K?"`
- **API forced sources**: `POST /research` with `{"query": "...", "sources": ["arxiv", "edgar"]}`

---

## 📎 Structured Citation Model

Citations are tracked end-to-end using source-agnostic models in `src/state.py` (`web`, `arxiv`, and `edgar` are supported by `SourceType`):

- **`SourceDocument`** — Keyed by stable ID (`S1`, `S2`, …) in `ResearchState.sources`, merged across parallel `Send` branches with normalized URL/ID deduplication.
- **`EvidenceChunk`** — Quotable text segments (`S1-C1`, `S1-C2`, …) stored in `ResearchState.evidence`.
- **`Claim`** — Analytical assertions linked to `cited_chunk_ids`.
- **Verification & References** — The Writer validates every `[Sx]` / `[Sx-Cy]` tag against `state.sources` / `state.evidence`, strips unknown IDs, and builds `## References` deterministically in code. The Critic verifies cited claims against their chunks and records `citation_support_rate`.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|:---|:---|:---|
| `POST` | `/research` | Start a new research session |
| `GET` | `/research/{id}/stream` | SSE stream of agent updates |
| `POST` | `/research/{id}/feedback` | Submit HITL feedback |
| `GET` | `/research/{id}/status` | Check session status |
| `GET` | `/sessions` | List past research sessions |
| `GET` | `/health` | Health check |

---

## 🧪 Evaluation

Run the LangSmith evaluation suite (requires `LANGSMITH_API_KEY`):

```bash
make eval
```

Evaluates output on four criteria using LLM-as-judge:
- **Relevance** — Does the report answer the research query?
- **Accuracy** — Are citations properly used and verifiable?
- **Completeness** — Are all key aspects of the topic covered?
- **Coherence** — Is the report well-structured and readable?

---

## 💡 Design Decisions

| Decision | Rationale |
|:---|:---|
| **LangGraph over CrewAI** | Finer control over state, routing, and parallel execution |
| **Manual Supervisor** | Better prompt engineering control vs automated routing |
| **Send API for parallelism** | Dynamic fan-out based on runtime task count |
| **SQLite for persistence** | Zero-config, perfect for portfolio demos |
| **Tavily Extract + fallback** | Clean extraction with free-tier budget awareness |
| **Token-bucket rate limiter** | Stays within Gemini free tier RPM limits |

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

# CoreSearchEngine — GitHub Technical Documentation Search Engine

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-72%20passed-brightgreen.svg)](#10-testing--verification)
[![IR Models](https://img.shields.io/badge/models-TF--IDF%20%7C%20BM25-orange.svg)](#7-retrieval-models--exact-formulas)
[![Dependencies](https://img.shields.io/badge/runtime%20deps-requests%20%7C%20markdown--it--py-lightgrey.svg)](#4-setup--installation)

An academic **Information Retrieval (IR)** search engine built **from scratch** in Python to collect, process, index, search, and evaluate English `README` documentation from **2,000 public Game Development GitHub repositories**—comparing classical **TF-IDF** and **Okapi BM25** with zero third-party IR libraries, zero semantic/LLM models, and **~1 ms** offline search latency.

---

## Table of Contents

1. [Project Overview & Objectives](#1-project-overview--objectives)
2. [Scope & Design Guardrails](#2-scope--design-guardrails)
3. [System Architecture & Pipeline Overview](#3-system-architecture--pipeline-overview)
4. [Setup & Installation](#4-setup--installation)
5. [End-to-End Pipeline Walkthrough (Phases 2–7)](#5-end-to-end-pipeline-walkthrough-phases-27)
6. [Dataset, Processing & Index Summary](#6-dataset-processing--index-summary)
7. [Retrieval Models & Exact Formulas](#7-retrieval-models--exact-formulas)
8. [Evaluation Results & Error Analysis](#8-evaluation-results--error-analysis)
9. [Backend & Android Integration (Phase 8)](#9-backend--android-integration-phase-8)
10. [Testing & Verification](#10-testing--verification)
11. [Project Structure](#11-project-structure)
12. [Known Limitations & Troubleshooting](#12-known-limitations--troubleshooting)
13. [Release Checklist & Documentation Map](#13-release-checklist--documentation-map)

---

## 1. Project Overview & Objectives

Developers regularly search GitHub for implementation guides, architecture patterns, and engine-specific tooling. **CoreSearchEngine** focuses specifically on **Game Development (`Game Dev`)** documentation stored in repository `README` files.

**Example Query:**
```text
How to implement Object Pooling in Unity?
```

**Core Objectives:**
- Build a reproducible offline **Indexing Pipeline** over **2,000** public English Game Dev GitHub repositories.
- Guarantee **100% document–query preprocessing parity** by sharing a single normalization and stop-word module across indexing and searching.
- Implement **Inverted Indexing**, **TF-IDF**, **Okapi BM25**, and **IR evaluation metrics (`P@K`, `R@K`, `F1@K`, `AP`, `MAP`)** cleanly from scratch in Python.
- Evaluate both models fairly using **blinded Cranfield result pooling** and human binary relevance judgments keyed by GitHub's immutable `repo_id`.
- Expose a clean, thread-safe, **read-only public facade (`src.engine.CoreSearchEngine`)** ready for Backend and Android integration with **zero GitHub API calls at search time**.

---

## 2. Scope & Design Guardrails

| Category | Decision |
|---|---|
| Data Source | Public GitHub repositories via official GitHub REST API (`X-GitHub-Api-Version: 2026-03-10`, configurable) |
| Domain & Size | Game Development (`Game Dev`) — **2,000** unique English repositories |
| Indexed Content | Root `README` prose (code blocks removed) + `name`, `description`, `topics` |
| Programming Language | Python 3.12+ (tested on **Python 3.14.7**) |
| Runtime Dependencies | `requests`, `markdown-it-py` *(dev: `pytest`)* — pure standard library everywhere else |
| Storage | SQLite (`sqlite3`) + one-shot startup in-memory snapshot for thread-safe reads |
| Retrieval Models | From-scratch **TF-IDF** (sublinear TF + L2 cosine norm) and **Okapi BM25** |
| **Out of Scope** | Source-code crawling, issues/PRs/trees, external link crawling, non-English repos, stemming/lemmatization, semantic/vector search, LLMs, third-party IR engines (`scikit-learn`, `rank_bm25`, Whoosh, Elasticsearch, SQLite FTS5, FAISS), ORMs, Docker/K8s, auth systems, and Android UI code |

### Key Engineering Safeguards
- **Immutable `raw_readme`:** Raw READMEs are never overwritten, so preprocessing and indexing can be re-run cleanly without re-crawling GitHub.
- **Stable Identity (`repo_id`):** GitHub's numeric `repo_id` is used for deduplication and `relevance_judgments.json` so annotations survive database rebuilds.
- **Separate IDF Calculations:** TF-IDF uses Phase 4's stored `smooth_ln` IDF, whereas **BM25 computes its own non-negative `IDF_BM25` strictly from `N` and `df`**.
- **Single Source of Truth:** `src/query/` directly imports `src/processing/text_normalizer.py` and `src/processing/stopword_filter.py` (verified by automated parity and AST import tests).
- **Deterministic Outputs:** Postings sorted by `doc_id`, ties broken by `(-score, doc_id)`, and all math guarded against division by zero, `NaN`, and `Inf`.
- **Read-Only Offline Search:** Runtime search opens SQLite files in `mode=ro`, requires no `GITHUB_TOKEN`, and makes zero network requests.

---

## 3. System Architecture & Pipeline Overview

The engine is divided into **two strictly independent pipelines**:

### 3.1 Indexing Pipeline (Offline)
```text
GitHub REST API (configurable version: 2026-03-10)
        │
        ▼
Repository Crawler (src/crawler/)
  ├─ Segmented Game Dev sub-topic queries (beats 1,000-result cap)
  ├─ Stage A pre-fetch filter (repo_id dedup, fork, archived, stars > 30, awesome-*)
  ├─ README fetcher (<= 1 MB, Base64 UTF-8, readme_sha + readme_sha256)
  └─ Stage B post-fetch filter (temp in-memory strip for length & English check)
        │
        ▼
Raw SQLite Storage (data/raw/core_search.db — raw_readme untouched)
        │
        ▼
Document Processing (src/processing/)
  ├─ markdown-it-py extraction (drops code blocks, images, badges, HTML, URLs)
  ├─ Shared text_normalizer.py (NFKC, lowercase, tech tokens, drop pure numbers)
  └─ Shared stopword_filter.py (~280 curated non-technical English stopwords)
        │
        ▼
Inverted Index Construction (src/indexing/)
  └─ Standalone SQLite index (data/index/inverted_index.db)
     tables: doc_stats, terms, postings, index_meta
```

### 3.2 Search Pipeline (Online — Zero Network Access)
```text
User Query
        │
        ▼
Public Facade: CoreSearchEngine (src/engine/)
        │
        ▼
Query Processing (src/query/ — reuses Phase 3 normalizer & stopwords)
        │
        ▼
Inverted Index Lookup (in-memory thread-safe snapshot loaded once at startup)
        │
        ▼
Retrieval & Ranking (src/retrieval/)
  ├─ TF-IDF (sublinear TF + L2 cosine norm — default)
  └─ Okapi BM25 (tuned k1=2.0, b=0.75)
        │
        ▼
Result Enrichment (lightweight in-memory metadata snapshot; no raw_readme)
        │
        ▼
JSON-Serializable Response → Backend API / Android Client
```

### 3.3 Development Phases (All Complete)

| Phase | Name | Package | Status |
|---|---|---|---|
| Phase 0 | Project Overview | `PROJECT_OVERVIEW.md` | Complete |
| Phase 1 | Research & Architecture | `docs/architecture/` | Complete |
| Phase 2 | GitHub Crawler | `src/crawler/` | Complete |
| Phase 3 | Document Processing | `src/processing/` | Complete |
| Phase 4 | Index Construction | `src/indexing/` | Complete |
| Phase 5 | Query Processing | `src/query/` | Complete |
| Phase 6 | Retrieval & Ranking | `src/retrieval/` | Complete |
| Phase 7 | Evaluation & Optimization | `src/evaluation/` | Complete |
| Phase 8 | Integration & Delivery | `src/engine/` | Complete |

---

## 4. Setup & Installation

### Prerequisites
- **Python 3.12+** (verified on Python 3.14.7)
- **Git**
- **`uv`** (recommended) or standard `pip` + `venv`
- A **GitHub Personal Access Token (PAT)** — *needed ONLY if re-running Phase 2 crawling*

### 4.1 Clone & Install Dependencies

#### Using `uv` (Recommended)
```bash
git clone <your-repo-url> CoreSearchEngine
cd CoreSearchEngine
uv sync
```

*(Starting a fresh repo from scratch with `uv`?)*
```bash
uv init --bare --python 3.12
uv add requests markdown-it-py
uv add --dev pytest
uv export --no-hashes --no-dev -o requirements.txt
```

#### Using `pip` + `venv`
```bash
git clone <your-repo-url> CoreSearchEngine
cd CoreSearchEngine

python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 4.2 Create a GitHub PAT (Crawling Only)
You do **not** need a repository to create a token:
1. GitHub → Profile Picture → **Settings** → **Developer settings** → **Personal access tokens** → **Fine-grained tokens** → **Generate new token**.
2. Set **Token name** (e.g. `CoreSearchEngine-Crawler`), **Expiration** (e.g. `30 days`), and **Repository access: Public repositories** (read-only access to public repos is included by default; no write permissions needed).
3. Copy the generated token (`github_pat_...`) immediately.

### 4.3 Configure `.env` (Crawling Only)
```bash
# macOS / Linux:
cp .env.example .env

# Windows (PowerShell):
Copy-Item .env.example .env
```

Edit `.env` (already ignored by `.gitignore` — **never commit it or paste your real token into issues/chats**):
```env
GITHUB_TOKEN=github_pat_your_actual_token_here
GITHUB_API_VERSION=2026-03-10
CRAWL_TARGET_TOTAL=2000
CRAWL_DB_PATH=data/raw/core_search.db
CRAWL_REPORT_PATH=data/raw/crawl_report.json
```

Quick safe verification (does **not** print your token):
```bash
uv run python -c "from src.crawler.config import CrawlerConfig; print(CrawlerConfig.from_env().safe_summary()['has_github_token'])"
# Expected output: True
```

*(Note: `config.py` uses `encoding="utf-8-sig"`, so `.env` files saved with a Windows PowerShell UTF-8 BOM load cleanly.)*

### 4.4 `pyproject.toml` Pytest Configuration
Ensure `pyproject.toml` includes:
```toml
[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
```

---

## 5. End-to-End Pipeline Walkthrough (Phases 2–7)

> **SQLite DB Note:** Local database files (`data/raw/*.db`, `data/index/*.db`) are gitignored. Re-run Phases 2–4 below to reproduce them cleanly from scratch. Reports and evaluation JSONs live under `data/`.

### Phase 2 — GitHub Crawler
```bash
# 1. Small smoke test (12 repos across 2 topics -> separate smoke_test.db)
uv run python -m src.crawler.runner --smoke-test

# 2. Full resumable crawl (2,000 unique English Game Dev READMEs, ~21 min)
uv run python -m src.crawler.runner --resume
```
- **Flags:** `--target`, `--per-topic`, `--dry-run`, `--resume`, `--smoke-test`, `--db`, `--report`, `--env`, `--verbose`.
- Safe to interrupt with `Ctrl+C` — already-saved rows stay committed and `--resume` continues where it left off.
- **Outputs:** `data/raw/core_search.db`, `data/raw/crawl_report.json`.

### Phase 3 — Document Processing
```bash
uv run python -m src.processing.runner --force
```
- **Flags:** `--db`, `--report`, `--limit`, `--dry-run`, `--force`, `--verbose`.
- Uses `markdown-it-py` (`MarkdownIt("commonmark").enable("table").enable("strikethrough")`) with zero extra dependencies.
- Never mutates `raw_readme`; writes `processed_text`, `processed_at`, and `token_count`.
- **Outputs:** updated `data/raw/core_search.db`, `data/processed/processing_report.json`.

### Phase 4 — Inverted Index Construction
```bash
# Build index, persist atomically, and verify all mathematical invariants
uv run python -m src.indexing.runner --rebuild

# Standalone verification or stats inspection
uv run python -m src.indexing.runner --verify
uv run python -m src.indexing.runner --stats
```
- Opens `data/raw/core_search.db` strictly **read-only**.
- Supports atomic `add_document`, `update_document`, and `remove_document` (`src/indexing/index_updater.py`) with orphan term pruning and global IDF/`avgdl` recomputation.
- Verifies `df == COUNT(postings)`, `idf == formula(N, df)`, `doc_length == SUM(tf)`, `N`, `avgdl`, zero orphan terms, and zero orphan postings.
- **Outputs:** `data/index/inverted_index.db`, `data/index/index_report.json`.

### Phase 5 — Query Processing Inspection
```bash
# Built-in 14-query Game Dev + edge-case inspection batch
uv run python -m src.query.runner

# Single query
uv run python -m src.query.runner --query "A* pathfinding in Godot"
```
- Reuses `src/processing/text_normalizer.py` and `src/processing/stopword_filter.py` directly.
- Handles `empty_input`, `only_punctuation`, `only_stopwords`, `too_long`, and `truncated` explicitly.

### Phase 6 — Live Retrieval & Ranking (CLI)
```bash
# Side-by-side TF-IDF vs BM25 search
uv run python -m src.retrieval.runner --query "How to implement Object Pooling in Unity?" --model both --top-k 5
uv run python -m src.retrieval.runner --query "A* pathfinding in Godot" --model both --top-k 5

# 11-query qualitative sanity check
uv run python -m src.retrieval.runner --sanity-check
```
- **Output:** `data/retrieval/sanity_check.json`.

### Phase 7 — Evaluation & Parameter Tuning
```bash
# 1. Build blinded, shuffled candidate pool (both TF-IDF & BM25 at pool_k=10)
uv run python -m src.evaluation.runner --pool

# 2. Resumable human annotation (1 = relevant, 0 = not, s = skip, q = save & quit)
uv run python -m src.evaluation.runner --annotate

# 3. Run Baseline Comparison + Error Analysis + Controlled Parameter Optimization
uv run python -m src.evaluation.runner --all-eval
```
- **Outputs:** `data/evaluation/test_queries.json`, `annotation_pool.json`, `relevance_judgments.json`, `baseline_results.json`, `error_analysis.json`, `optimization_results.json`, and `docs/reports/EVALUATION_REPORT.md`.

---

## 6. Dataset, Processing & Index Summary

### 6.1 Crawled Corpus (`data/raw/crawl_report.json`)
- **Total Collected:** `2,000 / 2,000` unique public English Game Dev repositories (`integrity_check.ok: true`)
- **Snapshot Hash (`raw_readme`):** `719edf4cdec75fdf6d4f24fb717d7d72a74a09ac1558a6c9a7372e00dda80acc`
- **GitHub API Version:** `2026-03-10`
- **Crawl Efficiency:** `1,259.46s` (~21 min), `2,322` total API requests, `31` search pages, `2,830` candidates discovered, `0` rate-limit waits, `0` `incomplete_results`

| Primary Sub-Topic | Search Query | Collected |
|---|---|---:|
| `unity` | `topic:unity stars:>30 fork:false archived:false` | 450 |
| `godot` | `topic:godot stars:>30 fork:false archived:false` | 350 |
| `game-development` | `topic:game-development stars:>30 fork:false archived:false` | 350 |
| `game-engine` | `topic:game-engine stars:>30 fork:false archived:false` | 300 |
| `unreal-engine` | `topic:unreal-engine stars:>30 fork:false archived:false` | 300 |
| `shaders` | `topic:shaders stars:>30 fork:false archived:false` | 250 |

*(Overflow fallback topics configured: `ecs`, `bevy`, `sdl2`, `gamedev` — not needed as all primary quotas were met.)*

- **Skip Counts:** `duplicate_repo_id` (456), `non_english` (176), `too_short` (100), `awesome_list` (87), `missing_readme` (5).
- **Top Languages:** `C#` (487), `C++` (443), `GDScript` (207), `Python` (123), `Rust` (118), `JavaScript` (106), `TypeScript` (103), `C` (83), `Unknown` (60), `Java` (36), `ShaderLab` (27), `Go` (23), `GLSL` (22), `Kotlin` (19), `Swift` (19), `HLSL` (13).

### 6.2 Processing & Tokenization Decisions
- **Markdown Cleaning:** Strips fenced/tilde/unclosed/indented code blocks, images, linked badges, HTML comments/scripts/styles/tags (keeping safe inner text), and raw URLs. Preserves headings, paragraphs, blockquotes, lists (checkboxes stripped), table cell text, meaningful link anchors, and inline code text (backticks removed).
- **Tech-Aware Tokenization (`src/processing/text_normalizer.py`):**
  - Preserves `c++`, `g++`, `c#`, `f#`, `a*`, `.net`, dotted names (`node.js`, `three.js`, `asp.net`, `socket.io`, etc.), and alphanumeric terms (`2d`, `3d`, `ue5`, `dx12`, `webgl2`).
  - Splits hyphens, slashes, dashes, and underscores cleanly (`object-pooling` → `object`, `pooling`; `foo/bar` → `foo`, `bar`).
  - Drops standalone pure numbers (`drop_pure_numbers=True` removes `0`, `1`, `2`, `2026` from split version strings).
  - Strips possessive `'s` (`Unity's` → `unity`).
- **Curated Stopwords (`src/processing/stopwords_en.txt`):** ~280 pure grammatical words + README filler words (including `also`, `one`, `use`/`used`/`uses`/`using`, `see`/`seen`, `there`, `t`, `ll`, `ve`). Deliberately preserves short tech terms & core Game Dev nouns (`c`, `d`, `r`, `go`, `ai`, `io`, `db`, `ui`, `ux`, `os`, `2d`, `3d`, `vr`, `ar`, `gl`, `fx`, `ecs`, `fps`, `a*`, `game`, `engine`, `state`, `system`, `index`, `open`, `world`, `feel`).

### 6.3 Final Inverted Index Stats (`index_meta`)
- **Indexed Documents (`N`):** `2,000` (`0` failed, `0` skipped, `0` empty)
- **Unique Vocabulary Size:** `53,100` terms
- **Average Document Length (`avgdl`):** `596.3385` tokens
- **Stored TF-IDF IDF Formula:** `smooth_ln` → $\ln\!\left(\frac{N + 1}{\text{df} + 1}\right) + 1.0$
- **Integrity Verification:** `ok = True` (all invariants verified)

---

## 7. Retrieval Models & Exact Formulas

Both models inherit from `BaseRetriever`, skip OOV terms safely, break ties deterministically by `(-score, doc_id)`, and read exclusively from the in-memory `InvertedIndex` snapshot.

### 7.1 TF-IDF (`src/retrieval/tfidf_retriever.py` — Default Model)
$$w_{\text{tf}}(t, D) = 1 + \ln(\text{tf}(t, D)), \qquad \text{IDF}_{\text{smooth}}(t) = \ln\!\left(\frac{N + 1}{\text{df}(t) + 1}\right) + 1.0$$

$$\text{score}_{\text{TF-IDF}}(D, Q) = \frac{\sum_{t \in Q} \text{qtf}(t, Q) \cdot w_{\text{tf}}(t, D) \cdot \text{IDF}_{\text{smooth}}(t)}{\sqrt{\sum_{t' \in D} \left(w_{\text{tf}}(t', D) \cdot \text{IDF}_{\text{smooth}}(t')\right)^2}}$$

*(L2 document norms are precomputed once at startup directly from `InvertedIndex`.)*

### 7.2 Okapi BM25 (`src/retrieval/bm25_retriever.py` — Selectable Alternative)
Computes its own non-negative Robertson–Sparck Jones / Lucene IDF directly from `N` and `df` (**never** reuses stored TF-IDF `idf`):

$$\text{IDF}_{\text{BM25}}(t) = \ln\!\left(\frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5} + 1.0\right)$$

$$\text{score}_{\text{BM25}}(D, Q) = \sum_{t \in Q} \text{qtf}(t, Q) \cdot \text{IDF}_{\text{BM25}}(t) \cdot \frac{\text{tf}(t, D) \cdot (k_1 + 1)}{\text{tf}(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

- Baseline defaults evaluated in Phase 7: `k1 = 1.5, b = 0.75`.
- Tuned Phase 8 runtime defaults: **`k1 = 2.0, b = 0.75`**.

---

## 8. Evaluation Results & Error Analysis

Evaluated on **20 diverse Game Dev queries** (`5` natural language, `8` keyword, `7` technical term) using blinded Cranfield pooling (`pool_k = 10` per model, `311` unique pairs, **`299 / 311` labeled** — `101` relevant, `198` non-relevant).

### 8.1 Macro-Averaged Results

| Model | P@5 | P@10 | R@5 | R@10 | F1@5 | F1@10 | MAP | Mean / p95 Latency |
|---|---|---|---|---|---|---|---|---|
| **TF-IDF** *(sublinear + L2 norm — **default**)* | **0.4000** | **0.3700** | **0.3843** | **0.7235** | **0.3739** | **0.4700** | **0.4721** | **1.02 / 1.71 ms** |
| **BM25** *(baseline `k1=1.5, b=0.75`)* | 0.3700 | 0.3100 | 0.3385 | 0.5840 | 0.3378 | 0.3871 | 0.3739 | 1.09 / 1.92 ms |
| **BM25** *(tuned `k1=2.0, b=0.75`)* | — | 0.3200 | — | — | — | — | 0.3846 | — |

- **Head-to-Head AP (baseline):** **TF-IDF wins `13`**, **BM25 wins `6`**, **Ties `1`**.

### 8.2 TF-IDF Ablation Study

| `sublinear_tf` | `use_length_norm` | MAP | P@10 |
|---|---|---:|---:|
| **`True`** | **`True`** *(Best / Default)* | **`0.4721`** | **`0.370`** |
| `False` | `True` | `0.3094` | `0.235` |
| `True` | `False` | `0.1545` | `0.150` |
| `False` | `False` | `0.0740` | `0.060` |

Combining **sublinear TF** and **L2 cosine length normalization** yielded a **6.4× MAP improvement** over raw unnormalized TF-IDF.

### 8.3 Key Error-Analysis Insights
- **Length-Bias Trade-Off:** L2-normalized TF-IDF strongly favored concise, focused READMEs (`62–329` tokens), winning short targeted queries (`q02`, `q07`, `q15`, `q19`). BM25 allowed longer, multi-topic READMEs (`344–1,628` tokens) to compete, decisively beating TF-IDF on deeper technical queries (`q10` `+0.429`, `q04` `+0.421`, `q20` `+0.270`, `q03` `+0.184`, `q13` `+0.144`).
- **BM25 Tuning Stability:** Raising `k1` from `1.5` → `2.0` (with `b = 0.75`) improved **14 of 20 queries** (hurt 3, unchanged 3), with a tighter odd/even query split gap (`0.1322`) than TF-IDF (`0.2848`).
- **Labeling Caveat:** Single-annotator noise noticeably affected `q01` (`-0.893` swing) and `q17` (`num_rel = 0`); per project integrity policy, **frozen qrels were never retroactively modified**.

Full per-query tables and discussion: **[`docs/reports/EVALUATION_REPORT.md`](docs/reports/EVALUATION_REPORT.md)**.

---

## 9. Backend & Android Integration (Phase 8)

Backend code imports **only** from `src.engine` — initialize **once** at startup and reuse across threads:

```python
from src.engine import (
    CoreSearchEngine,
    EngineConfig,
    IndexUnavailableError,
    InvalidSearchRequestError,
)

engine = CoreSearchEngine(EngineConfig.from_env())

# Health check (no local paths or secrets exposed)
health = engine.health_check()

# Search (defaults: model="tfidf", top_k=10; also supports model="bm25")
try:
    result = engine.search(
        "How to implement Object Pooling in Unity?",
        top_k=10,
        model="tfidf",
    )
except InvalidSearchRequestError as exc:
    error_json = exc.to_dict()   # Map to HTTP 400
except IndexUnavailableError as exc:
    error_json = exc.to_dict()   # Map to HTTP 503

engine.close()
```

### Environment Variable Overrides (Runtime)

| Variable | Default | Purpose |
|---|---|---|
| `SEARCH_INDEX_DB_PATH` | `data/index/inverted_index.db` | Inverted Index SQLite file |
| `SEARCH_METADATA_DB_PATH` | `data/raw/core_search.db` | Repository metadata SQLite file |
| `SEARCH_DEFAULT_MODEL` | `tfidf` | Default model (`tfidf` or `bm25`) |
| `SEARCH_DEFAULT_TOP_K` | `10` | Default result count |
| `SEARCH_MAX_TOP_K` | `100` | Maximum allowed `top_k` |

### Suggested HTTP Mapping (Backend → Android)
- `GET /search?q=...&top_k=10&model=tfidf` → `200 OK` (`ok`, `empty_query`, `no_results`) | `400 Bad Request` (`invalid_request`) | `503 Service Unavailable` (`index_unavailable`)
- `GET /health` → `200 OK` (`status="ok"`) | `503 Service Unavailable` (`status="unavailable"`)

### Sample Response (`status="ok"`)
```json
{
  "query": "How to implement Object Pooling in Unity?",
  "normalized_terms": ["implement", "object", "pooling", "unity"],
  "model": "tfidf",
  "top_k": 2,
  "total_matched": 962,
  "execution_time_ms": 1.02,
  "status": "ok",
  "results": [
    {
      "doc_id": 123,
      "repo_id": 456789,
      "rank": 1,
      "score": 0.305312,
      "full_name": "JanSeliv/PoolManager",
      "name": "PoolManager",
      "url": "https://github.com/JanSeliv/PoolManager",
      "description": "Open-source plugin that helps reuse objects in UE5.7",
      "language": "C++",
      "stars": 191,
      "topics": ["object-pooling", "gamedev"],
      "updated_at": "2026-12-01T00:00:00Z",
      "snippet": "Open-source plugin that helps reuse objects in UE5.7",
      "matched_terms": ["object", "pooling"]
    }
  ]
}
```

Full schemas, all error payloads, and index refresh workflow: **[`docs/integration/BACKEND_INTEGRATION.md`](docs/integration/BACKEND_INTEGRATION.md)**.

---

## 10. Testing & Verification

All automated tests run **100% offline** (mocked HTTP, temp/in-memory SQLite, hand-calculated IR math):

```bash
uv run pytest -v
```

**Verified Result:** **`72 passed, 3 warnings in 1.71s`** *(3 harmless `PytestCollectionWarning` notices because dataclass `TestQuery` starts with `Test` — add `__test__ = False` if you want 0 warnings).*

| Test Suite | Covers |
|---|---|
| `tests/test_crawler_*.py` | BOM `.env` loading, auth/API version headers, `401`/`403`/`404`/`422`/`429`/`5xx`, star slicing, Base64 decode, `awesome-*`, English filter, SQLite idempotency, resume, snapshot hash |
| `tests/test_processing_*.py` | `markdown-it-py` extraction (code blocks, badges, links, tables, HTML), NFKC/tech tokenization, pure-number drop, stopwords, `raw_readme` immutability, batch runner error isolation |
| `tests/test_indexing_*.py` | Hand-calculated `TF`/`DF`/`IDF`/`avgdl`, duplicate guards, FK & schema idempotency, atomic rollback, round-trip equality, incremental add/update/remove matching rebuild, corruption check |
| `tests/test_query_*.py` | Validation, control-char cleanup, overflow policy, edge statuses, **100% doc–query token parity**, AST check confirming zero SQLite/network imports |
| `tests/test_retrieval_*.py` | Hand-calculated TF-IDF & BM25, BM25 `IDF` independence, length norm & TF saturation properties, tie-breaking, metadata enrichment, `SearchEngine` facade |
| `tests/test_evaluation_*.py` | Hand-calculated `P@K`/`R@K`/`F1@K`/`AP`/`MAP`, blinded pooling, qrels validators, evaluator aggregation, deterministic optimizer |
| `tests/test_integration_e2e.py` | Full synthetic pipeline, JSON contract keys, edge/error handling, read-only DB checksum invariance, optional real 2,000-repo DB smoke check |

---

## 11. Project Structure

```text
CoreSearchEngine/
├── README.md
├── PROJECT_OVERVIEW.md             # Phase 0 overview (P0-00.md)
├── AGENTS.md                       # Persistent project guardrails
├── pyproject.toml                  # uv & pytest configuration
├── requirements.txt                # Minimal pinned runtime deps
├── .env.example                    # Safe environment template
├── .gitignore
├── docs/
│   ├── architecture/               # Phase 1 design specs
│   ├── integration/
│   │   └── BACKEND_INTEGRATION.md  # Backend & Android contract guide
│   └── reports/
│       ├── EVALUATION_REPORT.md    # Full TF-IDF vs BM25 report
│       └── FINAL_DELIVERY_CHECKLIST.md
├── src/
│   ├── crawler/                    # Phase 2: config, github_client, repo_searcher, readme_fetcher, filters, storage, runner
│   ├── processing/                 # Phase 3: config, stopwords_en.txt, markdown_cleaner, text_normalizer, stopword_filter, document_processor, runner
│   ├── indexing/                   # Phase 4: config, schema, statistics, index_model, index_builder, index_store, index_updater, runner
│   ├── query/                      # Phase 5: config, validator, models, query_processor, runner
│   ├── retrieval/                  # Phase 6: config, models, base_retriever, tfidf_retriever, bm25_retriever, result_generator, search_engine, runner
│   ├── evaluation/                 # Phase 7: config, models, metrics, pooling, evaluator, optimizer, runner
│   └── engine/                     # Phase 8: __init__, config, exceptions, interface
├── tests/                          # 72 automated offline pytest tests
└── data/
    ├── raw/                        # crawl_report.json (*.db gitignored)
    ├── processed/                  # processing_report.json
    ├── index/                      # index_report.json (*.db gitignored)
    ├── retrieval/                  # sanity_check.json
    └── evaluation/                 # test_queries, annotation_pool, relevance_judgments, baseline, error_analysis, optimization
```

---

## 12. Known Limitations & Troubleshooting

### Known Limitations
- **Single-Domain Corpus:** Indexed strictly for Game Development; out-of-domain queries intentionally return weak/empty matches.
- **README-Only & No Code Blocks:** Details buried exclusively inside source code, wikis, or external docs are not indexed.
- **Pure Lexical Matching:** No stemming/lemmatization or semantic synonyms (`pool` vs. `pooling`), and OR-matching does not strictly require engine keywords (`Unity`/`Godot`/`Unreal`) to match.
- **Evaluation Constraints:** Single-annotator judgments (`299 / 311` pairs), Cranfield pooling bias on `Recall@K`, binary relevance simplification, and small 20-query set variance.
- **Static Snapshot:** GitHub updates are not reflected until offline Phases 2–4 are re-run.

### Common Troubleshooting
- **`ModuleNotFoundError: No module named 'src'` in `pytest`:** Ensure `[tool.pytest.ini_options]` has `pythonpath = ["."]` in `pyproject.toml`, or run `uv run python -m pytest -v`.
- **`has_github_token: False` on Windows:** PowerShell's `Set-Content -Encoding utf8` adds a UTF-8 BOM. `src/crawler/config.py` uses `encoding="utf-8-sig"` to handle it; double-check `.env` has `GITHUB_TOKEN=github_pat_...` and is saved.
- **600+ untracked files in Git:** Make sure `.gitignore` excludes `.venv/`, `.env`, and `*.db`.
- **`IndexUnavailableError` on startup:** Run Phases 2–4 to generate `data/raw/core_search.db` and `data/index/inverted_index.db`, or set `SEARCH_INDEX_DB_PATH` / `SEARCH_METADATA_DB_PATH`.
- **PowerShell pipe errors inside `python -c "..."`:** Use a single-quoted here-string (`@' ... '@ | uv run python -`) instead of double quotes when scripts contain `|`.

---

## 13. Release Checklist & Documentation Map

- **`docs/integration/BACKEND_INTEGRATION.md`** — Backend/Android integration guide, schemas & payloads.
- **`docs/reports/EVALUATION_REPORT.md`** — Complete Phase 7 methodology, per-query metrics, error analysis & optimization study.
- **`docs/reports/FINAL_DELIVERY_CHECKLIST.md`** — Verification of all 9 deliverables from `PROJECT_OVERVIEW.md` (`v1.0.0`).
- **Final Release Hygiene:**
  ```bash
  uv export --no-hashes --no-dev -o requirements.txt
  git status --short   # Verify .env and *.db are NOT tracked
  uv run python -c "from src.engine import CoreSearchEngine; e=CoreSearchEngine(); print(e.health_check()); e.close()"
  uv run pytest -v
  ```
# Backend & Android Integration Guide — CoreSearchEngine

**Document ID:** `P8-03`  
**Version:** `1.0.0`  
**Public Entry Point:** `src.engine` (`CoreSearchEngine`, `EngineConfig`)

---

## 1. Overview & Architecture Boundary

`CoreSearchEngine` is an **offline** classical Information Retrieval (IR) engine indexing **2,000 English Game Development GitHub repository README files**.

- Backend callers import **only** from `src.engine` — never from `src.crawler`, `src.processing`, `src.indexing`, `src.query`, or `src.retrieval` internals, and never query SQLite tables directly.
- **Zero GitHub API calls**, **zero network requests**, and **zero `GITHUB_TOKEN`** are needed at search time.
- The Inverted Index and lightweight repository metadata are loaded into memory **once at startup** in **read-only mode**, making concurrent reads thread-safe and ~1 ms per query.

---

## 2. Quick-Start Python Integration

Initialize `CoreSearchEngine` **once** when your Backend service starts, reuse it across all requests, and close it on shutdown:

```python
from src.engine import (
    CoreSearchEngine,
    EngineConfig,
    IndexUnavailableError,
    InvalidSearchRequestError,
)

# 1. Initialize once at startup (optional env-var overrides via EngineConfig.from_env())
config = EngineConfig.from_env()
engine = CoreSearchEngine(config)

# 2. Readiness check
health = engine.health_check()
print(health["status"], health["total_docs"], health["default_model"])

# 3. Search (defaults: model="tfidf", top_k=10)
try:
    result = engine.search(
        "How to implement Object Pooling in Unity?",
        top_k=10,
        model="tfidf",  # or "bm25" (tuned k1=2.0, b=0.75)
    )
except InvalidSearchRequestError as exc:
    # Map to HTTP 400
    error_payload = exc.to_dict()
except IndexUnavailableError as exc:
    # Map to HTTP 503
    error_payload = exc.to_dict()

# 4. Clean shutdown
engine.close()


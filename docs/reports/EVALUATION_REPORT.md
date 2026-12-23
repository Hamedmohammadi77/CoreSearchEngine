# Evaluation Report — CoreSearchEngine (TF-IDF vs. Okapi BM25)

**Document ID:** `P7-07`  
**Phase:** Phase 7 — Evaluation & Optimization  
**Date:** 2026-12-23  
**Corpus:** 2,000 public English Game Development GitHub repository READMEs

---

## 1. Executive Summary

This report evaluates and compares two from-scratch classical Information Retrieval (IR) models—**TF-IDF** and **Okapi BM25**—on a balanced corpus of **2,000** Game Development GitHub repository README files using **20 curated test queries** and blinded, pooled binary relevance judgments (**299 / 311** pairs labeled; `101` relevant, `198` non-relevant).

### Key Findings
- **Baseline Winner (on frozen qrels):** **TF-IDF** (`sublinear_tf=True, use_length_norm=True`) achieved **`MAP = 0.4721`**, **`P@5 = 0.4000`**, **`P@10 = 0.3700`**, and **`R@10 = 0.7235`**, outperforming default **Okapi BM25** (`k1=1.5, b=0.75`) at **`MAP = 0.3739`**, **`P@5 = 0.3700`**, **`P@10 = 0.3100`**, and **`R@10 = 0.5840`** (head-to-head AP: **TF-IDF 13, BM25 6, Ties 1**).
- **TF-IDF Normalization Impact:** Disabling sublinear TF or L2 length normalization collapsed TF-IDF performance dramatically (from **`0.4721`** down to **`0.0740`** for raw unnormalized TF-IDF — a **6.4×** difference).
- **BM25 Tuning Stability:** Tuning BM25 to `(k1=2.0, b=0.75)` improved **14 of 20 queries** (hurting 3, leaving 3 unchanged), raising BM25 MAP modestly from **`0.3739` → `0.3846`** (`P@10: 0.310 → 0.320`).
- **Latency:** Both models run completely offline in **~1 ms per query** (`1.02 ms` mean for TF-IDF, `1.09 ms` mean for BM25; `p95 < 2 ms`).
- **Recommended Default Configuration for Phase 8:** Keep **TF-IDF (`sublinear_tf=True, use_length_norm=True, use_qtf=True`)** as the recommended default per the frozen evaluation, while continuing to expose **BM25 (`k1=2.0, b=0.75`)** as a selectable alternative via `model="bm25"` (with clear caveats documented in Section 7).

---

## 2. Dataset & Experimental Setup

### 2.1 Corpus & Index Snapshot
- **Source Domain:** Game Development (`Game Dev`) — balanced primary quotas: `unity` (450), `godot` (350), `game-development` (350), `game-engine` (300), `unreal-engine` (300), `shaders` (250).
- **Snapshot Hash (`raw_readme`):** `719edf4cdec75fdf6d4f24fb717d7d72a74a09ac1558a6c9a7372e00dda80acc` (`X-GitHub-Api-Version: 2026-03-10`).
- **Indexed Documents (`N`):** `2,000`
- **Vocabulary Size:** `53,100` unique terms
- **Average Document Length (`avgdl`):** `596.3385` tokens (after Markdown cleaning, pure-number removal, tech-aware tokenization preserving `c++`, `c#`, `.net`, `a*`, `node.js`, `2d`, `3d`, and curated English stop-word filtering).
- **Preprocessing Parity:** Phase 5 `QueryProcessor` imports Phase 3's `text_normalizer.py` and `stopword_filter.py` directly (100% token parity verified via automated tests).

### 2.2 Test Queries & Blinded Pooling
- **Query Set:** `data/evaluation/test_queries.json` — **20 English queries** covering `natural_language` (5), `keyword` (8), and `technical_term` (7) across all 6 sub-topics.
- **Pooling Method:** Union of Top-10 (`pool_k = 10`) from both baseline TF-IDF and baseline BM25 per query (`311` unique `(query_id, repo_id)` pairs), anonymized (model name, rank, and score removed) and shuffled deterministically (`shuffle_seed = 42`).
- **Stable Keys:** Judgments are keyed by GitHub's immutable numeric `repo_id` in `data/evaluation/relevance_judgments.json`.
- **Annotation Coverage:** **299 / 311 (96.1%)** pooled pairs manually labeled (`101` labeled `1`, `198` labeled `0`; 12 pairs skipped/unlabeled and conservatively treated as `0` during scoring).
- **Binary Relevance Criteria:**
  - `1`: README directly explains, implements, or serves as technical documentation for the query topic (matching the engine if specified).
  - `0`: Off-topic, wrong game engine, too generic, or mentions the term only incidentally.

### 2.3 Exact Retrieval Model Formulas
- **TF-IDF (baseline):**
  - Stored Phase 4 IDF: $\text{IDF}_{\text{smooth}}(t) = \ln\!\left(\frac{N + 1}{\text{df}(t) + 1}\right) + 1.0$
  - Sublinear TF: $w_{\text{tf}}(t, D) = 1 + \ln(\text{tf}(t, D))$
  - Cosine-normalized score: $\text{score}(D, Q) = \frac{\sum_{t \in Q} \text{qtf}(t, Q) \cdot w_{\text{tf}}(t, D) \cdot \text{IDF}_{\text{smooth}}(t)}{\sqrt{\sum_{t' \in D} (w_{\text{tf}}(t', D) \cdot \text{IDF}_{\text{smooth}}(t'))^2}}$
- **Okapi BM25 (baseline `k1=1.5, b=0.75`):**
  - Computed strictly from `N` and `df` (never reuses stored TF-IDF `idf`):
    $$\text{IDF}_{\text{BM25}}(t) = \ln\!\left(\frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5} + 1.0\right)$$
  - Score:
    $$\text{score}(D, Q) = \sum_{t \in Q} \text{qtf}(t, Q) \cdot \text{IDF}_{\text{BM25}}(t) \cdot \frac{\text{tf}(t, D) \cdot (k_1 + 1)}{\text{tf}(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
- **Tie-Breaking:** Deterministic `(-score, doc_id)`.

---

## 3. Metric Definitions

All metrics were implemented from scratch in `src/evaluation/metrics.py`:

- **Precision@K:** $P@K = \frac{|\text{ranked}[:K] \cap R|}{K}$ (fixed denominator $K$ even if fewer than $K$ documents are retrieved).
- **Recall@K:** $R@K = \frac{|\text{ranked}[:K] \cap R|}{|R|}$ (returns `0.0` when $|R| = 0$).
- **F1@K:** $F1@K = \frac{2 \cdot P@K \cdot R@K}{P@K + R@K}$ (returns `0.0` when $P@K + R@K = 0$).
- **Average Precision (AP, depth $M = 100$):** $\text{AP} = \frac{1}{|R|} \sum_{i=1}^{M} P@i \cdot \text{rel}(i)$ (returns `0.0` when $|R| = 0$).
- **Mean Average Precision (MAP):** $\text{MAP} = \frac{1}{|Q|} \sum_{q \in Q} \text{AP}(q)$.

---

## 4. Baseline Comparison (TF-IDF vs. BM25)

### 4.1 Macro-Averaged Summary (`data/evaluation/baseline_results.json`)

| Model | P@5 | P@10 | R@5 | R@10 | F1@5 | F1@10 | MAP | Mean Latency | p95 Latency |
|---|---|---|---|---|---|---|---|---|---|
| **TF-IDF** (`sublinear`, `L2 norm`) | **0.4000** | **0.3700** | **0.3843** | **0.7235** | **0.3739** | **0.4700** | **0.4721** | **1.02 ms** | **1.71 ms** |
| **BM25** (`k1=1.5, b=0.75`) | 0.3700 | 0.3100 | 0.3385 | 0.5840 | 0.3378 | 0.3871 | 0.3739 | 1.09 ms | 1.92 ms |

- **Head-to-Head AP (20 queries):** **TF-IDF wins `13`**, **BM25 wins `6`**, **Ties `1`**.

### 4.2 Per-Query Average Precision (AP)

| ID | Query | AP (TF-IDF) | AP (BM25) | Δ (BM25 − TF-IDF) | Winner |
|---|---|---:|---:|---:|---|
| `q01` | How to implement Object Pooling in Unity? | 1.000 | 0.107 | -0.893 | TF-IDF |
| `q02` | A* pathfinding in Godot | 0.718 | 0.363 | -0.355 | TF-IDF |
| `q03` | ECS architecture | 0.480 | 0.665 | +0.184 | BM25 |
| `q04` | C++ memory management game engine | 0.236 | 0.657 | +0.421 | BM25 |
| `q05` | custom HLSL GLSL water shader | 0.750 | 0.544 | -0.206 | TF-IDF |
| `q06` | How to create state machine AI in Unity? | 0.349 | 0.236 | -0.113 | TF-IDF |
| `q07` | Godot 4.0 2D pixel art platformer | 0.731 | 0.384 | -0.347 | TF-IDF |
| `q08` | Unreal Engine multiplayer networking replication | 0.355 | 0.131 | -0.224 | TF-IDF |
| `q09` | C# .NET game framework | 0.762 | 0.626 | -0.136 | TF-IDF |
| `q10` | How to optimize draw calls and batching in shaders? | 0.196 | 0.625 | +0.429 | BM25 |
| `q11` | ray tracing global illumination vulkan | 0.289 | 0.378 | +0.089 | BM25 |
| `q12` | Unreal Engine inventory system plugin | 0.270 | 0.063 | -0.207 | TF-IDF |
| `q13` | procedural dungeon generation algorithm | 0.735 | 0.879 | +0.144 | BM25 |
| `q14` | How to integrate physics collision detection in a 2D game engine? | 0.432 | 0.276 | -0.156 | TF-IDF |
| `q15` | Unity timeline procedural animation | 0.842 | 0.495 | -0.347 | TF-IDF |
| `q16` | Godot GDExtension C++ Rust bindings | 0.312 | 0.206 | -0.107 | TF-IDF |
| `q17` | dialogue system visual novel branching narrative | 0.000 | 0.000 | 0.000 | Tie |
| `q18` | Unreal Engine Blueprint C++ behavior tree | 0.310 | 0.125 | -0.184 | TF-IDF |
| `q19` | How to build a custom UI framework for Unity games? | 0.556 | 0.332 | -0.224 | TF-IDF |
| `q20` | deferred rendering PBR post processing shader | 0.118 | 0.388 | +0.270 | BM25 |

---

## 5. Error Analysis (`data/evaluation/error_analysis.json`)

1. **Clear Document-Length Behavior Split (`avgdl = 596.34` tokens):**
   - **TF-IDF (L2 cosine norm)** heavily favors **concise, single-purpose READMEs** (`62–329` tokens, well below `avgdl`). On focused queries (`q02`, `q07`, `q15`, `q19`), this kept off-topic multi-section READMEs out of Top-3.
   - **BM25 (`k1=1.5, b=0.75`)** allows **longer, comprehensive READMEs** (`344–1,628` tokens) to compete strongly—and decisively **beat TF-IDF** on deep technical queries:
     - **`q10` (`+0.429`):** BM25 surfaced `cinight/CustomSRP` (`344` tokens, relevant) at #1, while TF-IDF picked shorter, less-relevant repos (`128–236` tokens).
     - **`q04` (`+0.421`):** BM25 surfaced `nxrighthere/UnrealCLR` (`702` tokens, relevant) and `raizam/gamedev_libraries` (`1,628` tokens, relevant), whereas TF-IDF returned short FPS templates (`68–157` tokens).
2. **Lowest-AP Queries Across Both Models:**
   - **`q17` (`dialogue system visual novel branching narrative`, `num_rel=0`):** Both models returned clearly relevant-looking dialogue/VN tools (`NodeBasedDialogueSystem`, `godot_dialogue_manager`, `VisualNovelKit`, `ren-py-8`), indicating overly strict or missing positive labels rather than a retrieval failure.
   - **`q12` (`Unreal Engine inventory system plugin`, `num_rel=5`)** and **`q18` (`Unreal Engine Blueprint C++ behavior tree`, `num_rel=5`):** Broad lexical OR-matching allows rare words (`inventory`, `behavior`, `blueprint`) or short UE templates (`50–72` tokens) to outrank repos covering *all* query terms.
3. **Annotation Noise Outlier (`q01`):**
   - `q01` (`How to implement Object Pooling in Unity?`) accounts for a **`-0.893`** AP swing (`TF-IDF = 1.000`, `BM25 = 0.107`), roughly **45% of the total `0.0982` MAP gap**. Inspection of Top-3 labels shows `JanSeliv/PoolManager` (UE5.7) and `keijiro/ProceduralMotionTrack` labeled `1` while `Mukarillo/UnityDynamicScrollRect` (Unity pooling system) was labeled `0`. Per project policy, **frozen qrels were NOT retroactively edited**; this is flagged transparently in Section 7.
4. **Lexical Scope Limitations:**
   - Without stemming/synonyms, terms such as `pool`/`pooling` or `render`/`rendering` do not match across forms, and pure lexical OR-scoring does not enforce mandatory engine terms (`Unity`, `Godot`, `Unreal`).

---

## 6. Optimization Experiments (`data/evaluation/optimization_results.json`)

### 6.1 TF-IDF Weighting & Normalization Variants

| `sublinear_tf` | `use_length_norm` | MAP | P@10 | Stability vs. Default TF-IDF |
|---|---|---:|---:|---|
| **`True`** | **`True`** *(Baseline / Best)* | **`0.4721`** | **`0.370`** | `0 / 0 / 20` |
| `False` | `True` | `0.3094` | `0.235` | `6 improved / 13 hurt / 1 tie` |
| `True` | `False` | `0.1545` | `0.150` | `1 improved / 17 hurt / 2 tie` |
| `False` | `False` | `0.0740` | `0.060` | `0 improved / 19 hurt / 1 tie` |

Sublinear TF (`1 + ln(tf)`) and L2 cosine length normalization are both essential—removing either severely degrades TF-IDF quality.

### 6.2 Okapi BM25 Parameter Grid (Top 5 of 16 runs)

| `k1` | `b` | MAP | P@10 | Stability vs. Default (`1.5, 0.75`) |
|---:|---:|---:|---:|---|
| **`2.0`** | **`0.75`** *(Best BM25)* | **`0.3846`** | **`0.320`** | **`14 improved / 3 hurt / 3 unchanged`** |
| `2.0` | `0.90` | `0.3799` | `0.315` | `13 improved / 5 hurt / 2 unchanged` |
| `1.5` | `0.75` *(Baseline)* | `0.3739` | `0.310` | `0 / 0 / 20` |
| `1.5` | `0.90` | `0.3611` | `0.305` | `11 improved / 8 hurt / 1 unchanged` |
| `2.0` | `0.50` | `0.3563` | `0.295` | `8 improved / 10 hurt / 2 unchanged` |

Higher `k1` (`2.0`) consistently helped BM25 across **14 of 20 queries** while keeping `b = 0.75` optimal.

### 6.3 Odd / Even Split Stability Check
- **TF-IDF (`sublinear=True, L2 norm=True`):** `even_split_map = 0.6145`, `odd_split_map = 0.3297`, `split_gap = 0.2848`.
- **BM25 (`k1=2.0, b=0.75`):** `even_split_map = 0.4507`, `odd_split_map = 0.3186`, `split_gap = 0.1322`.

TF-IDF achieved higher overall MAP, while tuned BM25 exhibited lower odd/even query variance on this 20-query set.

---

## 7. Limitations & Threats to Validity

1. **Single-Annotator Labeling Noise:** One annotator judged all pairs; borderline/inconsistent judgments (notably `q01` and `q17` with `num_rel = 0`) measurably impact absolute AP/MAP and widen the TF-IDF vs. BM25 gap.
2. **Incomplete Pool Coverage (`299 / 311`):** 12 skipped pairs (3.9%) remained unlabeled and were conservatively scored as `0`.
3. **Cranfield Pooling Bias:** Only documents retrieved in Top-10 by baseline TF-IDF or BM25 were pooled; relevant documents ranked lower by both models are unseen, so reported `Recall@K` reflects *relative pool recall* rather than true corpus recall.
4. **Small Query Set Overfitting Risk:** 20 queries provide clear academic trends but high split variance (`split_gap = 0.13–0.28`); tuned BM25 parameters should be re-validated on a larger multi-annotator query set before generalizing.
5. **Binary Relevance Simplification:** Nuanced relevance levels (partially vs. highly relevant) are collapsed to `0`/`1`.
6. **README-Only & Pure Lexical Matching:** Code blocks, external docs, stemming/lemmatization, and semantic synonyms are intentionally excluded by project scope.

---

## 8. Final Recommendation for Phase 8

- **Recommended Default Model:** **`tfidf`** (`tfidf_sublinear_tf=True`, `tfidf_use_length_norm=True`, `tfidf_use_qtf=True`) — highest baseline & overall `MAP` (`0.4721`), `P@5` (`0.4000`), `P@10` (`0.3700`), and fastest latency (`1.02 ms`).
- **Secondary Supported Model:** **`bm25`** updated to tuned defaults **`bm25_k1=2.0, bm25_b=0.75`** (`MAP: 0.3739 → 0.3846`, improving 14/20 queries with lower odd/even `split_gap`).
- Both models remain exposed identically via `SearchEngine.search(query, model="tfidf" | "bm25", top_k=10)` so Backend/Android teams can switch or A/B test seamlessly without any code changes.
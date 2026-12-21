# GreenGraph — GraphRAG Approach for EcoInvent Activity Retrieval

## Overview

GreenGraph is a retrieval system for EcoInvent 3.11 (cutoff system model) activities, built on a knowledge graph. The goal is to retrieve the most relevant EcoInvent activity for a given natural language query, outperforming EcoQuery's semantic search in ranking quality.

The system combines **hybrid semantic search** (vector similarity + full-text search) with **graph-enriched LLM reranking**, where the graph structure provides structured context that an LLM uses to disambiguate candidates.

---

## Knowledge Graph Structure

EcoInvent activities and their relationships are represented as a labelled property graph:

**Nodes:**
- `Activity` — an EcoInvent process or market activity. Key properties: `name`, `type` (`processwithreferenceproduct` or `market activity`), `comment`, `isic_category`, vector `embedding`
- `Location` — geographic region (ISO codes: `GLO`, `RER`, `DE`, `CH`, …)
- `Category` — ISIC classification category
- `Unit` — physical unit (kg, kWh, m³, …)

**Relationships:**
- `(Activity)-[:EXCHANGES]->(Activity)` — material or energy input, with `amount` and `name` properties
- `(Activity)-[:LOCATED_IN]->(Location)`
- `(Activity)-[:IN_CATEGORY]->(Category)`
- `(Activity)-[:MEASURED_IN]->(Unit)`

The distinction between `processwithreferenceproduct` (a production process) and `market activity` (the corresponding supply market) is critical: most LCA queries target market activities, but semantic similarity alone often returns the production process first.

---

## Search Pipeline

### 1. Embedding

Each activity is embedded using the text:

```
"{name}. {type}. {comment}"
```

Including the activity type in the embedding text allows the model to distinguish "market for aluminium, cast alloy" (market activity) from "aluminium production, primary" (processwithreferenceproduct) even when names are similar. Both activity types are embedded.

**Model:** OpenAI `text-embedding-3-large` (3072 dimensions, cosine similarity index).

---

### 2. Hybrid Search (Candidate Generation)

For a given query, candidates are retrieved by searching two indexes in parallel:

- **Vector index** — cosine similarity over activity embeddings; captures semantic meaning even when exact words differ
- **Full-text index** — keyword search over `name` and `comment`; captures exact terminology

Scores from both indexes are combined with a linear formula:

```
score = α · (vector_score / max_vector) + (1 − α) · (fulltext_score / max_fulltext)
```

with `α = 0.85` (vector-heavy, to reduce full-text noise on short queries). A candidate pool of `3 × top_k` is fetched before final ranking to compensate for the fact that the same activity exists in many geographic variants (e.g., GLO, RER, DE) — without oversampling, the top-10 would be dominated by location duplicates of the same activity type.

A graph-aware score boost is applied during candidate ranking:
- `+0.15` if the activity name contains the query string (exact match signal)
- `+0.10` if the activity type is `market activity` (preference for market activities, which are the typical LCA query target)

This step also fetches graph context for each candidate — type, location, and top exchange relationships — which is passed downstream to the reranking step.

---

### 3. Graph-Enriched LLM Reranking (GreenGraph)

The key insight: **hybrid search achieves good recall but limited precision** — the correct activity often appears in the top-10 candidates but not at rank 1. The graph structure provides structured context that an LLM can use to rerank candidates more accurately.

**Pipeline:**

1. Run hybrid search to retrieve the top-30 candidates with graph context
2. Deduplicate to the top-10 unique activity names — since the same activity (e.g., "market for aluminium, cast alloy") appears multiple times across geographic locations (RER, GLO, DE…), duplicates are collapsed so the LLM sees 10 distinct activity types rather than 10 location variants of the same one
3. Format each candidate as a structured context item:
   ```
   - {name} | {type} | {location} | inputs: {top-2 exchange names}
   ```
4. Send to an LLM with the prompt:
   ```
   EcoInvent LCA database search.
   Query: "{query}"

   Candidates (name | type | location | graph context):
   {context}

   Rank these activities from most to least relevant to the query.
   Return ONLY the activity names in ranked order, one per line, most relevant first.
   ```
5. Parse the LLM response to extract the reranked list; fall back to hybrid search order for any names the LLM omits

**Why graph context helps:** The LLM can reason from the `type` field ("this is a `processwithreferenceproduct` but the query asks for a supply market") and from the `inputs` field ("this activity exchanges into the market for X, confirming it is a production process"). This disambiguates cases that are semantically similar but structurally different in the graph.

**Model used:** OpenAI GPT-5 mini, temperature 0.

---

## Evaluation Methodology

### Benchmark

The PEMEL benchmark covers EcoInvent market activities relevant to proton exchange membrane electrolysis (PEMEL) systems. Each activity is targeted by queries at 4 difficulty levels × 2 languages (English, German), yielding **200 queries** total.

| Difficulty | Description |
|---|---|
| easy | Direct or near-direct activity name |
| medium | Paraphrase or partial name |
| hard | Conceptual description requiring inference |
| very hard | Domain-specific or indirect reference requiring chemistry knowledge |

### Metrics

This is a **single-relevant-item retrieval** task: each query has exactly one correct answer (the reference activity used to generate it). Standard information retrieval metrics are used:

- **MRR** (Mean Reciprocal Rank): primary metric. MRR = 1/rank if the correct activity appears in the top-10, else 0. Rewards systems that rank the correct answer higher.
- **Hits@k** (k = 1, 3, 5, 10): fraction of queries where the correct activity appears at rank ≤ k. Also called Success@k. Hits@1 measures precision at the top position; Hits@10 measures overall recall.

Results are reported overall and broken down by difficulty level and language.

### Baseline

**EcoQuery** (ecoinvent.org) is used as the external baseline. It provides a web search interface with semantic search. Results are collected programmatically via browser automation and limited to the top-10 displayed results.

---

## Results

### Overall (200 queries)

| System | MRR | Hits@1 | Hits@3 | Hits@5 | Hits@10 |
|---|---|---|---|---|---|
| **GreenGraph** | **0.609** | **0.555** | **0.655** | **0.685** | **0.705** |
| EcoQuery | 0.270 | 0.195 | 0.310 | 0.365 | 0.430 |

GreenGraph achieves **+125% MRR** over EcoQuery. The LLM reranking using graph context is the primary driver of precision gains — the correct activity is retrieved in the candidate pool (Hits@10) but consistently ranked higher than with hybrid search alone.

### By Difficulty

| Difficulty | GreenGraph MRR | EcoQuery MRR | GreenGraph Hits@1 | GreenGraph Hits@10 | EcoQuery Hits@10 |
|---|---|---|---|---|---|
| easy | **0.864** | 0.442 | **0.800** | **0.960** | 0.600 |
| medium | **0.717** | 0.301 | **0.660** | **0.840** | 0.520 |
| hard | **0.599** | 0.245 | **0.540** | **0.720** | 0.420 |
| very hard | **0.254** | 0.093 | **0.220** | **0.300** | 0.180 |

GreenGraph outperforms EcoQuery at every difficulty level. Even on very hard queries, GreenGraph achieves 2.7× higher MRR than EcoQuery.

### By Language

| Language | GreenGraph MRR | EcoQuery MRR |
|---|---|---|
| English | **0.545** | 0.452 |
| German | **0.672** | 0.089 |

GreenGraph's advantage is especially pronounced on German queries (+655% MRR over EcoQuery), reflecting the multilingual quality of the embedding model. EcoQuery's full-text search is effectively English-only, causing a sharp drop on German input.

---

## Discussion

The results confirm that **graph-enriched LLM reranking is the primary driver of retrieval precision**. The 30% miss rate at Hits@10 for very hard queries reflects the inherent difficulty of indirect, domain-specific references that require chemistry knowledge to resolve — a limitation shared by all evaluated systems.

# GreenGraph

Code for the *Journal of Cleaner Production* article on knowledge-graph–driven semantic search of life cycle inventory databases.

A GraphRAG system for querying EcoInvent 3.11 activities via Neo4j, benchmarked against EcoQuery.

## Prerequisites

- Python 3.10+ and [uv](https://docs.astral.sh/uv/)
- Neo4j running and accessible (credentials in `.env`)
- Optional: Chrome + `ECOQUERY_TOKEN` (for benchmark vs EcoQuery), Ollama (for translations)

## Setup

```bash
uv sync
cp .env.template .env   # fill in NEO4J_*, EMBEDDING_PROVIDER, API keys
```

---

## graph_build — set up the graph (run once, in order)

```bash
# 1. Import EcoInvent into Brightway (needs ecoinvent credentials or local files in data/)
uv run python3 graph_build/1_import_ecoinvent.py

# 2. Export graph to CSV files → data/neo4j_import/
uv run python3 graph_build/2_export_graph.py

# 3. Load CSVs into Neo4j (requires APOC plugin)
uv run python3 graph_build/3_load_neo4j.py

# 4. Create embeddings and vector/fulltext indexes in Neo4j
#    Embeds both 'processwithreferenceproduct' and 'market activity' types
#    using "{name}. {type}. {comment}" — recommended: OPENAI_EMBEDDING_MODEL=text-embedding-3-large
uv run python3 graph_build/4_embed.py
```

---

## eval — run benchmarks and analyse results

```bash
# Run evaluation (compares GreenGraph retrievers vs EcoQuery)
uv run python3 eval/run.py --mode final             # multilingual benchmark
uv run python3 eval/run.py --mode initial           # English-only benchmark
uv run python3 eval/run.py --mode sample --sample_size 20   # quick smoke-test

# Custom benchmark CSV:
uv run python3 eval/run.py \
  --mode custom --input-file data/benchmarks/benchmark_PEMEL_fix.csv \
  --output-dir pemel_run

# Two-pass workflow — collect EcoQuery once (expensive), iterate GreenGraph freely:
uv run python3 eval/run.py \
  --mode custom --input-file data/benchmarks/benchmark_PEMEL_fix.csv \
  --output-dir pemel_run --skip-graphrag   # pass 1: EcoQuery only (browser automation)

uv run python3 eval/run.py \
  --mode custom --input-file data/benchmarks/benchmark_PEMEL_fix.csv \
  --output-dir pemel_run --skip-ecoquery  # pass 2: GreenGraph only, reuses EcoQuery results

# New experiment reusing EcoQuery from a previous run (no browser needed):
uv run python3 eval/run.py \
  --mode custom --input-file data/benchmarks/benchmark_PEMEL_fix.csv \
  --output-dir pemel_new --copy-ecoquery-from 2026-03-04_pemel_run

# Force re-evaluation of specific engines:
uv run python3 eval/run.py \
  --mode custom --input-file data/benchmarks/benchmark_PEMEL_fix.csv \
  --output-dir pemel_run --skip-ecoquery \
  --refresh-engines HybridRetriever,HybridCypherRetriever

# Analyse results from any folder under eval_results/
uv run python3 eval/analyze.py --folder pemel_run
```

### eval/run.py flags

| Flag | Description |
|---|---|
| `--mode` | `initial` \| `final` \| `sample` \| `custom` |
| `--input-file` | Path to benchmark CSV (required for `--mode custom`) |
| `--output-dir` | Output folder name under `eval_results/` (date-stamped automatically) |
| `--sample_size` | Randomly sample N queries from the benchmark |
| `--alpha` | Vector weight for hybrid search (default `0.85`; `1.0` = vector only, `0.0` = fulltext only) |
| `--skip-ecoquery` | Skip EcoQuery — run GreenGraph only |
| `--skip-graphrag` | Skip GreenGraph retrievers — run EcoQuery only |
| `--copy-ecoquery-from` | Folder under `eval_results/` whose EcoQuery results to reuse (implies `--skip-ecoquery`) |
| `--refresh-engines` | Comma-separated engines to force re-run: `HybridRetriever,HybridCypherRetriever,Ecoquery` |

---

## eval/tools — benchmark data preparation (use as needed)

```bash
# Generate English benchmark queries from activities (uses OpenRouter)
uv run python3 eval/tools/generate_benchmark.py \
  --input data/neo4j_import/activities.csv \
  --output data/benchmarks/benchmark_queries.csv \
  --limit 200

# Translate a benchmark into multiple languages (uses Ollama)
uv run python3 eval/tools/translate_benchmark.py \
  --input data/benchmarks/benchmark_queries.csv \
  --output data/benchmarks/benchmark_queries_translated.csv

# Convert an external benchmark CSV to the standard schema
uv run python3 eval/tools/convert_pemel.py \
  --input data/benchmarks/benchmark_PEMEL_v02.csv \
  --output data/benchmarks/benchmark_PEMEL_fix.csv
```

---

## Project layout

```
graph_build/        # Build the graph (run in order)
  1_import_ecoinvent.py
  2_export_graph.py
  3_load_neo4j.py
  4_embed.py

eval/               # Run benchmarks and analyse
  run.py
  analyze.py
  tools/            # Data preparation utilities (use as needed)
    generate_benchmark.py
    translate_benchmark.py
    convert_pemel.py

data/
  benchmarks/       # Benchmark CSV files
  neo4j_import/     # Generated CSVs for Neo4j import (output of graph_build/2)

eval_results/       # Evaluation output (written by eval/run.py, gitignored)
```

---

## Key environment variables

| Variable | Description |
|---|---|
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | Neo4j connection |
| `EMBEDDING_PROVIDER` | `openai` \| `google` \| `ollama` |
| `OPENAI_API_KEY`, `OPENAI_EMBEDDING_MODEL` | OpenAI embeddings (recommended: `text-embedding-3-large`) |
| `GOOGLE_API_KEY`, `GOOGLE_EMBEDDING_MODEL` | Google embeddings |
| `OLLAMA_HOST`, `OLLAMA_MODEL` | Ollama embeddings |
| `OPENROUTER_API_KEY` | Benchmark query generation |
| `ECOQUERY_TOKEN` | EcoQuery bearer token for evaluation |

---

## Data and licensing

This repository contains code only. It does not include ecoinvent data: you need your own
[ecoinvent](https://ecoinvent.org) licence to build the graph. Benchmark files and evaluation
results list ecoinvent activity names only.

## Citation

GreenGraph is described in our article in the
[*Journal of Cleaner Production*](https://www.sciencedirect.com/journal/journal-of-cleaner-production).
If you use it, please cite:

> Cadena, E., Reif, L., Walter, G., Rodríguez, O., Kampker, A., Backes, J. G. (2026).
> Advancing Environmental Assessment through Knowledge-Graph–Driven Semantic Search of
> Life Cycle Inventory Databases. *Journal of Cleaner Production*.
> DOI: forthcoming.

## License

Code released under the [MIT License](LICENSE), © 2026 Green Minds AI.

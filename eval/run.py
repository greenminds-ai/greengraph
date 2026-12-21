import argparse
import logging
import os
import re
import json
from datetime import datetime
import pandas as pd
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j_graphrag.embeddings import OllamaEmbeddings, VertexAIEmbeddings, OpenAIEmbeddings
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.retrievers import HybridCypherRetriever, HybridRetriever
from neo4j_graphrag.types import HybridSearchRanker
from selenium import webdriver
from selenium.webdriver.chrome.service import Service as ChromeService
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
from urllib.parse import quote_plus
from pathlib import Path


# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Cypher query for the HybridCypherRetriever
ACTIVITY_SEARCH_RETRIEVAL_QUERY = """
// Assumes `node` and `score` are provided by the retriever's hybrid stage
WITH node, score

// Aggregate categories per node immediately to prevent row multiplication
OPTIONAL MATCH (node)-[:LOCATED_IN]->(location:Location)
OPTIONAL MATCH (node)-[:IN_CATEGORY]->(category:Category)
WITH node, score, location, collect(DISTINCT category.name) AS categories

// Score boosts: name exact match + "market for" activity type preference
WITH node, location, categories, score,
     CASE WHEN toLower(node.name) CONTAINS toLower($query_text) THEN 0.15 ELSE 0 END AS name_boost,
     CASE WHEN node.type = 'market activity' THEN 0.10 ELSE 0 END AS market_boost

// Downstream exchanges only (reduce noise) and collect a small, ordered sample
OPTIONAL MATCH (node)-[exchange:EXCHANGES]->(related:Activity)
WITH node, location, categories, score, name_boost, market_boost, exchange, related
ORDER BY exchange.amount DESC
WITH node, location, categories, (score + name_boost + market_boost) AS base_score,
     collect(
         DISTINCT {
             activity: related.name,
             product: exchange.name,
             amount: exchange.amount
         }
     )[0..5] AS related_activities

RETURN
    node.name AS activity_name,
    node.type AS activity_type,
    coalesce(location.name, "") AS location_name,
    coalesce(categories[0], "") AS category_name,
    related_activities,
    base_score AS score
ORDER BY score DESC
"""



def get_graphrag_retrievers(driver):
    """Initializes and returns a dictionary of GraphRAG retrievers."""

    EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "ollama").lower()

    if EMBEDDING_PROVIDER == "google":
        model_name = (
            os.getenv("GOOGLE_EMBEDDING_MODEL", "text-multilingual-embedding-002")
            .replace("-", "_")
            .replace(":", "_")
        )
        embedding_property = f"embedding_{EMBEDDING_PROVIDER}_{model_name}"
        embedder = VertexAIEmbeddings(
            model=os.getenv("GOOGLE_EMBEDDING_MODEL", "text-multilingual-embedding-002"),
        )
    elif EMBEDDING_PROVIDER == "openai":
        model_name = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").replace("-", "_").replace(":", "_")
        embedding_property = f"embedding_{EMBEDDING_PROVIDER}_{model_name}"
        embedder = OpenAIEmbeddings(
            model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            api_key=os.getenv("OPENAI_API_KEY"),
        )
    elif EMBEDDING_PROVIDER == "ollama":
        model_name = os.getenv("OLLAMA_MODEL", "nomic-embed-text").replace("-", "_").replace(":", "_")
        embedding_property = f"embedding_{EMBEDDING_PROVIDER}_{model_name}"
        embedder = OllamaEmbeddings(
            model=os.getenv("OLLAMA_MODEL", "nomic-embed-text"),
        )
    else:
        raise ValueError(f"Unsupported embedding provider: {EMBEDDING_PROVIDER}")

    vector_index_name = f"activity_{embedding_property}"

    logger.info(
        f"Using embedding provider: {EMBEDDING_PROVIDER} with model {embedder.model}"
    )
    logger.info(f"Using vector index: {vector_index_name}")

    hybrid_retriever = HybridRetriever(
        driver,
        vector_index_name=vector_index_name,
        fulltext_index_name="activity_keyword",
        embedder=embedder,
    )

    hybrid_cypher_retriever = HybridCypherRetriever(
        driver=driver,
        vector_index_name=vector_index_name,
        fulltext_index_name="activity_keyword",
        retrieval_query=ACTIVITY_SEARCH_RETRIEVAL_QUERY,
        embedder=embedder,
    )

    retrievers = {
        "HybridRetriever": hybrid_retriever,
        "HybridCypherRetriever": hybrid_cypher_retriever,
    }

    # GraphRAGRetriever: HybridCypherRetriever + LLM reranking using graph context.
    # The LLM sees each candidate's type, location and exchange relationships and
    # re-ranks them — allowing it to distinguish production vs market activities.
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    if openrouter_key or openai_key:
        if openrouter_key:
            graphrag_model = os.getenv("OPENROUTER_GRAPHRAG_MODEL", "openai/gpt-5-mini")
            llm = OpenAILLM(
                model_name=graphrag_model,
                model_params={"temperature": 0},
                base_url="https://openrouter.ai/api/v1",
                api_key=openrouter_key,
            )
        else:
            graphrag_model = os.getenv("OPENAI_MODEL", "gpt-5-mini")
            llm = OpenAILLM(model_name=graphrag_model, model_params={}, api_key=openai_key)
        logger.info(f"GraphRAGRetriever using LLM: {graphrag_model}")
        retrievers["GraphRAGRetriever"] = {"retriever": hybrid_cypher_retriever, "llm": llm}
    else:
        logger.info("GraphRAGRetriever skipped: no OPENROUTER_API_KEY or OPENAI_API_KEY found.")

    return retrievers


def _sanitize_for_fulltext(query: str) -> str:
    """Escape Lucene special characters that break the fulltext index parser.

    The `/` character triggers Lucene regex mode; parentheses, colons, etc. are
    query operators. We replace them with spaces so the words are still searchable.
    """
    return re.sub(r'[/+\-!(){}[\]^"~*?:\\|]', ' ', query).strip()


def search_graphrag(retriever, retriever_type, query, top_k=10, alpha=0.7):
    """Performs a search using the GraphRAG retriever and returns a list of activity names."""
    try:
        # GraphRAGRetriever: HybridCypherRetriever + LLM reranks using graph context
        if retriever_type == "GraphRAGRetriever":
            actual_retriever = retriever["retriever"]
            llm = retriever["llm"]
            fetch_k = top_k * 3
            sanitized_query = _sanitize_for_fulltext(query)
            results = actual_retriever.get_search_results(
                query_text=sanitized_query,
                top_k=fetch_k,
                ranker=HybridSearchRanker.LINEAR,
                alpha=alpha,
                effective_search_ratio=3,
            )

            # Build deduplicated candidate list with graph context for the LLM
            seen = set()
            ordered_names = []
            context_lines = []
            for record in results.records:
                name = record.get("activity_name", "")
                if not name or name in seen:
                    continue
                seen.add(name)
                ordered_names.append(name)
                act_type = record.get("activity_type", "")
                location = record.get("location_name", "")
                exchanges = record.get("related_activities") or []
                exc_str = ", ".join(
                    e["activity"] for e in exchanges[:2] if e.get("activity")
                )
                line = f"- {name} | {act_type} | {location}"
                if exc_str:
                    line += f" | inputs: {exc_str}"
                context_lines.append(line)
                if len(ordered_names) >= top_k:
                    break

            if not context_lines:
                return []

            prompt = (
                f'EcoInvent LCA database search.\n'
                f'Query: "{query}"\n\n'
                f'Candidates (name | type | location | graph context):\n'
                + "\n".join(context_lines)
                + "\n\nRank these activities from most to least relevant to the query. "
                "Return ONLY the activity names in ranked order, one per line, most relevant first. "
                "Use the exact names from the list above."
            )
            logger.info(f"[GraphRAGRetriever] Sending query: '{query}' with {len(context_lines)} candidates")
            response = llm.invoke(prompt)
            answer = response.content if hasattr(response, "content") else str(response)

            # Parse: strip list numbering, keep only known names in order
            ranked = []
            seen_ranked = set()
            for line in answer.strip().split("\n"):
                name = line.strip().lstrip("0123456789.-) ")
                if name in seen and name not in seen_ranked:
                    ranked.append(name)
                    seen_ranked.add(name)

            # Append any names the LLM dropped (preserve retriever order as fallback)
            for name in ordered_names:
                if name not in seen_ranked:
                    ranked.append(name)

            return ranked[:top_k]

        # Fetch 3x candidates to compensate for location-variant deduplication:
        # EcoInvent has the same activity name across many locations (DE, GLO, RER...),
        # so raw results collapse to far fewer unique activity types than top_k.
        fetch_k = top_k * 3
        sanitized_query = _sanitize_for_fulltext(query)
        if sanitized_query != query:
            logger.info(f"[{retriever_type}] Query sanitized for fulltext: '{query}' → '{sanitized_query}'")
        logger.info(f"[{retriever_type}] Sending query: '{sanitized_query}' (fetch_k={fetch_k}, alpha={alpha})")
        results = retriever.get_search_results(
            query_text=sanitized_query,
            top_k=fetch_k,
            ranker=HybridSearchRanker.LINEAR,
            alpha=alpha,
            effective_search_ratio=3,
        )
        logger.debug(f"GraphRAG search results for query '{query}': {results.records}")

        def dedup_keep_order(names):
            seen = set()
            out = []
            for n in names:
                if n and n not in seen:
                    seen.add(n)
                    out.append(n)
            return out[:top_k]

        if retriever_type == "HybridCypherRetriever":
            names = [
                record.get("activity_name", "")
                for record in results.records
                if record.get("activity_name")
            ]
            return dedup_keep_order(names)
        else:  # HybridRetriever
            names = [
                record.get("node", {}).get("name", "") for record in results.records
            ]
            return dedup_keep_order(names)
    except Exception as e:
        logger.error(f"GraphRAG search failed for query '{query}': {e}")
        return []


def search_ecoquery(query, top_k=10, version="3.10", system_model="cutoff"):
    """Performs a search using the ecoquery web search by controlling a browser and parsing the rendered HTML."""
    driver = None
    try:
        encoded_query = quote_plus(query)
        url = f"https://ecoquery.ecoinvent.org/{version}/{system_model}/search?query={encoded_query}&searchBy=activity"
        logger.info(f"[Ecoquery] Sending query: '{query}'")

        options = webdriver.ChromeOptions()
        options.add_argument("--headless")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument(
            (
                "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/91.0.4472.124 Safari/537.36"
            )
        )

        driver = webdriver.Chrome(
            service=ChromeService(ChromeDriverManager().install()), options=options
        )
        driver.execute_cdp_cmd("Network.enable", {})
        bearer_token = os.getenv("ECOQUERY_TOKEN", "")
        if bearer_token:
            driver.execute_cdp_cmd("Network.enable", {})
            driver.execute_cdp_cmd(
                "Network.setExtraHTTPHeaders",
                {"headers": {"Authorization": f"Bearer {bearer_token}"}}
            )
        driver.get(url)

        # Wait for the results to be loaded. We'll wait for the h2 elements with the specific class to be present.
        # This is the key part to handle dynamically loaded content.
        wait = WebDriverWait(driver, 20)  # Wait for up to 20 seconds
        wait.until(
            EC.presence_of_all_elements_located((By.CSS_SELECTOR, "h2.css-18j379d"))
        )

        soup = BeautifulSoup(driver.page_source, "lxml")
        results_h2 = soup.find_all("h2", class_="css-18j379d")
        activity_names = [h2.get_text() for h2 in results_h2]

        # If the only result is "No matches...", treat it as an empty list
        if activity_names and "no matches for" in activity_names[0].lower():
            return []

        return activity_names[:top_k]
    except Exception as e:
        logger.error(
            f"An unexpected error occurred during ecoquery (Selenium) search for query '{query}': {e}"
        )
        return []
    finally:
        if driver:
            driver.quit()


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def calculate_metrics(results, ground_truth):
    """Calculates MRR, Hits@k, and nDCG@10 for a set of search results."""
    gt = _normalize(ground_truth)
    top = results[:10]
    matched_positions = [i for i, res in enumerate(top) if _normalize(res) == gt]

    if matched_positions:
        rank = matched_positions[0] + 1
        mrr = 1.0 / rank
        hits_at_1 = int(rank == 1)
        hits_at_3 = int(rank <= 3)
        hits_at_5 = int(rank <= 5)
        hits_at_10 = int(rank <= 10)
    else:
        mrr = hits_at_1 = hits_at_3 = hits_at_5 = hits_at_10 = 0

    return {
        "MRR": mrr,
        "Hits@1": hits_at_1,
        "Hits@3": hits_at_3,
        "Hits@5": hits_at_5,
        "Hits@10": hits_at_10,
    }


def load_from_csv(csv_path):
    """Reconstruct the list-of-dicts results format from a flattened detailed CSV.

    Handles the fact that pd.json_normalize flattens nested dicts (e.g.
    HybridRetriever_metrics -> HybridRetriever_metrics_MRR, ...) and serialises
    result lists as strings.
    """
    import ast

    df = pd.read_csv(csv_path)
    retrievers = ["HybridRetriever", "HybridCypherRetriever", "GraphRAGRetriever", "Ecoquery"]
    results = []

    for _, row in df.iterrows():
        entry = {
            "id": row.get("id"),
            "language": row.get("language"),
            "difficulty": row.get("difficulty"),
            "query": row.get("query"),
            "reference_activity": row.get("reference_activity"),
            "isic_category": row.get("isic_category"),
        }
        for retriever in retrievers:
            # Reconstruct metrics dict from flattened columns
            metrics = {}
            for col in df.columns:
                if col.startswith(f"{retriever}_metrics_"):
                    metric_name = col[len(f"{retriever}_metrics_"):]
                    val = row.get(col)
                    if pd.notna(val):
                        metrics[metric_name] = val
            entry[f"{retriever}_metrics"] = metrics or None

            # Restore results list from string representation
            val = row.get(f"{retriever}_results")
            if pd.isna(val) if not isinstance(val, list) else False:
                entry[f"{retriever}_results"] = None
            elif isinstance(val, str):
                try:
                    entry[f"{retriever}_results"] = ast.literal_eval(val)
                except Exception:
                    entry[f"{retriever}_results"] = []
            else:
                entry[f"{retriever}_results"] = val

        results.append(entry)

    logger.info(f"Loaded {len(results)} existing results from {csv_path}")
    return results


def load_or_init_json(json_path, benchmark_df):
    """Load results from JSON, fall back to CSV, or initialise fresh."""
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # Fall back to CSV when JSON is absent (e.g. copied from a previous run)
    csv_path = os.path.join(os.path.dirname(json_path), "evaluation_detailed_results.csv")
    if os.path.exists(csv_path):
        return load_from_csv(csv_path)

    # Initialise fresh entries for each query
    results = []
    for _, row in benchmark_df.iterrows():
        entry = {
            "id": row.get("id"),
            "language": row.get("language"),
            "difficulty": row.get("difficulty"),
            "query": row.get("query"),
            "reference_activity": row.get("reference_activity"),
            "isic_category": row.get("isic_category"),
            "HybridRetriever_results": None,
            "HybridRetriever_metrics": None,
            "HybridCypherRetriever_results": None,
            "HybridCypherRetriever_metrics": None,
            "GraphRAGRetriever_results": None,
            "GraphRAGRetriever_metrics": None,
            "Ecoquery_results": None,
            "Ecoquery_metrics": None,
        }
        results.append(entry)
    return results


def save_json(json_path, results):
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def main():
    """Main function to run the search evaluation."""
    parser = argparse.ArgumentParser(
        description="Run search evaluation against different benchmarks."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="initial",
        choices=["sample", "initial", "final", "custom"],
        help=(
            "Evaluation mode: 'sample' for a small test, 'initial' for the base benchmark, "
            "'final' for the translated benchmark, or 'custom' to provide a custom CSV via --input-file."
        ),
    )

    parser.add_argument(
        "--input-file",
        type=str,
        default="",
        help=("Path to a custom benchmark CSV to use when --mode custom."
              " If empty when mode=custom, the script will exit with an error."),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help=(
            "Optional name for the output folder under `eval_results/` when using --mode custom."
            " If omitted, the folder will be `evaluations/custom_<input-stem>`.")
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=0,
        help="If > 0, randomly sample this many queries (works with any mode).",
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.85,
        help="Vector weight for hybrid search (0=fulltext only, 1=vector only). Default 0.85.",
    )
    parser.add_argument(
        "--refresh-engines",
        type=str,
        default="",
        help=(
            "Comma-separated list to refresh: HybridRetriever,HybridCypherRetriever,Ecoquery "
            "(leave empty to refresh only missing)."
        ),
    )
    parser.add_argument(
        "--skip-ecoquery",
        action="store_true",
        help="Skip EcoQuery evaluation (run GreenGraph retrievers only).",
    )
    parser.add_argument(
        "--skip-graphrag",
        action="store_true",
        help="Skip GreenGraph retrievers (run EcoQuery only).",
    )
    parser.add_argument(
        "--copy-ecoquery-from",
        type=str,
        default="",
        metavar="FOLDER",
        help=(
            "Folder name under eval_results/ (e.g. '2026-03-04_pemel_run') whose EcoQuery "
            "results should be copied into the new run. Matched by query text. "
            "Automatically implies --skip-ecoquery."
        ),
    )
    args = parser.parse_args()

    load_dotenv()

    # Neo4j connection
    NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "greenminds")

    try:
        driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USER, NEO4J_PASSWORD),
            connection_timeout=5,
            max_transaction_retry_time=0,
        )
        driver.verify_connectivity()
        graphrag_retrievers = get_graphrag_retrievers(driver)
    except Exception as e:
        logger.error(f"Neo4j is not reachable at {NEO4J_URI} — is it running? ({e})")
        return

    if args.mode == "custom":
        if not args.input_file:
            logger.error("Mode 'custom' requires --input-file to be set")
            return
        filename = args.input_file
    elif args.mode in ("initial", "sample"):
        filename = "data/benchmarks/benchmark_queries.csv"
    else:  # final
        filename = "data/benchmarks/benchmark_queries_translated.csv"

    logger.info(f"Running evaluation in '{args.mode}' mode using '{filename}'.")

    try:
        benchmark_df = pd.read_csv(filename)
        if args.sample_size and args.sample_size > 0 and args.sample_size < len(benchmark_df):
            logger.info(f"Sampling {args.sample_size} queries.")
            benchmark_df = benchmark_df.sample(n=args.sample_size, random_state=42)
        elif args.sample_size and args.sample_size >= len(benchmark_df):
            logger.info("Sample size >= dataset size; using full dataset.")
    except FileNotFoundError:
        logger.error(
            f"{filename} not found. Please run the script from the project root."
        )
        return

    # Create output directory; always suffix with date for experiment tracking
    datestamp = datetime.now().strftime("%Y-%m-%d")
    if args.mode == "custom":
        if args.output_dir:
            base = args.output_dir
        else:
            stem = Path(filename).stem
            base = f"custom_{stem}_sample{args.sample_size}" if args.sample_size and args.sample_size > 0 else f"custom_{stem}"
    else:
        base = f"{args.mode}_sample{args.sample_size}" if args.sample_size and args.sample_size > 0 else args.mode
    output_dir = os.path.join("eval_results", f"{datestamp}_{base}")

    os.makedirs(output_dir, exist_ok=True)

    persist = True
    json_path = os.path.join(output_dir, "evaluation_results.json")

    if persist:
        detailed_results = load_or_init_json(json_path, benchmark_df)
    else:
        detailed_results = []

    # Copy EcoQuery results from a previous run (matched by query text).
    # This lets you reuse expensive EcoQuery results across experiments.
    if args.copy_ecoquery_from:
        src_json = os.path.join("eval_results", args.copy_ecoquery_from, "evaluation_results.json")
        src_csv  = os.path.join("eval_results", args.copy_ecoquery_from, "evaluation_detailed_results.csv")
        if os.path.exists(src_json):
            with open(src_json, encoding="utf-8") as f:
                src_data = json.load(f)
        elif os.path.exists(src_csv):
            src_data = load_from_csv(src_csv)
        else:
            logger.error(f"--copy-ecoquery-from: no JSON or CSV found in eval_results/{args.copy_ecoquery_from}")
            src_data = []
        if src_data:
            src_by_query = {r["query"]: r for r in src_data}
            copied = sum(
                1 for entry in detailed_results
                if src_by_query.get(entry["query"], {}).get("Ecoquery_metrics")
                and (
                    entry.update({
                        "Ecoquery_results": src_by_query[entry["query"]]["Ecoquery_results"],
                        "Ecoquery_metrics": src_by_query[entry["query"]]["Ecoquery_metrics"],
                    }) or True
                )
            )
            logger.info(f"Copied EcoQuery results for {copied}/{len(detailed_results)} queries from '{args.copy_ecoquery_from}'.")
            save_json(json_path, detailed_results)
            args.skip_ecoquery = True

    all_metrics = {name: [] for name in graphrag_retrievers}
    all_metrics["Ecoquery"] = []

    refresh = set([s.strip() for s in args.refresh_engines.split(",") if s.strip()])
    if "all" in {s.lower() for s in refresh}:
        refresh = {"HybridRetriever", "HybridCypherRetriever", "Ecoquery"}

    for idx, row in enumerate(benchmark_df.iterrows()):
        # Get or create log entry
        if persist:
            log_entry = detailed_results[idx]
        else:
            log_entry = {
                "id": row[1].get("id"),
                "language": row[1].get("language"),
                "difficulty": row[1].get("difficulty"),
                "query": row[1].get("query"),
                "reference_activity": row[1].get("reference_activity"),
                "isic_category": row[1].get("isic_category"),
            }

        query = log_entry["query"]
        reference_activity = log_entry["reference_activity"]

        # Evaluate GraphRAG Retrievers if missing (and not skipped)
        for retriever_name, retriever in graphrag_retrievers.items():
            if args.skip_graphrag:
                metrics = log_entry.get(f"{retriever_name}_metrics", {})
            else:
                retriever_results = log_entry.get(f"{retriever_name}_results")
                needs_rerun = (retriever_results in (None, [])) or (retriever_name in refresh)
                if needs_rerun:
                    logger.info(f"[{retriever_name}] Query {idx}: refreshing results.")
                    results = search_graphrag(retriever, retriever_name, query, alpha=args.alpha)
                    metrics = calculate_metrics(results, reference_activity)
                    log_entry[f"{retriever_name}_results"] = results
                    log_entry[f"{retriever_name}_metrics"] = metrics
                    if persist:
                        save_json(json_path, detailed_results)
                else:
                    metrics = log_entry.get(f"{retriever_name}_metrics", {})
            all_metrics[retriever_name].append(metrics)

        # Evaluate Ecoquery if missing (and not skipped)
        eco_needs_rerun = (log_entry.get("Ecoquery_results") in (None, [])) or ("Ecoquery" in refresh)
        if args.skip_ecoquery:
            ecoquery_metrics = log_entry.get("Ecoquery_metrics", {})
        elif eco_needs_rerun:
            logger.info(f"[Ecoquery] Query {idx}: refreshing results.")
            ecoquery_results = search_ecoquery(query)
            logger.info(f"[Ecoquery] Query {idx}: Retrieved {len(ecoquery_results)} results.")
            ecoquery_metrics = calculate_metrics(ecoquery_results, reference_activity)
            log_entry["Ecoquery_results"] = ecoquery_results
            log_entry["Ecoquery_metrics"] = ecoquery_metrics
            if persist:
                save_json(json_path, detailed_results)
        else:
            ecoquery_metrics = log_entry.get("Ecoquery_metrics", {})
        all_metrics["Ecoquery"].append(ecoquery_metrics)

        if not persist:
            detailed_results.append(log_entry)

    # Create and save detailed results dataframe
    detailed_df = pd.json_normalize(detailed_results, sep="_")
    detailed_results_filename = os.path.join(
        output_dir, "evaluation_detailed_results.csv"
    )
    detailed_df.to_csv(detailed_results_filename, index=False)
    logger.info(f"Detailed results saved to '{detailed_results_filename}'")

    # Aggregate and display results
    summaries = {}
    for retriever_name, metrics_list in all_metrics.items():
        if metrics_list:
            summaries[retriever_name] = pd.DataFrame(metrics_list).mean().to_dict()

    results_df = pd.DataFrame(summaries).T
    print("\nSearch Engine Evaluation Results:")
    print(results_df)

    # Save summary results to CSV
    summary_filename = os.path.join(output_dir, "evaluation_summary.csv")
    results_df.to_csv(summary_filename)
    logger.info(f"Summary results saved to '{summary_filename}'")

    driver.close()


if __name__ == "__main__":
    main()

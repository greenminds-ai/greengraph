import pandas as pd
import json
import os


def load_evaluation_data(evaluation_folder):
    """Load the evaluation files from the specified folder.

    This function is tolerant: it will return None for the JSON blob if
    `evaluation_results.json` is not present (common for custom runs).
    """
    base_path = os.path.join("eval_results", evaluation_folder)

    # Load CSV files
    detailed_path = os.path.join(base_path, "evaluation_detailed_results.csv")
    summary_path = os.path.join(base_path, "evaluation_summary.csv")
    json_path = os.path.join(base_path, "evaluation_results.json")

    if not os.path.exists(detailed_path):
        raise FileNotFoundError(f"Missing detailed results CSV: {detailed_path}")
    if not os.path.exists(summary_path):
        raise FileNotFoundError(f"Missing summary CSV: {summary_path}")

    detailed_results = pd.read_csv(detailed_path)
    summary_results = pd.read_csv(summary_path)

    results_json = None
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            results_json = json.load(f)

    return detailed_results, summary_results, results_json


def compute_overall_performance(detailed_results):
    """Compute overall retrieval performance per retriever."""
    retriever_metrics = {
        "HybridRetriever": [
            "HybridRetriever_metrics_MRR",
            "HybridRetriever_metrics_Hits@1",
            "HybridRetriever_metrics_Hits@3",
            "HybridRetriever_metrics_Hits@5",
            "HybridRetriever_metrics_Hits@10",
            "HybridRetriever_metrics_nDCG@10",
        ],
        "HybridCypherRetriever": [
            "HybridCypherRetriever_metrics_MRR",
            "HybridCypherRetriever_metrics_Hits@1",
            "HybridCypherRetriever_metrics_Hits@3",
            "HybridCypherRetriever_metrics_Hits@5",
            "HybridCypherRetriever_metrics_Hits@10",
            "HybridCypherRetriever_metrics_nDCG@10",
        ],
        "Ecoquery": [
            "Ecoquery_metrics_MRR",
            "Ecoquery_metrics_Hits@1",
            "Ecoquery_metrics_Hits@3",
            "Ecoquery_metrics_Hits@5",
            "Ecoquery_metrics_Hits@10",
            "Ecoquery_metrics_nDCG@10",
        ],
    }
    metrics = {}
    for retriever, cols in retriever_metrics.items():
        subset = detailed_results[cols]
        metrics[retriever] = {
            "MRR": subset[cols[0]].mean(),
            "Hits@1": subset[cols[1]].mean(),
            "Hits@3": subset[cols[2]].mean(),
            "Hits@5": subset[cols[3]].mean(),
            "Hits@10": subset[cols[4]].mean(),
            "nDCG@10": subset[cols[5]].mean(),
        }
    return metrics


def compute_mrr_by_difficulty(detailed_results):
    """Compute MRR by query difficulty level for each retriever."""
    difficulties = detailed_results["difficulty"].unique()
    retrievers = ["HybridRetriever", "HybridCypherRetriever", "Ecoquery"]
    mrr_by_difficulty = {retriever: {} for retriever in retrievers}

    for retriever in retrievers:
        mrr_col = f"{retriever}_metrics_MRR"
        for difficulty in difficulties:
            subset = detailed_results[detailed_results["difficulty"] == difficulty]
            mrr = subset[mrr_col].mean()
            mrr_by_difficulty[retriever][difficulty] = mrr

    return mrr_by_difficulty


def compute_mrr_by_language(detailed_results):
    """Compute MRR by query language for each retriever."""
    languages = detailed_results["language"].unique()
    retrievers = ["HybridRetriever", "HybridCypherRetriever", "Ecoquery"]
    mrr_by_language = {retriever: {} for retriever in retrievers}

    for retriever in retrievers:
        mrr_col = f"{retriever}_metrics_MRR"
        for language in languages:
            subset = detailed_results[detailed_results["language"] == language]
            mrr = subset[mrr_col].mean()
            mrr_by_language[retriever][language] = mrr

    return mrr_by_language


def additional_insights(detailed_results, summary_results, results_json):
    """Compute additional interesting insights."""
    insights = {}

    # Only add rank distribution if 'rank' column exists
    if "rank" in detailed_results.columns:
        insights["rank_distribution"] = (
            detailed_results["rank"].value_counts().sort_index()
        )
        # Correlation between difficulty and rank
        if "difficulty" in detailed_results.columns:
            difficulty_map = {
                "easy": 1,
                "medium": 2,
                "hard": 3,
                "very hard": 4,
            }
            detailed_results["difficulty_numeric"] = detailed_results["difficulty"].map(
                difficulty_map
            )
            insights["difficulty_rank_correlation"] = (
                detailed_results[["difficulty_numeric", "rank"]].corr().iloc[0, 1]
            )
    else:
        insights["rank_distribution"] = "N/A (no 'rank' column in detailed_results)"

    # Average performance by retriever and language (using MRR columns)
    retrievers = ["HybridRetriever", "HybridCypherRetriever", "Ecoquery"]
    avg_perf = {}
    for retriever in retrievers:
        mrr_col = f"{retriever}_metrics_MRR"
        if (
            mrr_col in detailed_results.columns
            and "language" in detailed_results.columns
        ):
            avg_perf[retriever] = detailed_results.groupby("language")[mrr_col].mean()
    insights["avg_performance_by_retriever_language"] = avg_perf

    return insights


def main(evaluation_folder="final_sample1000"):
    """Main function to run the analysis."""
    print(f"Analyzing results from {evaluation_folder}...")

    # Load data
    detailed_results, summary_results, results_json = load_evaluation_data(
        evaluation_folder
    )

    # Compute metrics
    overall_performance = compute_overall_performance(detailed_results)
    mrr_by_difficulty = compute_mrr_by_difficulty(detailed_results)
    mrr_by_language = compute_mrr_by_language(detailed_results)
    insights = additional_insights(detailed_results, summary_results, results_json)

    # Print results
    print("\n=== Overall Retrieval Performance per Retriever ===")
    for retriever, metrics in overall_performance.items():
        print(f"\nRetriever: {retriever}")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")

    print("\n=== MRR by Query Difficulty Level ===")
    for retriever, diff_dict in mrr_by_difficulty.items():
        print(f"\nRetriever: {retriever}")
        for difficulty, mrr in diff_dict.items():
            print(f"  {difficulty}: {mrr:.4f}")

    print("\n=== MRR by Query Language ===")
    for retriever, lang_dict in mrr_by_language.items():
        print(f"\nRetriever: {retriever}")
        for language, mrr in lang_dict.items():
            print(f"  {language}: {mrr:.4f}")

    print("\n=== Additional Insights ===")
    print("Rank Distribution:")
    print(insights["rank_distribution"])

    if "difficulty_rank_correlation" in insights:
        print(
            f"\nCorrelation between difficulty and rank: {insights['difficulty_rank_correlation']:.4f}"
        )

    print("\nAverage MRR by Retriever and Language:")
    print(insights["avg_performance_by_retriever_language"])

    print("\nTop Retriever by MRR:")
    top_retriever = max(overall_performance.items(), key=lambda x: x[1]["MRR"])
    print(f"{top_retriever[0]}: {top_retriever[1]['MRR']:.4f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Analyze evaluation results from a folder under eval_results/"
    )
    parser.add_argument(
        "--folder",
        type=str,
        default="final_sample1000",
        help=(
            "Evaluation folder name under eval_results (default: final_sample1000)."
        ),
    )

    args = parser.parse_args()
    try:
        main(args.folder)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        raise

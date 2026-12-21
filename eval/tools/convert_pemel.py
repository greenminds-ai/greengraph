"""Convert PEMEL benchmark CSV to the project's expected benchmark schema.

This script maps the `inventory_item` column to `isic_category` and writes
the resulting CSV as `benchmark_queries.csv` (or another path you provide).
"""
import argparse
import logging
from pathlib import Path
import pandas as pd


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def convert(input_path: Path, output_path: Path):
    df = pd.read_csv(input_path)
    logger.info(f"Loaded {len(df)} rows from {input_path}")

    # If 'isic_category' missing but 'inventory_item' present, rename it
    if "isic_category" not in df.columns and "inventory_item" in df.columns:
        df = df.rename(columns={"inventory_item": "isic_category"})
        logger.info("Renamed column 'inventory_item' -> 'isic_category'")

    # Ensure required columns exist
    required = ["id", "language", "difficulty", "query", "reference_activity", "isic_category"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns after conversion: {missing}")

    # Save to output
    df.to_csv(output_path, index=False, encoding="utf-8")
    logger.info(f"Saved converted benchmark to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert PEMEL benchmark CSV to expected schema")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/benchmarks/benchmark_PEMEL_v02.csv"),
        help="Path to PEMEL CSV",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/benchmarks/benchmark_PEMEL_fix.csv"),
        help="Output CSV path (default: data/benchmarks/benchmark_PEMEL_fix.csv)",
    )

    args = parser.parse_args()

    if not args.input.exists():
        logger.error(f"Input file not found: {args.input}")
        return

    try:
        convert(args.input, args.output)
    except Exception as e:
        logger.error(f"Conversion failed: {e}")


if __name__ == "__main__":
    main()

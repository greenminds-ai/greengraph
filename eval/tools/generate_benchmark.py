import os
import sys
import time
import argparse
import logging
import pandas as pd
from typing import List, Optional
from pathlib import Path
from dotenv import load_dotenv


# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class OpenRouterClient:
    """Client for interacting with OpenRouter API"""

    def __init__(self, model: str = "google/gemini-2.0-flash-exp:free"):
        self.model = model
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable is required")

        # Import OpenAI client for OpenRouter
        try:
            from openai import OpenAI

            self.client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=self.api_key,
            )
        except ImportError:
            raise ImportError(
                "openai package is required for OpenRouter. Install with: pip install openai"
            )

    def generate(
        self, prompt: str, max_retries: int = 3, backoff_factor: float = 1.0
    ) -> Optional[str]:
        """Generate text using OpenRouter with retry logic"""

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7,
                    top_p=0.9,
                    max_tokens=150,
                )

                return response.choices[0].message.content.strip()

            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    wait_time = backoff_factor * (2**attempt)
                    logger.info(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"All attempts failed for prompt: {prompt[:50]}...")
                    return None

        return None


class BenchmarkQueryGenerator:
    """Main class for generating benchmark queries"""

    # Difficulty levels
    DIFFICULTY_LEVELS = ["easy", "medium", "hard", "very hard"]

    def __init__(self, openrouter_model: str = None):
        """Initialize the generator with OpenRouter client"""

        self.model = openrouter_model or os.getenv(
            "OPENROUTER_AGENT_MODEL", "openai/gpt-4.1-mini"
        )
        self.client = OpenRouterClient(self.model)
        logger.info(f"Initialized OpenRouter client with model: {self.model}")

    def load_activities(self, filepath: str) -> pd.DataFrame:
        """Load activity names and their ISIC categories from the CSV file."""
        try:
            df = pd.read_csv(filepath)
            if "name" not in df.columns or "isic_category" not in df.columns:
                raise ValueError(
                    "Input CSV file must contain 'name' and 'isic_category' columns."
                )

            # Clean data: remove activities with missing names or categories
            df.dropna(subset=["name", "isic_category"], inplace=True)
            # Ensure we only have unique activities
            df.drop_duplicates(subset=["name"], inplace=True)

            logger.info(
                f"Loaded {len(df)} unique activities with categories from {filepath}"
            )
            return df[["name", "isic_category"]]

        except Exception as e:
            logger.error(f"Failed to load activities from {filepath}: {e}")
            raise

    def create_prompt(self, activity_name: str, difficulty: str) -> str:
        """Create a prompt for generating a search query"""
        # Base instruction
        base_instruction = f"""You are creating search queries that LCA experts would use to find this
        EcoInvent activity: "{activity_name}"

    Generate ONE search query in English only. No explanations, quotes, or additional text."""

        if difficulty == "easy":
            specific_instruction = """
    EASY difficulty - Extract the most obvious terms directly from the activity name:
    - Use 1-3 key words from the activity name itself
    - Direct material or process names
    - Anyone would immediately see the connection

    Examples:
    - "steel production" → "steel"
    - "market for waste paper" → "waste paper"
    - "cement production" → "cement"
    """

        elif difficulty == "medium":
            specific_instruction = """
    MEDIUM difficulty - Use alternative terms that are still clearly related:
    - Common synonyms or industry alternatives
    - Different wording but obvious connection
    - 2-4 words typically

    Examples:
    - "steel production" → "iron manufacturing"
    - "market for waste paper" → "recycled cardboard"
    - "cement production" → "concrete binding agent"
    """

        elif difficulty == "hard":
            specific_instruction = """
    HARD difficulty - Use technical terms requiring domain knowledge:
    - Industry abbreviations and technical jargon
    - Process-specific terminology
    - Chemical formulas or technical standards

    Examples:
    - "steel production" → "BOF steelmaking"
    - "market for waste paper" → "OCC fiber streams"
    - "cement production" → "clinker calcination process"
    """

        else:  # very hard
            specific_instruction = """
    VERY HARD difficulty - Use indirect references requiring deep expertise:
    - End products that use this process/material
    - Applications or downstream uses
    - Components or technical approaches
    - Only domain experts would make the connection

    Examples:
    - "steel production" → "automotive chassis materials"
    - "market for waste paper" → "sustainable packaging feedstock"
    - "cement production" → "structural foundation materials"
    - "chloroprene production" → "automotive gasket applications"
    - "lithium battery production" → "grid storage solutions"
    """

        prompt = f"""{base_instruction}

    {specific_instruction}

    Target activity: "{activity_name}"

    Generate the {difficulty} difficulty search query:"""

        return prompt

    def generate_query(
        self, activity_name: str, difficulty: str
    ) -> Optional[str]:
        """Generate a single search query"""

        prompt = self.create_prompt(activity_name, difficulty)

        try:
            result = self.client.generate(prompt)
            if result:
                # Clean up the result - remove quotes, extra whitespace
                query = result.strip().strip('"').strip("'").strip()
                return query
            return None

        except Exception as e:
            logger.error(
                f"Error generating query for {activity_name} ({difficulty}): {e}"
            )
            return None

    def generate_all_queries(
        self,
        activities_df: pd.DataFrame,
        difficulties: List[str] = None,
    ) -> pd.DataFrame:
        """Generate queries for all combinations of activities, difficulties, and languages"""

        if difficulties is None:
            difficulties = self.DIFFICULTY_LEVELS

        results = []
        total_combinations = len(activities_df) * len(difficulties)
        current = 0

        logger.info(f"Generating {total_combinations} queries in English...")

        for _, row in activities_df.iterrows():
            activity_name = row['name']
            isic_category = row['isic_category']

            for difficulty in difficulties:
                current += 1

                logger.info(
                    f"Progress: {current}/{total_combinations} - "
                    f"Activity: {activity_name[:30]}... | "
                    f"Difficulty: {difficulty}"
                )

                query = self.generate_query(activity_name, difficulty)

                results.append(
                    {
                        "id": current,
                        "language": "en",
                        "difficulty": difficulty,
                        "query": query if query else f"[GENERATION_FAILED] {activity_name}",
                        "reference_activity": activity_name,
                        "isic_category": isic_category,
                    }
                )

                # Add small delay to be respectful to the API
                time.sleep(0.1)

        df = pd.DataFrame(results)
        logger.info(f"Generated {len(df)} query records")
        return df

    def save_results(self, df: pd.DataFrame, filepath: str):
        """Save results to CSV file"""
        try:
            df.to_csv(filepath, index=False, encoding="utf-8")
            logger.info(f"Saved {len(df)} records to {filepath}")

            # Print summary statistics
            logger.info("\nGeneration Summary:")
            logger.info(f"Total queries: {len(df)}")
            logger.info(
                f"Failed generations: {len(df[df['query'].str.contains('GENERATION_FAILED', na=False)])}"
            )
            failed_queries = len(
                df[df["query"].str.contains("GENERATION_FAILED", na=False)]
            )
            success_rate = (len(df) - failed_queries) / len(df) * 100
            logger.info(f"Success rate: {success_rate:.1f}%")

            logger.info("\nBy difficulty:")
            print(df["difficulty"].value_counts().sort_index())

        except Exception as e:
            logger.error(f"Failed to save results to {filepath}: {e}")
            raise


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Generate benchmark queries for ecoinvent activities"
    )
    parser.add_argument(
        "--input",
        default="data/neo4j_import/activities.csv",
        help="Input CSV file with activity names (default: data/neo4j_import/activities.csv)",
    )
    parser.add_argument(
        "--output",
        default="data/benchmarks/benchmark_queries.csv",
        help="Output CSV file for generated queries (default: benchmark_queries.csv)",
    )
    parser.add_argument(
        "--difficulties",
        nargs="+",
        default=["easy", "medium", "hard", "very hard"],
        help="Difficulty levels to generate",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=200,
        help="Limit number of activities to process (for testing)",
    )
    parser.add_argument(
        "--openrouter-model",
        default=None,
        help="OpenRouter model to use (default from env or google/gemini-2.0-flash-exp:free)",
    )

    args = parser.parse_args()

    try:
        # Initialize generator
        generator = BenchmarkQueryGenerator(
            openrouter_model=args.openrouter_model,
        )

        # Check if input file exists
        if not Path(args.input).exists():
            logger.error(f"Input file {args.input} does not exist")
            sys.exit(1)

        # Load activities DataFrame
        activities_df = generator.load_activities(args.input)

        # Perform stratified sampling if a limit is set
        if args.limit and args.limit < len(activities_df):
            logger.info(
                f"Performing stratified sampling to select {args.limit} activities..."
            )

            try:
                # Calculate proportional sample size per category
                category_counts = activities_df["isic_category"].value_counts()
                logger.info(f"Found {len(category_counts)} unique categories")

                sampled_activities = []

                for category, count in category_counts.items():
                    # Calculate how many samples to take from this category
                    proportion = count / len(activities_df)
                    target_samples = max(1, int(round(proportion * args.limit)))

                    # Get activities in this category
                    category_activities = activities_df[
                        activities_df["isic_category"] == category
                    ]

                    # Sample from this category
                    if len(category_activities) <= target_samples:
                        # If category has fewer activities than target, take all
                        category_sample = category_activities
                    else:
                        # Sample the target number
                        category_sample = category_activities.sample(
                            n=target_samples, random_state=42
                        )

                    sampled_activities.append(category_sample)
                    logger.debug(
                        f"Category '{category}': {count} total, {len(category_sample)} sampled"
                    )

                # Combine all samples
                sampled_df = pd.concat(sampled_activities, ignore_index=True)

                # If we have more than the limit (due to rounding), randomly reduce
                if len(sampled_df) > args.limit:
                    sampled_df = sampled_df.sample(n=args.limit, random_state=42)

                # If we have fewer than the limit, add more from largest categories
                elif len(sampled_df) < args.limit:
                    remaining_needed = args.limit - len(sampled_df)
                    # Get activities not yet selected
                    remaining_activities = activities_df[
                        ~activities_df.index.isin(sampled_df.index)
                    ]
                    if len(remaining_activities) >= remaining_needed:
                        additional_sample = remaining_activities.sample(
                            n=remaining_needed, random_state=42
                        )
                        sampled_df = pd.concat(
                            [sampled_df, additional_sample], ignore_index=True
                        )

                activities = sampled_df["name"].tolist()
                logger.info(
                    f"Selected {len(activities)} activities from {sampled_df['isic_category'].nunique()} categories."
                )

                # Log category distribution in sample
                sample_category_counts = sampled_df["isic_category"].value_counts()
                logger.info(
                    f"Sample distribution: {dict(sample_category_counts.head())}"
                )

            except Exception as e:
                logger.error(f"Stratified sampling failed: {e}")
                logger.info("Falling back to random sampling...")
                sampled_df = activities_df.sample(n=args.limit, random_state=42)
                activities = sampled_df["name"].tolist()
                logger.info(
                    f"Selected {len(activities)} activities via random sampling."
                )

        else:
            sampled_df = activities_df
            activities = activities_df["name"].tolist()
            logger.info(f"Processing all {len(activities)} activities.")

        # Generate queries
        df = generator.generate_all_queries(
            activities_df=sampled_df,
            difficulties=args.difficulties,
        )

        # Save results
        generator.save_results(df, args.output)

        logger.info("Benchmark query generation completed successfully!")

    except KeyboardInterrupt:
        logger.info("Generation interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

import os
import sys
import time
import argparse
import logging
import pandas as pd
from typing import List, Optional
from pathlib import Path
from dotenv import load_dotenv
import ollama
from tqdm import tqdm

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Disable HTTP request logging from ollama/httpx
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("ollama").setLevel(logging.WARNING)


class OllamaTranslator:
    """Client for translating text using Ollama"""

    def __init__(
        self, model: str = "llama3.2:latest", host: str = "http://localhost:11434"
    ):
        self.model = model
        self.host = host
        self.client = ollama.Client(host=self.host)

    def translate(
        self,
        text: str,
        target_language: str,
        max_retries: int = 3,
        backoff_factor: float = 1.0,
    ) -> Optional[str]:
        """Translate text using Ollama with retry logic"""

        prompt = f"""Translate this search query into {target_language} language.
Keep it natural and appropriate for searching environmental/industrial databases.
Only return the translated text, no explanations or additional text.

Query to translate: "{text}"

Translation in {target_language}:"""

        for attempt in range(max_retries):
            try:
                response = self.client.chat(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    options={
                        "temperature": 0.3,
                        "num_predict": 100,
                    },
                )

                translation = response["message"]["content"].strip()

                # Clean up the response - remove quotes and extra text
                translation = translation.strip('"').strip("'").strip()

                # Remove common prefixes that models sometimes add
                prefixes_to_remove = [
                    "Translation:",
                    "Translation in",
                    f"{target_language}:",
                    "Here is the translation:",
                    "The translation is:",
                ]

                for prefix in prefixes_to_remove:
                    if translation.lower().startswith(prefix.lower()):
                        translation = translation[len(prefix):].strip()
                        translation = translation.strip('"').strip("'").strip()

                return translation

            except Exception as e:
                logger.warning(f"Translation attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    wait_time = backoff_factor * (2**attempt)
                    logger.info(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"All translation attempts failed for: {text[:50]}...")
                    return None

        return None


class BenchmarkTranslator:
    """Main class for translating benchmark queries"""

    # Target languages with their ISO codes and full names
    LANGUAGES = {
        "es": "Spanish",
        "fr": "French",
        "de": "German",
        "it": "Italian",
        "pt": "Portuguese",
        "zh": "Chinese",
        "ja": "Japanese",
        "ko": "Korean",
        "ru": "Russian",
        "ar": "Arabic",
    }

    def __init__(self, ollama_model: str = None, ollama_host: str = None):
        """Initialize the translator with Ollama client"""

        self.model = ollama_model or os.getenv("OLLAMA_AGENT_MODEL", "llama3.2:latest")
        self.host = ollama_host or os.getenv("OLLAMA_HOST", "http://localhost:11434")

        self.translator = OllamaTranslator(self.model, self.host)
        logger.info(f"Initialized Ollama translator with model: {self.model}")

    def load_benchmark_data(self, filepath: str) -> pd.DataFrame:
        """Load benchmark queries from CSV file"""
        try:
            df = pd.read_csv(filepath)
            required_columns = [
                "id",
                "language",
                "difficulty",
                "query",
                "reference_activity",
                "isic_category",
            ]

            if not all(col in df.columns for col in required_columns):
                raise ValueError(f"Input CSV must contain columns: {required_columns}")

            logger.info(f"Loaded {len(df)} benchmark queries from {filepath}")
            return df

        except Exception as e:
            logger.error(f"Failed to load benchmark data from {filepath}: {e}")
            raise

    def translate_query(self, query: str, target_language: str) -> Optional[str]:
        """Translate a single query"""
        if query.startswith("[GENERATION_FAILED]"):
            # Don't translate failed generations
            return query

        language_name = self.LANGUAGES.get(target_language, target_language)
        translation = self.translator.translate(query, language_name)

        return translation

    def translate_all_queries(
        self,
        df: pd.DataFrame,
        target_languages: List[str] = None,
    ) -> pd.DataFrame:
        """Translate all queries into target languages"""

        if target_languages is None:
            target_languages = list(self.LANGUAGES.keys())

        # Filter to only include supported languages
        target_languages = [lang for lang in target_languages if lang in self.LANGUAGES]

        if not target_languages:
            raise ValueError("No valid target languages specified")

        results = []

        # Keep original English queries
        english_queries = df[df["language"] == "en"].copy()
        for _, row in english_queries.iterrows():
            results.append(row.to_dict())

        total_translations = len(df) * len(target_languages)

        logger.info(
            f"Translating {len(df)} queries into {len(target_languages)} languages..."
        )
        logger.info(
            f"Target languages: {[self.LANGUAGES[lang] for lang in target_languages]}"
        )

        # Create overall progress bar
        with tqdm(
            total=total_translations,
            desc="Overall Translation Progress",
            unit="queries",
            colour="green",
        ) as pbar:
            for target_lang in target_languages:
                language_name = self.LANGUAGES[target_lang]

                # Create language-specific progress bar
                with tqdm(
                    total=len(df),
                    desc=f"Translating to {language_name}",
                    unit="queries",
                    leave=False,
                    colour="blue",
                ) as lang_pbar:
                    for _, row in df.iterrows():
                        translated_query = self.translate_query(
                            row["query"], target_lang
                        )

                        # Create new row with translated content
                        translated_row = row.copy()
                        translated_row["id"] = f"{row['id']}_{target_lang}"
                        translated_row["language"] = target_lang
                        translated_row["query"] = (
                            translated_query
                            if translated_query
                            else f"[TRANSLATION_FAILED] {row['query']}"
                        )

                        results.append(translated_row.to_dict())

                        # Update progress bars
                        lang_pbar.set_postfix(
                            {
                                "Query": row["query"][:30] + "..."
                                if len(row["query"]) > 30
                                else row["query"]
                            }
                        )
                        lang_pbar.update(1)
                        pbar.update(1)

                        # Small delay to be respectful
                        time.sleep(0.1)

        result_df = pd.DataFrame(results)
        logger.info(f"Generated {len(result_df)} translated query records")

        return result_df

    def save_results(self, df: pd.DataFrame, filepath: str):
        """Save translated results to CSV file"""
        try:
            df.to_csv(filepath, index=False, encoding="utf-8")
            logger.info(f"Saved {len(df)} records to {filepath}")

            # Print summary statistics
            logger.info("\nTranslation Summary:")
            logger.info(f"Total queries: {len(df)}")

            # Count failed translations
            failed_translations = len(
                df[df["query"].str.contains("TRANSLATION_FAILED", na=False)]
            )
            failed_generations = len(
                df[df["query"].str.contains("GENERATION_FAILED", na=False)]
            )

            logger.info(f"Failed translations: {failed_translations}")
            logger.info(f"Failed generations (from original): {failed_generations}")

            success_rate = (
                (len(df) - failed_translations - failed_generations) / len(df) * 100
            )
            logger.info(f"Translation success rate: {success_rate:.1f}%")

            logger.info("\nBy language:")
            print(df["language"].value_counts().sort_index())

            logger.info("\nBy difficulty:")
            print(df["difficulty"].value_counts().sort_index())

        except Exception as e:
            logger.error(f"Failed to save results to {filepath}: {e}")
            raise


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="Translate benchmark queries into multiple languages using Ollama"
    )
    parser.add_argument(
        "--input",
        default="data/benchmarks/benchmark_queries.csv",
        help="Input CSV file with benchmark queries (default: benchmark_queries.csv)",
    )
    parser.add_argument(
        "--output",
        default="data/benchmarks/benchmark_queries_translated.csv",
        help="Output CSV file for translated queries (default: benchmark_queries_translated.csv)",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["es", "fr", "de", "it", "pt", "zh", "ja", "ko", "ru", "ar"],
        help="Target language codes to translate to (default: es fr de it pt zh ja ko ru ar)",
    )
    parser.add_argument(
        "--ollama-model",
        default=None,
        help="Ollama model to use (default from env or llama3.2:latest)",
    )
    parser.add_argument(
        "--ollama-host",
        default=None,
        help="Ollama host URL (default from env or http://localhost:11434)",
    )

    args = parser.parse_args()

    try:
        # Initialize translator
        translator = BenchmarkTranslator(
            ollama_model=args.ollama_model,
            ollama_host=args.ollama_host,
        )

        # Check if input file exists
        if not Path(args.input).exists():
            logger.error(f"Input file {args.input} does not exist")
            sys.exit(1)

        # Load benchmark data
        df = translator.load_benchmark_data(args.input)

        # Validate target languages
        invalid_languages = [
            lang for lang in args.languages if lang not in translator.LANGUAGES
        ]
        if invalid_languages:
            logger.error(f"Invalid language codes: {invalid_languages}")
            logger.info(f"Available languages: {list(translator.LANGUAGES.keys())}")
            sys.exit(1)

        # Translate queries
        translated_df = translator.translate_all_queries(
            df=df,
            target_languages=args.languages,
        )

        # Save results
        translator.save_results(translated_df, args.output)

        logger.info("Benchmark translation completed successfully!")

    except KeyboardInterrupt:
        logger.info("Translation interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Translation failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

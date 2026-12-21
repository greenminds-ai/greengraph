import os
from tqdm import tqdm
from neo4j import GraphDatabase
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Neo4j connection settings from environment variables
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "greenminds")

EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "ollama").lower()

# Ollama settings
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "nomic-embed-text")

# Google AI settings
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_EMBEDDING_MODEL = os.getenv(
    "GOOGLE_EMBEDDING_MODEL", "text-multilingual-embedding-002"
)

# OpenAI settings
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# Batch size for fetching activities
BATCH_SIZE = 500

# Embedding dimensions for different models
EMBEDDING_DIMENSIONS = {
    "nomic-embed-text": 768,
    "text-multilingual-embedding-002": 768,
    "mxbai-embed-large": 1024,
    "embeddinggemma:latest": 768,
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}


def get_ollama_embedding(text, model=OLLAMA_MODEL):
    """Get embedding vector from Ollama API for the given text."""
    try:
        import ollama

        response = ollama.embed(
            model=model,
            input=text,
        )
        return response["embeddings"][0]
    except Exception as e:
        print(f"Error getting embedding for text: {e}")
        return None


def get_google_embedding(text, model=GOOGLE_EMBEDDING_MODEL):
    """Get embedding vector from Google AI API using the modern SDK."""
    try:
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY not found in environment variables")

        # Import Google AI SDK
        from google import genai

        # Configure the client
        client = genai.Client(api_key=GOOGLE_API_KEY)

        # Get embedding using the modern SDK
        result = client.models.embed_content(model=model, contents=text)
        [embedding] = result.embeddings
        return embedding.values

    except Exception as e:
        print(f"Error getting Google embedding with SDK: {e}")


def get_openai_embedding(text, model=OPENAI_EMBEDDING_MODEL):
    """Get embedding vector from OpenAI Embeddings API using the official SDK."""
    try:
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY not found in environment variables")

        from openai import OpenAI

        client = OpenAI(api_key=OPENAI_API_KEY)
        kwargs = {"model": model, "input": text}

        resp = client.embeddings.create(**kwargs)
        return resp.data[0].embedding
    except Exception as e:
        print(f"Error getting OpenAI embedding: {e}")
        return None


def get_embedding(text):
    """Get embedding based on the configured provider."""
    if EMBEDDING_PROVIDER == "google":
        return get_google_embedding(text)
    if EMBEDDING_PROVIDER == "openai":
        return get_openai_embedding(text)
    return get_ollama_embedding(text)


def get_embedding_property_name():
    """Get the property name for storing embeddings based on the current provider and model."""
    if EMBEDDING_PROVIDER == "google":
        model_name = GOOGLE_EMBEDDING_MODEL.replace("-", "_").replace(":", "_")
        return f"embedding_{EMBEDDING_PROVIDER}_{model_name}"
    elif EMBEDDING_PROVIDER == "openai":
        model_name = OPENAI_EMBEDDING_MODEL.replace("-", "_").replace(":", "_")
        return f"embedding_{EMBEDDING_PROVIDER}_{model_name}"
    else:  # ollama
        model_name = OLLAMA_MODEL.replace("-", "_").replace(":", "_")
        return f"embedding_{EMBEDDING_PROVIDER}_{model_name}"


def get_expected_dimensions():
    """Get expected dimensions for the current embedding model."""
    if EMBEDDING_PROVIDER == "google":
        return EMBEDDING_DIMENSIONS.get(GOOGLE_EMBEDDING_MODEL, 768)
    if EMBEDDING_PROVIDER == "openai":
        return EMBEDDING_DIMENSIONS.get(OPENAI_EMBEDDING_MODEL, 1536)
    return EMBEDDING_DIMENSIONS.get(OLLAMA_MODEL, 768)


def create_combined_text(name, activity_type, comment):
    """Create a combined text from activity name, type, and comment.

    Including the activity type lets the embedding model distinguish
    'market for X' (market activity) from 'X production' (processwithreferenceproduct)
    even when the names are otherwise similar.
    """
    parts = [name]
    if activity_type:
        parts.append(activity_type)
    if comment:
        parts.append(comment)
    return ". ".join(parts)


def create_indexes(session, dimensions):
    """Create vector and keyword indices for searching."""
    print("\nCreating indices for search functionality...")

    embedding_property = get_embedding_property_name()
    vector_index_name = f"activity_{embedding_property}"

    # Create vector index for similarity search
    try:
        print(f"Dropping existing vector index {vector_index_name} if it exists...")
        session.run(f"DROP INDEX {vector_index_name} IF EXISTS")

        print(f"Creating vector index {vector_index_name} for embeddings with {dimensions} dimensions...")
        session.run(f"""
        CREATE VECTOR INDEX {vector_index_name}
        FOR (a:Activity)
        ON a.{embedding_property}
        OPTIONS {{indexConfig: {{
          `vector.dimensions`: {dimensions},
          `vector.similarity_function`: 'cosine'
        }}}}
        """)
        print(f"Vector index {vector_index_name} created successfully")
    except Exception as e:
        print(
            f"Note: Vector index creation failed, may not be supported in your Neo4j version: {e}"
        )

    # Create keyword index for full text search
    try:
        print("Dropping existing keyword index if it exists...")
        session.run("DROP INDEX activity_keyword IF EXISTS")

        print("Creating keyword index for full text search...")
        session.run("""
        CREATE FULLTEXT INDEX activity_keyword IF NOT EXISTS
        FOR (a:Activity)
        ON EACH [a.name, a.comment]
        """)
        print("Keyword index created successfully")
    except Exception as e:
        print(f"Note: Keyword index creation failed: {e}")


def process_activities_batch(session, batch):
    """Process a batch of activities and create embeddings."""
    embeddings_created = 0
    embedding_property = get_embedding_property_name()

    # Add tqdm progress bar for processing activities within a batch
    for id, name, activity_type, comment in tqdm(batch, desc="Creating embeddings", unit="activity"):
        combined_text = create_combined_text(name, activity_type, comment)
        embedding = get_embedding(combined_text)

        if embedding:
            # Store the embedding in Neo4j
            session.run(
                f"""
            MATCH (a:Activity {{id: $id}})
            SET a.{embedding_property} = $embedding
            """,
                id=id,
                embedding=embedding,
            )
            embeddings_created += 1
        else:
            print(
                f"Warning: Could not generate embedding for activity: {id} - {combined_text}"
            )

    return embeddings_created


def check_embedding_dimensions():
    """Check the actual dimensions of the embedding model"""
    if EMBEDDING_PROVIDER == "google":
        current_model = GOOGLE_EMBEDDING_MODEL
    elif EMBEDDING_PROVIDER == "openai":
        current_model = OPENAI_EMBEDDING_MODEL
    else:
        current_model = OLLAMA_MODEL

    print(
        f"\nChecking embedding dimensions for {EMBEDDING_PROVIDER} model: {current_model}"
    )

    # Test with a simple text
    test_embedding = get_embedding("test text")

    if test_embedding:
        actual_dimensions = len(test_embedding)
        print(f"Actual embedding dimensions: {actual_dimensions}")
        return actual_dimensions
    else:
        print("Could not get test embedding")
        return None


def main(reindex=False):
    if EMBEDDING_PROVIDER == "google":
        current_model = GOOGLE_EMBEDDING_MODEL
    elif EMBEDDING_PROVIDER == "openai":
        current_model = OPENAI_EMBEDDING_MODEL
    else:
        current_model = OLLAMA_MODEL

    embedding_property = get_embedding_property_name()
    print(f"Creating embeddings for activities using {EMBEDDING_PROVIDER} with model: {current_model}")
    print(f"Storing embeddings in property: {embedding_property}")

    # Check embedding dimensions first
    actual_dimensions = check_embedding_dimensions()
    expected_dimensions = get_expected_dimensions()

    if actual_dimensions and actual_dimensions != expected_dimensions:
        print(
            f"⚠️  WARNING: Expected {expected_dimensions} dimensions but model produces {actual_dimensions}"
        )
        print("This may cause vector index issues!")
        # Use actual dimensions for index creation
        index_dimensions = actual_dimensions
    else:
        index_dimensions = actual_dimensions or expected_dimensions

    # Connect to Neo4j
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    with driver.session() as session:
        # Add embedding property to activities if it doesn't exist
        print("Setting up embedding property on Activity nodes...")
        session.run("""
        CREATE CONSTRAINT IF NOT EXISTS FOR (a:Activity) REQUIRE a.id IS UNIQUE
        """)

        # Clear existing embeddings if reindex is requested
        if reindex:
            print(f"Clearing existing embeddings for property {embedding_property}...")
            result = session.run(f"""
            MATCH (a:Activity)
            WHERE a.type IN ['processwithreferenceproduct', 'market activity']
              AND a.{embedding_property} IS NOT NULL
            REMOVE a.{embedding_property}
            RETURN count(a) as cleared
            """)
            cleared_count = result.single()["cleared"]
            print(f"Cleared {cleared_count} existing embeddings")

        # Count total activities that need embeddings
        print(f"Counting activities without embeddings for {embedding_property}...")
        result = session.run(f"""
        MATCH (a:Activity)
        WHERE a.type IN ['processwithreferenceproduct', 'market activity']
          AND a.{embedding_property} IS NULL
        RETURN count(a) as count
        """)

        total_activities = result.single()["count"]
        print(f"Found {total_activities} activities needing embeddings")

        if total_activities == 0:
            print("No activities need embeddings, skipping to index creation")
        else:
            # Process activities in batches
            total_embeddings_created = 0

            # Create outer progress bar for batches
            pbar = tqdm(
                total=total_activities, desc="Overall progress", unit="activity"
            )

            # Fetch and process activities in batches
            print(f"Processing activities in batches of {BATCH_SIZE}...")

            batch_count = 0
            while True:
                batch_count += 1
                print(f"\nBatch {batch_count}:")

                # Fetch next batch of activities
                result = session.run(
                    f"""
                MATCH (a:Activity)
                WHERE a.type IN ['processwithreferenceproduct', 'market activity']
                  AND a.{embedding_property} IS NULL
                RETURN a.id AS id, a.name AS name, a.type AS type, a.comment AS comment
                ORDER BY a.id
                LIMIT $limit
                """,
                    limit=BATCH_SIZE,
                )

                batch = [
                    (record["id"], record["name"], record["type"], record["comment"])
                    for record in result
                ]

                if not batch:
                    print("No more activities to process")
                    break

                # Process the batch and get count of embeddings created
                embeddings_created = process_activities_batch(session, batch)
                total_embeddings_created += embeddings_created

                # Update the main progress bar
                pbar.update(len(batch))

                print(f"Created {embeddings_created} embeddings in this batch")
                print(f"Total embeddings created so far: {total_embeddings_created}")

                # If we processed fewer than BATCH_SIZE, we're probably done
                if len(batch) < BATCH_SIZE:
                    print("Last batch processed (smaller than batch size)")
                    break

            # Close the main progress bar
            pbar.close()
            print(f"\nCreated {total_embeddings_created} new embeddings in total")

        # Count total activities with embeddings
        result = session.run(f"""
        MATCH (a:Activity)
        WHERE a.{embedding_property} IS NOT NULL
        RETURN count(a) as count
        """)

        embedding_count = result.single()["count"]
        print(f"Total activities with embeddings: {embedding_count}")

        # Create indices as a separate step
        create_indexes(session, index_dimensions)

    driver.close()
    print("Embedding creation completed!")


if __name__ == "__main__":
    main(reindex=True)  # Set to True to clear existing embeddings

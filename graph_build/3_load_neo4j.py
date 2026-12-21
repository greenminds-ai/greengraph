import os
import sys
import time
from pathlib import Path
from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable, AuthError
from dotenv import load_dotenv

load_dotenv()

# Configuration
NEO4J_URI = "bolt://localhost:7687"  # Default Neo4j URI
NEO4J_USER = "neo4j"  # Default Neo4j username
NEO4J_PASSWORD = ""  # Set NEO4J_PASSWORD in .env
CSV_DIR = Path("data/neo4j_import")  # Directory containing CSV files
NEO4J_IMPORT_DIR = ""  # Set NEO4J_IMPORT_DIR in .env (your Neo4j DBMS import folder)


def get_config_from_env():
    """Get configuration from environment variables if present."""
    global NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, NEO4J_IMPORT_DIR

    NEO4J_URI = os.environ.get("NEO4J_URI", NEO4J_URI)
    NEO4J_USER = os.environ.get("NEO4J_USER", NEO4J_USER)
    NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", NEO4J_PASSWORD)
    NEO4J_IMPORT_DIR = os.environ.get("NEO4J_IMPORT_DIR", NEO4J_IMPORT_DIR)


def check_csv_files():
    """Check if all required CSV files exist."""
    required_files = [
        "activities.csv",
        "categories.csv",
        "locations.csv",
        "units.csv",
        "activity_category.csv",
        "activity_location.csv",
        "activity_unit.csv",
        "exchanges.csv",
        "activity_method.csv",
        "methods.csv",
    ]

    missing_files = []
    for file in required_files:
        if not (CSV_DIR / file).exists():
            missing_files.append(file)

    if missing_files:
        print(f"Error: Missing CSV files: {', '.join(missing_files)}")
        print(f"Expected location: {CSV_DIR.absolute()}")
        print("Please run the 2_create_graph_from_db.py script first.")
        return False

    return True


def prepare_import_files():
    """Copy or check files for Neo4j import."""
    if NEO4J_IMPORT_DIR:
        # If we have a direct import directory, copy files there
        import_dir = Path(NEO4J_IMPORT_DIR)
        if not import_dir.exists():
            print(f"Error: Neo4j import directory does not exist: {import_dir}")
            return False

        print(f"Copying CSV files to Neo4j import directory: {import_dir}")
        for file in CSV_DIR.glob("*.csv"):
            target = import_dir / file.name
            print(f"  {file.name} -> {target}")
            with open(file, "rb") as src, open(target, "wb") as dst:
                dst.write(src.read())
        return True
    else:
        # Otherwise, provide manual instructions
        print("\nNeo4j Import Directory not specified.")
        print("Please copy the CSV files to your Neo4j import directory manually.")
        print(f"CSV files are located in: {CSV_DIR.absolute()}")

        input("Press Enter to continue once files are copied...")
        return True


def run_import(driver):
    """Execute the Neo4j import using the provided driver."""
    # Define import queries
    constraint_queries = [
        "CREATE CONSTRAINT activity_id IF NOT EXISTS FOR (a:Activity) REQUIRE a.id IS UNIQUE",
        "CREATE CONSTRAINT category_id IF NOT EXISTS FOR (c:Category) REQUIRE c.id IS UNIQUE",
        "CREATE CONSTRAINT location_id IF NOT EXISTS FOR (l:Location) REQUIRE l.id IS UNIQUE",
        "CREATE CONSTRAINT unit_id IF NOT EXISTS FOR (u:Unit) REQUIRE u.id IS UNIQUE",
        "CREATE CONSTRAINT method_id IF NOT EXISTS FOR (m:Method) REQUIRE m.id IS UNIQUE",
    ]

    # Define batch size
    BATCH_SIZE = 5000

    with driver.session() as session:
        # Step 1: Create constraints
        print("\nCreating constraints...")
        for query in constraint_queries:
            print(f"Executing: {query}")
            session.run(query)

        # Step 2: Import nodes with batching
        print("\nImporting nodes...")

        # Activities
        start_time = time.time()
        print("Importing Activity nodes (batched)...")
        session.run(
            """
            CALL apoc.periodic.iterate(
              "LOAD CSV WITH HEADERS FROM 'file:///activities.csv' AS row RETURN row",
              "CREATE (a:Activity {id: row.id, name: row.name, type: row.type, comment: row.comment})",
              {batchSize: """
            + str(BATCH_SIZE)
            + """, parallel: false}
            )
        """
        )
        print(f"  Completed in {time.time() - start_time:.2f} seconds")

        # Categories
        start_time = time.time()
        print("Importing Category nodes (batched)...")
        session.run(
            """
            CALL apoc.periodic.iterate(
              "LOAD CSV WITH HEADERS FROM 'file:///categories.csv' AS row RETURN row",
              "CREATE (c:Category {id: row.id, name: row.name, system: row.system})",
              {batchSize: """
            + str(BATCH_SIZE)
            + """, parallel: false}
            )
        """
        )
        print(f"  Completed in {time.time() - start_time:.2f} seconds")

        # Locations
        start_time = time.time()
        print("Importing Location nodes (batched)...")
        session.run(
            """
            CALL apoc.periodic.iterate(
              "LOAD CSV WITH HEADERS FROM 'file:///locations.csv' AS row RETURN row",
              "CREATE (l:Location {id: row.id, name: row.name})",
              {batchSize: """
            + str(BATCH_SIZE)
            + """, parallel: false}
            )
        """
        )
        print(f"  Completed in {time.time() - start_time:.2f} seconds")

        # Units
        start_time = time.time()
        print("Importing Unit nodes (batched)...")
        session.run(
            """
            CALL apoc.periodic.iterate(
              "LOAD CSV WITH HEADERS FROM 'file:///units.csv' AS row RETURN row",
              "CREATE (u:Unit {id: row.id, name: row.name})",
              {batchSize: """
            + str(BATCH_SIZE)
            + """, parallel: false}
            )
        """
        )
        print(f"  Completed in {time.time() - start_time:.2f} seconds")

        # Methods
        start_time = time.time()
        print("Importing Method nodes (batched)...")
        session.run(
            """
            CALL apoc.periodic.iterate(
              "LOAD CSV WITH HEADERS FROM 'file:///methods.csv' AS row RETURN row",
              "CREATE (m:Method {
                id: row.id,
                name: row.name,
                origin: row.origin,
                family: row.family,
                impact_category: row.impact_category,
                variant: row.variant,
                unit: row.unit,
                num_cfs: CASE WHEN row.num_cfs = '' THEN 0 ELSE toInteger(row.num_cfs) END,
                ecoinvent_version: row.ecoinvent_version,
                database: row.database,
                abbreviation: row.abbreviation
              })",
              {batchSize: """
            + str(BATCH_SIZE)
            + """, parallel: false}
            )
        """
        )
        print(f"  Completed in {time.time() - start_time:.2f} seconds")

        # Step 3: Import relationships with batching
        print("\nImporting relationships...")

        # Activity-Category
        start_time = time.time()
        print("Importing IN_CATEGORY relationships (batched)...")
        session.run(
            """
            CALL apoc.periodic.iterate(
              "LOAD CSV WITH HEADERS FROM 'file:///activity_category.csv' AS row RETURN row",
              "MATCH (a:Activity {id: row.source_id})
               MATCH (c:Category {id: row.target_id})
               CREATE (a)-[:IN_CATEGORY {system: row.system}]->(c)",
              {batchSize: """
            + str(BATCH_SIZE)
            + """, parallel: false}
            )
        """
        )
        print(f"  Completed in {time.time() - start_time:.2f} seconds")

        # Activity-Location
        start_time = time.time()
        print("Importing LOCATED_IN relationships (batched)...")
        session.run(
            """
            CALL apoc.periodic.iterate(
              "LOAD CSV WITH HEADERS FROM 'file:///activity_location.csv' AS row RETURN row",
              "MATCH (a:Activity {id: row.source_id})
               MATCH (l:Location {id: row.target_id})
               CREATE (a)-[:LOCATED_IN]->(l)",
              {batchSize: """
            + str(BATCH_SIZE)
            + """, parallel: false}
            )
        """
        )
        print(f"  Completed in {time.time() - start_time:.2f} seconds")

        # Activity-Unit
        start_time = time.time()
        print("Importing MEASURED_IN relationships (batched)...")
        session.run(
            """
            CALL apoc.periodic.iterate(
              "LOAD CSV WITH HEADERS FROM 'file:///activity_unit.csv' AS row RETURN row",
              "MATCH (a:Activity {id: row.source_id})
               MATCH (u:Unit {id: row.target_id})
               CREATE (a)-[:MEASURED_IN]->(u)",
              {batchSize: """
            + str(BATCH_SIZE)
            + """, parallel: false}
            )
        """
        )
        print(f"  Completed in {time.time() - start_time:.2f} seconds")

        # Exchanges (excluding self-references)
        start_time = time.time()
        print(
            "Importing EXCHANGES relationships (batched, excluding self-references)..."
        )
        session.run(
            """
            CALL apoc.periodic.iterate(
              "LOAD CSV WITH HEADERS FROM 'file:///exchanges.csv' AS row
               WITH row WHERE row.source_id <> row.target_id
               RETURN row",
              "MATCH (a1:Activity {id: row.source_id})
               MATCH (a2:Activity {id: row.target_id})
               CREATE (a1)-[:EXCHANGES {
                 type: row.exchange_type,
                 amount: toFloat(row.amount),
                 unit: row.unit
               }]->(a2)",
              {batchSize: """
            + str(BATCH_SIZE)
            + """, parallel: false}
            )
        """
        )
        print(f"  Completed in {time.time() - start_time:.2f} seconds")

        # Self exchanges (self-references)
        start_time = time.time()
        print("Importing PRODUCES relationships (self-references, batched)...")
        session.run(
            """
            CALL apoc.periodic.iterate(
              "LOAD CSV WITH HEADERS FROM 'file:///exchanges.csv' AS row
               WITH row WHERE row.source_id = row.target_id
               RETURN row",
              "MATCH (a:Activity {id: row.source_id})
               CREATE (a)-[:PRODUCES {
                 type: row.exchange_type,
                 amount: toFloat(row.amount),
                 unit: row.unit
               }]->(a)",
              {batchSize: """
            + str(BATCH_SIZE)
            + """, parallel: false}
            )
        """
        )
        print(f"  Completed in {time.time() - start_time:.2f} seconds")

        # Activity-Method
        start_time = time.time()
        print("Importing HAS_IMPACT relationships (batched)...")
        session.run(
            """
            CALL apoc.periodic.iterate(
              "LOAD CSV WITH HEADERS FROM 'file:///activity_method.csv' AS row RETURN row",
              "MATCH (a:Activity {id: row.source_id})
               MATCH (m:Method {id: row.target_id})
               CREATE (a)-[:HAS_IMPACT {score: toFloat(row.score)}]->(m)",
              {batchSize: """
            + str(BATCH_SIZE)
            + """, parallel: false}
            )
        """
        )
        print(f"  Completed in {time.time() - start_time:.2f} seconds")

        # Step 4: Verify import
        print("\nVerifying import...")

        node_counts = {}
        for label in ["Activity", "Category", "Location", "Unit", "Method"]:
            result = session.run(f"MATCH (n:{label}) RETURN count(n) as count")
            node_counts[label] = result.single()["count"]

        rel_counts = {}
        rel_types = [
            "IN_CATEGORY",
            "LOCATED_IN",
            "MEASURED_IN",
            "EXCHANGES",
            "HAS_IMPACT",
        ]
        for rel_type in rel_types:
            result = session.run(
                f"MATCH ()-[r:{rel_type}]->() RETURN count(r) as count"
            )
            rel_counts[rel_type] = result.single()["count"]

        print("\nImport Summary:")
        print("Nodes:")
        for label, count in node_counts.items():
            print(f"  - {label}: {count:,}")
        print("Relationships:")
        for rel_type, count in rel_counts.items():
            print(f"  - {rel_type}: {count:,}")


def main():
    """Main function to run the import process."""
    print("Neo4j Import Script")
    print("===================")

    # Load configuration from environment if available
    get_config_from_env()

    # Check if CSV files exist
    if not check_csv_files():
        return 1

    # Prepare import files
    if not prepare_import_files():
        return 1

    # Connect to Neo4j
    print(f"\nConnecting to Neo4j at {NEO4J_URI}...")
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
        print("Connected to Neo4j successfully")
    except (ServiceUnavailable, AuthError) as e:
        print(f"Error connecting to Neo4j: {str(e)}")
        print("\nPlease check:")
        print("1. Neo4j is running")
        print("2. Connection URI is correct")
        print("3. Username and password are correct")
        return 1

    try:
        # Run the import process
        run_import(driver)
        print("\nImport completed successfully!")
    except Exception as e:
        print(f"\nError during import: {str(e)}")
        return 1
    finally:
        driver.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())

import bw2data as bd
import bw2calc as bc
import time
import pandas as pd
import os
import csv
import sys
import warnings

# Print Brightway versions for debugging
print(f"bw2data version: {bd.__version__}")
print(f"bw2calc version: {bc.__version__}")
print(f"Python version: {sys.version}")

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)

# Create export directory if it doesn't exist
os.makedirs("data/neo4j_import", exist_ok=True)

# Select project and database with error handling
print("\nSetting up Brightway2 environment...")
try:
    # Try to set project with update=False to avoid automatic updates
    bd.projects.set_current("ecoinvent_project")
    print(f"Current project: {bd.projects.current}")
except Exception as e:
    print(f"Warning: Error setting project with update=False: {e}")
    try:
        # Try standard project setting
        bd.projects.set_current("ecoinvent_project")
        print(f"Current project: {bd.projects.current}")
    except Exception as e2:
        print(f"Critical error with project: {e2}")
        print("Available projects:", bd.projects)
        sys.exit("Cannot continue without project access")

print("Available databases:", list(bd.databases))

# Check if database exists
if "ecoinvent-3.11-cutoff" not in bd.databases:
    raise ValueError(
        "Database 'ecoinvent 3.11 cutoff' not found. Run the import script first."
    )

# Load ecoinvent database
print("Loading database 'ecoinvent 3.11 cutoff'...")
db = bd.Database("ecoinvent-3.11-cutoff")

print(f"Ecoinvent database contains {len(db)} activities")
if len(db) < 1000:
    print("WARNING: Database seems small for ecoinvent (less than 1000 activities)")

# Also load the biosphere database
print("Loading biosphere database...")
biosphere_db = bd.Database("ecoinvent-3.11-biosphere")
print(f"Biosphere database contains {len(biosphere_db)} flows")

# Define node and relationship types for Neo4j
print("\nExtracting data for Neo4j graph model...")

# Create containers for different node and edge types
activity_nodes = []  # Main process nodes
category_nodes = []  # Category nodes
location_nodes = []  # Location nodes
unit_nodes = []  # Unit nodes
method_nodes = []  # LCIA Method nodes

# Relationships
activity_category_edges = []  # Activity to Category
activity_location_edges = []  # Activity to Location
activity_unit_edges = []  # Activity to Unit
exchange_edges = []  # Activity to Activity (exchanges)
activity_method_edges = []  # Activity to Method (LCIA scores)

# Track unique values
unique_categories = set()
unique_locations = set()
unique_units = set()
unique_biosphere_flows = set()
unique_methods = set()


def process_comment(comment):
    """Process comments that may contain structured data with ['text', ...] format"""
    if not comment:
        return ""

    # If already a string and contains ['text' pattern
    if isinstance(comment, str):
        if "['text'" in comment:
            try:
                # Try to clean up text representations of lists
                lines = comment.split("\n")
                processed_lines = []

                for line in lines:
                    if "['text'" in line:
                        # Extract content after 'text'
                        try:
                            parts = line.split("'")
                            if len(parts) >= 4:
                                processed_lines.append(parts[3])
                            else:
                                processed_lines.append(line)
                        except Exception:
                            processed_lines.append(line)
                    else:
                        processed_lines.append(line)

                return "\n".join(processed_lines)
            except Exception:
                return comment
        return comment

    # If list, extract text elements
    if isinstance(comment, list):
        result = []
        for item in comment:
            if isinstance(item, list) and len(item) > 1 and item[0] == "text":
                result.append(item[1])
            elif isinstance(item, str):
                result.append(item)
            else:
                result.append(str(item))
        return "\n".join(result)

    # Fallback
    return str(comment)


def sanitize_for_csv(text):
    """
    Clean text to avoid CSV formatting issues:
    - Replace double quotes with two double quotes (proper CSV escaping)
    - Replace newlines with spaces
    """
    if not text:
        return ""

    if not isinstance(text, str):
        text = str(text)

    # Replace double quotes with two double quotes (proper CSV escaping)
    text = text.replace('"', '""')

    # Replace newlines with spaces
    text = text.replace("\n", " ")
    text = text.replace("\r", " ")

    return text


# Process methods
print("\nProcessing LCIA methods...")
all_methods = list(bd.methods)
print(f"Found {len(all_methods)} LCIA methods")


# Helper functions for method processing
def method_tuple_to_id(method_tuple):
    """Convert a method tuple to a sanitized ID for Neo4j"""
    return "_".join(
        [
            str(m)
            .replace(" ", "_")
            .replace("/", "_")
            .replace("-", "_")
            .replace(".", "_")
            for m in method_tuple
        ]
    )


# Process methods
print("\nProcessing LCIA methods...")
all_methods = list(bd.methods)
print(f"Found {len(all_methods)} LCIA methods")

# Create method nodes with proper metadata structure
print("Creating method nodes...")
for method_tuple in all_methods:
    method_id = method_tuple_to_id(method_tuple)

    if method_id not in unique_methods:
        try:
            # Get method metadata
            method_metadata = bd.methods[method_tuple]

            # Parse tuple elements properly
            method_origin = method_tuple[0] if len(method_tuple) > 0 else ""
            method_family = method_tuple[1] if len(method_tuple) > 1 else ""
            impact_category = method_tuple[2] if len(method_tuple) > 2 else ""
            method_variant = method_tuple[3] if len(method_tuple) > 3 else ""

            # Extract metadata fields
            unit = method_metadata.get("unit", "")
            num_cfs = method_metadata.get("num_cfs", 0)
            ecoinvent_version = method_metadata.get("ecoinvent_version", "")
            database = method_metadata.get("database", "")
            abbreviation = method_metadata.get("abbreviation", "")

            # Create method node with complete metadata
            method_nodes.append(
                {
                    "id": method_id,
                    "name": " - ".join([str(m) for m in method_tuple]),
                    "origin": method_origin,
                    "family": method_family,
                    "impact_category": impact_category,
                    "variant": method_variant,
                    "unit": unit,
                    "num_cfs": num_cfs,
                    "ecoinvent_version": ecoinvent_version,
                    "database": database,
                    "abbreviation": abbreviation,
                }
            )

            unique_methods.add(method_id)

        except Exception as e:
            print(f"Error processing method {method_tuple}: {e}")
            # Create minimal method node if metadata extraction fails
            method_nodes.append(
                {
                    "id": method_id,
                    "name": " - ".join([str(m) for m in method_tuple]),
                    "origin": method_tuple[0] if len(method_tuple) > 0 else "",
                    "family": method_tuple[1] if len(method_tuple) > 1 else "",
                    "impact_category": method_tuple[2] if len(method_tuple) > 2 else "",
                    "variant": method_tuple[3] if len(method_tuple) > 3 else "",
                }
            )
            unique_methods.add(method_id)

print(f"Created {len(method_nodes)} method nodes")

# Process activities for LCIA
activities_for_lcia = []
activity_ids = []

# Process activities
counter = 0
total_activities = len(db)

for act in db:
    # Update counter
    counter += 1
    if counter % 1000 == 0:
        print(f"Processing activity {counter}/{total_activities}...")

    # Process activity node
    activity_id = str(act.key[1])
    name = act["name"]
    location = act.get("location", "GLO")
    unit = act["unit"]
    activity_type = act["type"]
    comment = process_comment(act.get("comment", ""))
    sanitized_comment = sanitize_for_csv(comment)

    # Collect process activities for LCIA calculation
    if activity_type == "processwithreferenceproduct":
        activities_for_lcia.append(act)
        activity_ids.append(activity_id)

    categories = []
    if "classifications" in act:
        classifications = act["classifications"]
        for classification_system, category_value in classifications:
            # Create a composite category ID to ensure uniqueness
            category_id = f"{classification_system}:{category_value}"

            # Add category node if it doesn't exist yet
            if category_id not in unique_categories:
                category_nodes.append(
                    {
                        "id": category_id,
                        "name": category_value,
                        "system": classification_system,
                    }
                )
                unique_categories.add(category_id)

            # Add relationship between activity and category
            activity_category_edges.append(
                {
                    "source_id": activity_id,
                    "target_id": category_id,
                    "type": "IN_CATEGORY",
                    "system": classification_system,
                }
            )

            # Add to categories list for further processing if needed
            categories.append(category_value)

    isic_category = "Unknown"
    if "classifications" in act and act["classifications"]:
        # Look for ISIC classification specifically
        for classification_system, category_value in act["classifications"]:
            if "ISIC" in classification_system:
                # Extract just the description part after the colon
                if ":" in category_value:
                    isic_category = category_value.split(":", 1)[1].strip()
                break

    activity_nodes.append(
        {
            "id": activity_id,
            "name": sanitize_for_csv(name),
            "type": activity_type,
            "comment": sanitized_comment,
            "isic_category": isic_category,
        }
    )

    # Process location
    if location:
        if location not in unique_locations:
            location_nodes.append({"id": location, "name": location})
            unique_locations.add(location)

        # Add relationship between activity and location
        activity_location_edges.append(
            {"source_id": activity_id, "target_id": location, "type": "LOCATED_IN"}
        )

    # Process unit
    if unit:
        if unit not in unique_units:
            unit_nodes.append({"id": unit, "name": unit})
            unique_units.add(unit)

        # Add relationship between activity and unit
        activity_unit_edges.append(
            {"source_id": activity_id, "target_id": unit, "type": "MEASURED_IN"}
        )

    # Process exchanges (relationships between activities)
    for exc in act.exchanges():
        target_id = str(exc.input.key[1])
        exchange_type = exc.get("type", "unknown")

        # Check if this is a biosphere exchange
        if exc.input.key[0] == "biosphere3":
            # Process biosphere flow if we haven't seen it yet
            if target_id not in unique_biosphere_flows:
                try:
                    bio_flow = biosphere_db.get(exc.input.key[1])

                    flow_name = bio_flow.get("name", "Unknown")
                    flow_unit = bio_flow.get("unit", "Unknown")
                    flow_type = bio_flow.get("type", "emission")

                    # Add biosphere flow as an activity node with special type
                    activity_nodes.append(
                        {
                            "id": target_id,
                            "name": flow_name,
                            "type": flow_type,
                        }
                    )
                    unique_biosphere_flows.add(target_id)

                    # Add unit relationship if needed
                    if flow_unit and flow_unit not in unique_units:
                        unit_nodes.append({"id": flow_unit, "name": flow_unit})
                        unique_units.add(flow_unit)

                    if flow_unit:
                        activity_unit_edges.append(
                            {
                                "source_id": target_id,
                                "target_id": flow_unit,
                                "type": "MEASURED_IN",
                            }
                        )

                except Exception:
                    # If flow lookup fails, create minimal node
                    activity_nodes.append(
                        {
                            "id": target_id,
                            "name": f"Biosphere flow {target_id}",
                            "type": "emission",
                        }
                    )
                    unique_biosphere_flows.add(target_id)

        exchange_edges.append(
            {
                "source_id": activity_id,
                "target_id": target_id,
                "type": "SELF_EXCHANGES" if activity_id == target_id else "EXCHANGES",
                "exchange_type": exchange_type,
                "amount": exc.amount,
                "unit": unit,
            }
        )


# Calculate impact scores using MultiLCA with activity batching
print("\nCalculating LCIA scores using MultiLCA (all methods, batched activities)...")

# Use all methods
methods_for_calculation = all_methods
print(f"Using all {len(methods_for_calculation)} LCIA methods")

# Define batch size for activities to manage memory
ACTIVITY_BATCH_SIZE = 10  # Adjust based on system memory

# Create activity batches
activity_batches = []
activity_id_batches = []
for i in range(0, len(activities_for_lcia), ACTIVITY_BATCH_SIZE):
    end_idx = min(i + ACTIVITY_BATCH_SIZE, len(activities_for_lcia))
    activity_batches.append(activities_for_lcia[i:end_idx])
    activity_id_batches.append(activity_ids[i:end_idx])

print(
    f"Processing {len(activities_for_lcia)} activities in {len(activity_batches)} batches"
)

# Configure method selection (all methods)
method_config = {"impact_categories": methods_for_calculation}

# Set up timing and counters
start_time = time.time()
score_count = 0

# Process each activity batch
for batch_idx, (activity_batch, id_batch) in enumerate(
    zip(activity_batches, activity_id_batches)
):
    batch_start_time = time.time()
    print(
        f"Processing batch {batch_idx + 1}/{len(activity_batches)} with {len(activity_batch)} activities"
    )

    try:
        # Prepare functional units dictionary for this batch
        functional_units = {}
        for i, act in enumerate(activity_batch):
            # Create unique key for each activity
            key = f"act_{batch_idx}_{i}"
            functional_units[key] = {act.id: 1}

        # Get data objects for MultiLCA
        print("  Preparing MultiLCA data objects...")
        data_objs = bd.get_multilca_data_objs(
            functional_units=functional_units, method_config=method_config
        )

        # Create and calculate MultiLCA
        print("  Calculating MultiLCA results...")
        mlca = bc.MultiLCA(
            demands=functional_units, method_config=method_config, data_objs=data_objs
        )

        # Calculate results
        mlca.lci()
        mlca.lcia()
        mlca_scores = mlca.scores

        # Extract scores from results matrix
        # In MultiLCA, results is a matrix with dimensions [methods × activities]
        batch_scores = 0

        # Process results into relationships
        print("  Processing results...")
        for method_idx, method in enumerate(methods_for_calculation):
            # print(f"    Processing method {method_idx + 1}/{len(methods_for_calculation)}")
            method_id = method_tuple_to_id(method)

            for act_idx, activity_id in enumerate(id_batch):
                # Get score from results matrix
                method_key = methods_for_calculation[method_idx]
                activity_key = f"act_{batch_idx}_{act_idx}"
                # print(f"    Score is {mlca_scores}")
                score = float(mlca_scores.get((method_key, activity_key), 0.0))

                # Only store non-zero scores to keep database size manageable
                if abs(score) > 1e-10:  # Small threshold to filter numerical noise
                    activity_method_edges.append(
                        {
                            "source_id": activity_id,
                            "target_id": method_id,
                            "score": score,
                        }
                    )
                    score_count += 1
                    batch_scores += 1

        batch_time = time.time() - batch_start_time
        print(
            f"  Created {batch_scores} impact relationships in {batch_time:.1f} seconds"
        )

    except Exception as e:
        print(f"  Error in MultiLCA calculation for batch {batch_idx + 1}: {e}")
        print("  Skipping this batch and continuing with next batch")

    # Report progress
    elapsed = time.time() - start_time
    avg_time_per_batch = elapsed / (batch_idx + 1)
    remaining = avg_time_per_batch * (len(activity_batches) - (batch_idx + 1))

    print(f"  Total relationships so far: {score_count}")
    print(f"  Progress: {batch_idx + 1}/{len(activity_batches)} batches")
    print(f"  Elapsed: {elapsed:.1f}s, Est. remaining: {remaining:.1f}s")

# Final report
elapsed = time.time() - start_time
print(
    f"\nLCIA calculation complete. Created {score_count} impact relationships in {elapsed:.1f} seconds"
)

# Export method data
print("Saving method data...")
df_methods = pd.DataFrame(method_nodes)
df_methods.to_csv(
    "data/neo4j_import/methods.csv", index=False, quoting=csv.QUOTE_ALL, escapechar="\\"
)

# Export impact scores
if activity_method_edges:
    df_activity_method = pd.DataFrame(activity_method_edges)
    df_activity_method.to_csv(
        "data/neo4j_import/activity_method.csv",
        index=False,
        quoting=csv.QUOTE_ALL,
        escapechar="\\",
    )
    print(f"Exported {len(df_activity_method)} impact relationships")

print("\nCreating CSV files for Neo4j import...")

# Convert to DataFrames
df_activities = pd.DataFrame(activity_nodes)
df_categories = pd.DataFrame(category_nodes)
df_locations = pd.DataFrame(location_nodes)
df_units = pd.DataFrame(unit_nodes)

df_activity_category = pd.DataFrame(activity_category_edges)
df_activity_location = pd.DataFrame(activity_location_edges)
df_activity_unit = pd.DataFrame(activity_unit_edges)
df_exchanges = pd.DataFrame(exchange_edges)

# Save nodes
print("Saving node CSVs...")
df_activities.to_csv(
    "data/neo4j_import/activities.csv", index=False, quoting=csv.QUOTE_ALL, escapechar="\\"
)
df_categories.to_csv(
    "data/neo4j_import/categories.csv", index=False, quoting=csv.QUOTE_ALL, escapechar="\\"
)
df_locations.to_csv(
    "data/neo4j_import/locations.csv", index=False, quoting=csv.QUOTE_ALL, escapechar="\\"
)
df_units.to_csv(
    "data/neo4j_import/units.csv", index=False, quoting=csv.QUOTE_ALL, escapechar="\\"
)

# Save relationships
print("Saving relationship CSVs...")
df_activity_category.to_csv(
    "data/neo4j_import/activity_category.csv",
    index=False,
    quoting=csv.QUOTE_ALL,
    escapechar="\\",
)
df_activity_location.to_csv(
    "data/neo4j_import/activity_location.csv",
    index=False,
    quoting=csv.QUOTE_ALL,
    escapechar="\\",
)
df_activity_unit.to_csv(
    "data/neo4j_import/activity_unit.csv", index=False, quoting=csv.QUOTE_ALL, escapechar="\\"
)
df_exchanges.to_csv(
    "data/neo4j_import/exchanges.csv", index=False, quoting=csv.QUOTE_ALL, escapechar="\\"
)

print("\nExport complete!")

# Print summary statistics
print("\nSummary:")
print("Nodes:")
print(f"- Activities: {len(df_activities)}")
print(f"- Categories: {len(df_categories)}")
print(f"- Locations: {len(df_locations)}")
print(f"- Units: {len(df_units)}")
print(f"- Methods: {len(df_methods)}")
print("Relationships:")
print(f"- Activity-Category: {len(df_activity_category)}")
print(f"- Activity-Location: {len(df_activity_location)}")
print(f"- Activity-Unit: {len(df_activity_unit)}")
print(f"- Exchanges: {len(df_exchanges)}")
print(
    f"- Activity-Method: {len(df_activity_method) if 'df_activity_method' in locals() else 0}"
)

# Neo4j import instructions
print("\nNeo4j Import Instructions:")
print("""
To import this data into Neo4j, you can use the following Cypher queries:

1. Create constraints (for faster lookups and ensuring uniqueness):
CREATE CONSTRAINT activity_id IF NOT EXISTS FOR (a:Activity) REQUIRE a.id IS UNIQUE;
CREATE CONSTRAINT category_id IF NOT EXISTS FOR (c:Category) REQUIRE c.id IS UNIQUE;
CREATE CONSTRAINT location_id IF NOT EXISTS FOR (l:Location) REQUIRE l.id IS UNIQUE;
CREATE CONSTRAINT unit_id IF NOT EXISTS FOR (u:Unit) REQUIRE u.id IS UNIQUE;
CREATE CONSTRAINT method_id IF NOT EXISTS FOR (m:Method) REQUIRE m.id IS UNIQUE;

2. Import nodes:
// Activities
LOAD CSV WITH HEADERS FROM 'file:///activities.csv' AS row
CREATE (a:Activity {id: row.id, name: row.name, type: row.type, comment: row.comment});

// Categories
LOAD CSV WITH HEADERS FROM 'file:///categories.csv' AS row
CREATE (c:Category {id: row.id, name: row.name, system: row.system});

// Locations
LOAD CSV WITH HEADERS FROM 'file:///locations.csv' AS row
CREATE (l:Location {id: row.id, name: row.name});

// Units
LOAD CSV WITH HEADERS FROM 'file:///units.csv' AS row
CREATE (u:Unit {id: row.id, name: row.name});

// Methods
LOAD CSV WITH HEADERS FROM 'file:///methods.csv' AS row
CREATE (m:Method {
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
});

3. Import relationships:
// Activity-Category
LOAD CSV WITH HEADERS FROM 'file:///activity_category.csv' AS row
MATCH (a:Activity {id: row.source_id})
MATCH (c:Category {id: row.target_id})
CREATE (a)-[:IN_CATEGORY {system: row.system}]->(c);

// Activity-Location
LOAD CSV WITH HEADERS FROM 'file:///activity_location.csv' AS row
MATCH (a:Activity {id: row.source_id})
MATCH (l:Location {id: row.target_id})
CREATE (a)-[:LOCATED_IN]->(l);

// Activity-Unit
LOAD CSV WITH HEADERS FROM 'file:///activity_unit.csv' AS row
MATCH (a:Activity {id: row.source_id})
MATCH (u:Unit {id: row.target_id})
CREATE (a)-[:MEASURED_IN]->(u);

// Exchanges
LOAD CSV WITH HEADERS FROM 'file:///exchanges.csv' AS row
MATCH (a1:Activity {id: row.source_id})
MATCH (a2:Activity {id: row.target_id})
CREATE (a1)-[:EXCHANGES {
  type: row.exchange_type,
  amount: toFloat(row.amount),
  unit: row.unit
}]->(a2);

// Activity-Method (LCIA scores)
LOAD CSV WITH HEADERS FROM 'file:///activity_method.csv' AS row
MATCH (a:Activity {id: row.source_id})
MATCH (m:Method {id: row.target_id})
CREATE (a)-[:HAS_IMPACT {score: toFloat(row.score)}]->(m);
""")

import bw2data as bd
import bw2io as bi
import os
import logging
import sys
from dotenv import load_dotenv

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def create_db_from_ecoinvent_web(
    ecoinvent_db_name="ecoinvent_3.10_cutoff",
    ecoinvent_version="3.10",
    ecoinvent_system_model="cutoff",
    username="",
    password="",
):
    """
    Create a Brightway2 database from Ecoinvent web data.

    Parameters:
        ecoinvent_db_name (str): Name of the Ecoinvent database to create.
        ecoinvent_version (str): Version of Ecoinvent to import.
        ecoinvent_system_model (str): System model to use (cutoff, apos, consequential, EN15804).
        username (str): Ecoinvent web username.
        password (str): Ecoinvent web password.
    """

    logger.info("Starting database creation from Ecoinvent web data...")

    # 1. Setup project
    project_name = "ecoinvent_project"
    # 2. Delete existing project if it exists
    logger.debug(f"Deleting existing project '{project_name}' if it exists...")
    bd.projects.delete_project(project_name, delete_dir=True)
    # 3. Set current project
    logger.debug(f"Setting current project to '{project_name}'...")
    bd.projects.set_current(project_name)
    # 4. Import ecoinvent release
    logger.debug(f"Importing Ecoinvent release {ecoinvent_version}...")
    if ecoinvent_db_name in bd.databases:
        logger.debug(f"Database '{ecoinvent_db_name}' already exists.")
    else:
        bi.import_ecoinvent_release(
            version=ecoinvent_version,
            system_model=ecoinvent_system_model,
            username=username,
            password=password,
        )
        logger.debug(f"Database '{ecoinvent_db_name}' imported successfully.")


def create_db_from_files(force_rewrite=False, force_biosphere=False):
    print("Starting database creation from Ecoinvent files...")

    # Parse command line arguments
    if len(sys.argv) > 1:
        if "--force" in sys.argv:
            force_rewrite = True
            print("Force rewrite mode enabled - existing databases will be deleted")
        if "--force-biosphere" in sys.argv:
            force_biosphere = True
            print("Force Biosphere reinstall mode enabled")

    # 1. Setup project
    project_name = "ecoinvent_project"

    # List existing projects
    print("\nExisting projects:")
    for project in bd.projects:
        print(f"- {project}")

    # delete project and its dir if force is True
    if project_name in bd.projects and force_rewrite:
        print("Force mode: Deleting existing projects directory")
        bd.projects.delete_project(project_name, delete_dir=True)
        print("Existing projects directory deleted")

    # Set current project
    bd.projects.set_current(project_name)
    print(f"Current project set to {bd.projects.current}")

    # 2. Import biosphere data from remote project (Option B approach)
    print("\nChecking remote projects availability...")
    remote_projects = bi.remote.get_projects()
    print("Available remote projects:")
    for project in remote_projects:
        print(f"- {project}")

    # Install biosphere data from remote
    biosphere_project = "ecoinvent-3.10-biosphere"

    print(f"Databases available in current project '{project_name}':")
    for db in bd.databases:
        print(f" - {db}")

    # Delete biosphere if force_biosphere is True
    if "biosphere3" in bd.databases and force_biosphere:
        print("\nForce reinstall: Deleting existing biosphere database")
        del bd.databases["biosphere3"]
        print("Biosphere database deleted successfully")

    if "biosphere3" not in bd.databases or force_biosphere:
        print(f"\nInstalling biosphere data from {biosphere_project}...")
        bi.remote.install_project(
            biosphere_project, project_name, overwrite_existing=force_biosphere
        )
        print("Biosphere data installed successfully")
    else:
        print("\nBiosphere database already exists")

    # Verify biosphere installation
    print("\nAvailable databases after biosphere setup:")
    for db in bd.databases:
        print(f"- {db}")

    # 3. Import ecoinvent
    ecoinvent_db_name = "ecoinvent_3.10_cutoff"
    # ecoinvent_db_name = "ecoinvent_3.11_cutoff"
    ecoinvent_path = "data/ecoinvent_3.10_cutoff_lcia_ecoSpold02/datasets"
    # ecoinvent_path = "data/ecoinvent_v3.11_Brightway/ecoinvent_3.11_cutoff_ecoSpold02/datasets"

    # Verify path exists
    if not os.path.exists(ecoinvent_path):
        print(f"\nWARNING: Path {ecoinvent_path} not found. Checking alternatives...")
        data_dir = "data"
        dataset_paths = []

        if os.path.exists(data_dir):
            for root, dirs, files in os.walk(data_dir):
                if "datasets" in dirs:
                    dataset_path = os.path.join(root, "datasets")
                    dataset_paths.append(dataset_path)
                    print(f"Found datasets directory: {dataset_path}")

        if dataset_paths:
            ecoinvent_path = dataset_paths[0]
            print(f"Using alternative path: {ecoinvent_path}")
        else:
            print("No alternative paths found. Please check your ecoinvent data files.")
            return
    else:
        print(f"\nEcoinvent datasets path verified: {ecoinvent_path}")

    # Import ecoinvent data
    if ecoinvent_db_name in bd.databases and not force_rewrite:
        print(f"\nDatabase '{ecoinvent_db_name}' already exists")
        print("Use --force argument to force rewrite the database")
    else:
        # Delete existing database if force rewrite is enabled
        if ecoinvent_db_name in bd.databases and force_rewrite:
            print(f"Force rewrite: Deleting existing database '{ecoinvent_db_name}'")
            del bd.databases[ecoinvent_db_name]
            print(f"Database '{ecoinvent_db_name}' deleted successfully")

        print(f"\nImporting {ecoinvent_db_name} database...")

        # Create importer object - with use_mp=False to avoid multiprocessing error
        importer = bi.SingleOutputEcospold2Importer(
            dirpath=ecoinvent_path,
            db_name=ecoinvent_db_name,
            use_mp=False,
        )

        # Apply strategies to prepare data
        print("Applying strategies...")
        importer.add_unlinked_flows_to_biosphere_database()
        importer.apply_strategies()
        importer.statistics()
        importer.write_database(delete_existing=True)

    # Verify database exists
    print("\nVerifying database...")
    if ecoinvent_db_name in bd.databases:
        db = bd.Database(ecoinvent_db_name)
        count = len(db)
        print(f"Database '{ecoinvent_db_name}' exists with {count} activities")
        print("Import SUCCESSFUL!")
    else:
        print(f"Database '{ecoinvent_db_name}' does not exist - import failed")

    print("\nAvailable databases:", list(bd.databases))


# Add main guard to prevent multiprocessing issues
if __name__ == "__main__":
    try:
        # create_db_from_files(True, True)
        create_db_from_ecoinvent_web(
            ecoinvent_db_name="ecoinvent_3.11_cutoff",
            ecoinvent_version="3.11",
            ecoinvent_system_model="cutoff",
            username=os.getenv("ECOINVENT_USERNAME", ""),
            password=os.getenv("ECOINVENT_PASSWORD", ""),
        )
    except Exception as e:
        logger.exception(f"Unexpected error occurred: {e}")
        print(f"\nError: {e}")

import subprocess
import sys
import time
from pathlib import Path

# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = PROJECT_ROOT / "src" / "data"

# Define the pipeline execution order
PIPELINE_STEPS = [
    ("Inspect raw CSV files", "inspect_data.py"),
    ("Validate source schemas", "load_data.py"),
    ("Combine monthly files", "combine_data.py"),
    ("Inspect combined database", "inspect_database.py"),
    ("Analyze missing values", "missing_values.py"),
    ("Check duplicate records", "check_duplicates.py"),
    ("Validate timestamps", "validate_dates.py"),
    ("Clean dataset", "clean_data.py"),
    ("Export Parquet dataset", "export_data.py")
]


def run_pipeline():
    """Execute the complete data engineering pipeline."""

    start_time = time.perf_counter()

    print("=" * 60)
    print("NYC 311 - COMPLETE DATA PIPELINE")
    print("=" * 60)

    # Check that every required script exists
    for _, script_name in PIPELINE_STEPS:

        script_path = SCRIPT_DIR / script_name

        if not script_path.exists():
            raise FileNotFoundError(
                f"Required script missing: {script_name}"
            )

    # Execute each pipeline stage
    for step_number, (description, script_name) in enumerate(
        PIPELINE_STEPS, start=1
    ):

        print("\n" + "=" * 60, flush=True)

        print(
            f"STEP {step_number}/{len(PIPELINE_STEPS)}: "
            f"{description}",
            flush=True
        )

        print("=" * 60, flush=True)

        step_start = time.perf_counter()

        try:

            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_DIR / script_name)
                ],
                cwd=PROJECT_ROOT,
                check=True
            )

        except subprocess.CalledProcessError as error:

            print(
                f"\nPipeline failed at: {script_name}"
            )

            print(f"Exit code: {error.returncode}")

            raise

        elapsed = time.perf_counter() - step_start

        print(
            f"\nStep completed in {elapsed:.2f} seconds."
        )

    total_time = time.perf_counter() - start_time

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(
        f"Completed stages: "
        f"{len(PIPELINE_STEPS)}/{len(PIPELINE_STEPS)}"
    )

    print(f"Total execution time: {total_time:.2f} seconds")

    print(f"Total execution time: {total_time / 60:.2f} minutes")

    print(
        "\nOutput: data/processed/nyc_311_cleaned.parquet"
    )

    print("=" * 60)


if __name__ == "__main__":
    run_pipeline()

import os
import sys
import subprocess
from dagster import asset, Definitions

# Đảm bảo có thể import các module trong cùng thư mục
sys.path.append(os.path.dirname(__file__))
from ingestion import run_ingestion
from train import run_training

@asset
def raw_data():
    """Phase 1: Ingest Excel data into DuckDB raw layer."""
    run_ingestion()
    return "Data ingested successfully"

@asset(deps=[raw_data])
def dbt_models():
    """Phase 2: Run dbt to transform raw data to mart layer."""
    project_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dbt_project")
    
    # Running dbt pipeline
    result = subprocess.run(
        ["dbt", "run", "--profiles-dir", "."],
        cwd=project_dir,
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        raise Exception(f"dbt run failed!\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}")
        
    # Execution output is captured in result.stdout
    return "dbt models transformed successfully"

@asset(deps=[dbt_models])
def ml_model():
    """Phase 3: Train Machine Learning model and log to MLflow."""
    run_training()
    return "Model trained successfully"

defs = Definitions(
    assets=[raw_data, dbt_models, ml_model],
)

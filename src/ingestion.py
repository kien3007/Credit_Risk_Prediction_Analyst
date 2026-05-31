import pandas as pd
import duckdb
import os

def run_ingestion():
    # Start Data Ingestion Phase
    
    # 1. Read Raw Data
    dataset_path = "dataset/Credit_Risk_Dataset.xlsx"
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Cannot find dataset at {dataset_path}. Vui lòng kiểm tra lại đường dẫn.")
        
    # Reading dataset
    df = pd.read_excel(dataset_path)
    # Data loaded

    # 2. Basic Data Cleaning
    # Handling missing values
    if 'person_emp_length' in df.columns:
        median_emp = df['person_emp_length'].median()
        df['person_emp_length'] = df['person_emp_length'].fillna(median_emp)
        
    if 'loan_int_rate' in df.columns:
        median_int = df['loan_int_rate'].median()
        df['loan_int_rate'] = df['loan_int_rate'].fillna(median_int)

    # 3. Store to DuckDB
    os.makedirs('data', exist_ok=True)
    db_path = "data/credit_risk.duckdb"
    
    # Saving to database
    conn = duckdb.connect(db_path)
    
    # Tạo schema raw và lưu dữ liệu vào bảng
    conn.execute("CREATE SCHEMA IF NOT EXISTS raw")
    conn.execute("CREATE OR REPLACE TABLE raw.credit_risk_data AS SELECT * FROM df")
    
    # Verify lại dữ liệu trong DuckDB
    count = conn.execute("SELECT COUNT(*) FROM raw.credit_risk_data").fetchone()[0]
    # Verification done
    conn.close()

if __name__ == "__main__":
    run_ingestion()

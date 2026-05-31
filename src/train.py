import os
import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, precision_score, recall_score
from imblearn.over_sampling import SMOTE
import mlflow
import mlflow.sklearn
import joblib
import warnings
warnings.filterwarnings('ignore')

def run_training():
    # Start ML Training Phase
    
    # 1. Load data from DuckDB (Mart Layer)
    db_path = "data/credit_risk.duckdb"
    # Connect to DuckDB
    conn = duckdb.connect(db_path)
    
    try:
        # Lấy dữ liệu từ bảng mart đã được dbt xử lý
        df = conn.execute("SELECT * FROM main.mart_credit_risk").df()
        # Data loaded
    except Exception as e:
        # Error reading data
        raise e
    finally:
        conn.close()

    # 2. Data Preprocessing
    target_col = 'loan_status'
    
    df = df.dropna(subset=[target_col])
    
    # Tách X và y
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Mã hóa One-Hot Encoding cho các biến phân loại
    # Encode categorical features
    cat_cols = X.select_dtypes(include=['object', 'string']).columns
    X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    
    # Fill remaining missing values with 0
    X_encoded = X_encoded.fillna(0)

    # 3. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42, stratify=y
    )
    # Train-Test Split done

    # 4. Handle Imbalanced Data with SMOTE
    # Apply SMOTE
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    # SMOTE applied

    # 5. MLflow Tracking & Model Training
    # Gửi log trực tiếp đến MLflow Server container qua HTTP thay vì ghi file SQLite
    mlflow.set_tracking_uri("http://mlflow:5000")
    mlflow.set_experiment("Credit_Risk_Prediction")
    
    with mlflow.start_run():
        n_estimators = 100
        max_depth = 10
        
        # Log parameters
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("use_smote", True)
        
        # Train Random Forest
        clf = RandomForestClassifier(
            n_estimators=n_estimators, 
            max_depth=max_depth, 
            random_state=42,
            n_jobs=-1
        )
        clf.fit(X_train_resampled, y_train_resampled)
        
        # Predict on Test set
        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)[:, 1]
        
        # Evaluation
        roc_auc = roc_auc_score(y_test, y_proba)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        
        # Evaluate model
        
        # Log metrics to MLflow
        mlflow.log_metric("roc_auc", roc_auc)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        
        # Save model and feature names
        os.makedirs("models", exist_ok=True)
        joblib.dump(X_encoded.columns.tolist(), "models/model_features.pkl")
        
        # Log model to MLflow (as 'random_forest_model' artifact)
        mlflow.sklearn.log_model(clf, "random_forest_model")
        
        # Model logged

if __name__ == "__main__":
    run_training()

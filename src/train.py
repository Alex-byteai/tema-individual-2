"""
Main training script for Customer Churn Prediction with MLflow
Demonstrates MLflow Tracking with multiple models
"""

import os
import sys
import argparse
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import (
    load_and_preprocess_data, 
    calculate_metrics, 
    print_metrics,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_curve,
    create_artifacts_dir
)


def train_model(model, model_name, X_train, X_test, y_train, y_test, feature_names):
    """
    Train a model and log everything to MLflow.
    
    Args:
        model: Scikit-learn compatible model
        model_name: Name for the MLflow run
        X_train, X_test, y_train, y_test: Train/test data
        feature_names: List of feature names
        
    Returns:
        run_id: MLflow run ID
    """
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    
    with mlflow.start_run(run_name=model_name) as run:
        # Log model parameters
        params = model.get_params()
        mlflow.log_params(params)
        
        # Train model
        print("Training model...")
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Get prediction probabilities if available
        y_pred_proba = None
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Log metrics to MLflow
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)
        
        # Print metrics
        print_metrics(metrics, model_name)
        
        # Create artifacts directory
        artifacts_dir = create_artifacts_dir()
        
        # Plot and log confusion matrix
        cm_path = os.path.join(artifacts_dir, f"{model_name}_confusion_matrix.png")
        plot_confusion_matrix(y_test, y_pred, save_path=cm_path)
        mlflow.log_artifact(cm_path)
        
        # Plot and log feature importance (if available)
        if hasattr(model, 'feature_importances_'):
            fi_path = os.path.join(artifacts_dir, f"{model_name}_feature_importance.png")
            plot_feature_importance(model, feature_names, save_path=fi_path)
            mlflow.log_artifact(fi_path)
        
        # Plot and log ROC curve (if probabilities available)
        if y_pred_proba is not None:
            roc_path = os.path.join(artifacts_dir, f"{model_name}_roc_curve.png")
            plot_roc_curve(y_test, y_pred_proba, save_path=roc_path)
            mlflow.log_artifact(roc_path)
        
        # Log model
        mlflow.sklearn.log_model(
            model, 
            "model",
            registered_model_name=None  # We'll register the best model later
        )
        
        # Log additional info as tags
        mlflow.set_tag("model_type", type(model).__name__)
        mlflow.set_tag("dataset", "telco_churn")
        
        print(f"Run ID: {run.info.run_id}")
        print(f"Model logged to MLflow successfully!")
        
        return run.info.run_id


def main(data_path, experiment_name="customer_churn_prediction"):
    """
    Main function to train multiple models and compare them.
    
    Args:
        data_path: Path to the dataset
        experiment_name: Name of the MLflow experiment
    """
    # Set MLflow experiment
    mlflow.set_experiment(experiment_name)
    
    print("="*60)
    print("MLflow Customer Churn Prediction Demo")
    print("="*60)
    print(f"Experiment: {experiment_name}")
    print(f"Tracking URI: {mlflow.get_tracking_uri()}")
    
    # Load and preprocess data
    X_train, X_test, y_train, y_test, feature_names, scaler, label_encoders = \
        load_and_preprocess_data(data_path)
    
    # Define models to train
    models = {
        "Logistic_Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
            solver='lbfgs'
        ),
        "Decision_Tree": DecisionTreeClassifier(
            max_depth=10,
            min_samples_split=20,
            random_state=42
        ),
        "Random_Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=10,
            random_state=42,
            n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            eval_metric='logloss'
        )
    }
    
    # Train all models
    run_ids = {}
    for model_name, model in models.items():
        run_id = train_model(
            model, 
            model_name, 
            X_train, 
            X_test, 
            y_train, 
            y_test, 
            feature_names
        )
        run_ids[model_name] = run_id
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print("\nAll models have been trained and logged to MLflow.")
    print(f"\nTo view results, run:")
    print(f"  mlflow ui")
    print(f"\nThen navigate to: http://localhost:5000")
    print("\nRun IDs:")
    for model_name, run_id in run_ids.items():
        print(f"  {model_name}: {run_id}")
    
    return run_ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train customer churn prediction models")
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/telco_churn.csv",
        help="Path to the dataset CSV file"
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="customer_churn_prediction",
        help="Name of the MLflow experiment"
    )
    
    args = parser.parse_args()
    
    # Check if data file exists
    if not os.path.exists(args.data_path):
        print(f"Error: Data file not found at {args.data_path}")
        print("Please run: python data/download_data.py")
        sys.exit(1)
    
    main(args.data_path, args.experiment_name)

"""
Model Evaluation Script with MLflow Model Registry
Demonstrates loading models from MLflow and evaluating them
"""

import os
import sys
import argparse
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import (
    load_and_preprocess_data,
    calculate_metrics,
    print_metrics
)


def evaluate_run(run_id, X_test, y_test):
    """
    Evaluate a specific MLflow run.
    
    Args:
        run_id: MLflow run ID
        X_test, y_test: Test data
        
    Returns:
        metrics: Dictionary of evaluation metrics
    """
    print(f"\nEvaluating run: {run_id}")
    
    # Load model from run
    model_uri = f"runs:/{run_id}/model"
    model = mlflow.sklearn.load_model(model_uri)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Get probabilities if available
    y_pred_proba = None
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred, y_pred_proba)
    
    return metrics


def compare_runs(run_ids, X_test, y_test):
    """
    Compare multiple MLflow runs.
    
    Args:
        run_ids: List of MLflow run IDs
        X_test, y_test: Test data
    """
    print("\n" + "="*60)
    print("Comparing Multiple Runs")
    print("="*60)
    
    client = MlflowClient()
    results = []
    
    for run_id in run_ids:
        # Get run info
        run = client.get_run(run_id)
        run_name = run.data.tags.get('mlflow.runName', 'Unknown')
        
        # Evaluate
        metrics = evaluate_run(run_id, X_test, y_test)
        
        results.append({
            'run_id': run_id,
            'run_name': run_name,
            'metrics': metrics
        })
    
    # Print comparison table
    print(f"\n{'Run Name':<30} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("="*80)
    
    for result in results:
        metrics = result['metrics']
        print(f"{result['run_name']:<30} "
              f"{metrics['accuracy']:<12.4f} "
              f"{metrics['precision']:<12.4f} "
              f"{metrics['recall']:<12.4f} "
              f"{metrics['f1_score']:<12.4f}")
    
    # Find best model
    best_result = max(results, key=lambda x: x['metrics']['f1_score'])
    print("\n" + "="*80)
    print(f"Best Model: {best_result['run_name']}")
    print(f"Best F1-Score: {best_result['metrics']['f1_score']:.4f}")
    print(f"Run ID: {best_result['run_id']}")
    
    return best_result


def register_model(run_id, model_name="customer_churn_predictor"):
    """
    Register a model to MLflow Model Registry.
    
    Args:
        run_id: MLflow run ID
        model_name: Name for the registered model
        
    Returns:
        model_version: Registered model version
    """
    print("\n" + "="*60)
    print("Registering Model to MLflow Model Registry")
    print("="*60)
    
    model_uri = f"runs:/{run_id}/model"
    
    # Register model
    model_details = mlflow.register_model(model_uri, model_name)
    
    print(f"Model registered successfully!")
    print(f"Name: {model_details.name}")
    print(f"Version: {model_details.version}")
    
    return model_details


def transition_model_stage(model_name, version, stage):
    """
    Transition a model to a different stage.
    
    Args:
        model_name: Name of the registered model
        version: Model version
        stage: Target stage ('Staging', 'Production', 'Archived')
    """
    print(f"\nTransitioning model to {stage}...")
    
    client = MlflowClient()
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage,
        archive_existing_versions=False
    )
    
    print(f"Model {model_name} version {version} transitioned to {stage}")


def add_model_description(model_name, version, description):
    """
    Add description to a model version.
    
    Args:
        model_name: Name of the registered model
        version: Model version
        description: Description text
    """
    client = MlflowClient()
    client.update_model_version(
        name=model_name,
        version=version,
        description=description
    )
    
    print(f"Description added to model {model_name} version {version}")


def load_and_evaluate_registered_model(model_name, stage, X_test, y_test):
    """
    Load and evaluate a model from the registry.
    
    Args:
        model_name: Name of the registered model
        stage: Model stage ('Staging', 'Production', etc.)
        X_test, y_test: Test data
        
    Returns:
        metrics: Evaluation metrics
    """
    print(f"\nLoading model: {model_name} ({stage})")
    
    model_uri = f"models:/{model_name}/{stage}"
    model = mlflow.pyfunc.load_model(model_uri)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics (simplified for pyfunc)
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred)
    }
    
    print_metrics(metrics, f"{model_name} ({stage})")
    
    return metrics


def main(data_path, run_ids=None, register_best=False, model_name="customer_churn_predictor"):
    """
    Main evaluation function.
    
    Args:
        data_path: Path to the dataset
        run_ids: List of run IDs to compare
        register_best: Whether to register the best model
        model_name: Name for model registration
    """
    print("="*60)
    print("MLflow Model Evaluation and Registry Demo")
    print("="*60)
    
    # Load data
    X_train, X_test, y_train, y_test, feature_names, scaler, label_encoders = \
        load_and_preprocess_data(data_path)
    
    if run_ids:
        # Compare specified runs
        best_result = compare_runs(run_ids, X_test, y_test)
        
        if register_best:
            # Register best model
            model_details = register_model(best_result['run_id'], model_name)
            
            # Add description
            description = (
                f"Best performing model from comparison. "
                f"F1-Score: {best_result['metrics']['f1_score']:.4f}, "
                f"Accuracy: {best_result['metrics']['accuracy']:.4f}"
            )
            add_model_description(model_name, model_details.version, description)
            
            # Transition to Staging
            transition_model_stage(model_name, model_details.version, "Staging")
            
            print("\n" + "="*60)
            print("Model registered and transitioned to Staging!")
            print("="*60)
            print(f"\nTo promote to Production, run:")
            print(f"  python src/evaluate.py --promote-to-production --model-name {model_name} --version {model_details.version}")
    else:
        print("\nNo run IDs provided. Please specify run IDs to compare.")
        print("Example: python src/evaluate.py --run-ids run_id1 run_id2 run_id3")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate and register models")
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/telco_churn.csv",
        help="Path to the dataset CSV file"
    )
    parser.add_argument(
        "--run-ids",
        nargs='+',
        help="List of run IDs to compare"
    )
    parser.add_argument(
        "--register-best",
        action='store_true',
        help="Register the best model to Model Registry"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="customer_churn_predictor",
        help="Name for the registered model"
    )
    parser.add_argument(
        "--promote-to-production",
        action='store_true',
        help="Promote a model version to Production"
    )
    parser.add_argument(
        "--version",
        type=int,
        help="Model version to promote"
    )
    
    args = parser.parse_args()
    
    # Check if data file exists
    if not os.path.exists(args.data_path):
        print(f"Error: Data file not found at {args.data_path}")
        print("Please run: python data/download_data.py")
        sys.exit(1)
    
    if args.promote_to_production and args.version:
        # Promote model to production
        transition_model_stage(args.model_name, args.version, "Production")
        print(f"\nModel {args.model_name} version {args.version} promoted to Production!")
    else:
        main(args.data_path, args.run_ids, args.register_best, args.model_name)

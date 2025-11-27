"""
Hyperparameter Tuning Script with MLflow Tracking
Demonstrates systematic hyperparameter optimization with full tracking
"""

import os
import sys
import argparse
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import f1_score, make_scorer
import numpy as np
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


def hyperparameter_tuning_grid_search(X_train, X_test, y_train, y_test, feature_names):
    """
    Perform grid search hyperparameter tuning with MLflow tracking.
    
    Args:
        X_train, X_test, y_train, y_test: Train/test data
        feature_names: List of feature names
        
    Returns:
        best_run_id: MLflow run ID of the best model
    """
    print("\n" + "="*60)
    print("Grid Search Hyperparameter Tuning")
    print("="*60)
    
    # Define parameter grid
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 15],
        'min_samples_split': [5, 10, 20],
        'min_samples_leaf': [2, 4, 8]
    }
    
    print(f"Parameter grid:")
    for param, values in param_grid.items():
        print(f"  {param}: {values}")
    
    total_combinations = np.prod([len(v) for v in param_grid.values()])
    print(f"\nTotal combinations: {total_combinations}")
    
    # Track each parameter combination
    best_f1 = 0
    best_run_id = None
    combination_num = 0
    
    # Generate all combinations manually for better tracking
    from itertools import product
    
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    
    for combination in product(*param_values):
        combination_num += 1
        params = dict(zip(param_names, combination))
        
        print(f"\n[{combination_num}/{total_combinations}] Testing: {params}")
        
        with mlflow.start_run(run_name=f"GridSearch_{combination_num}"):
            # Create and train model
            model = RandomForestClassifier(**params, random_state=42, n_jobs=-1)
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            metrics = calculate_metrics(y_test, y_pred, y_pred_proba)
            
            # Log parameters and metrics
            mlflow.log_params(params)
            for metric_name, metric_value in metrics.items():
                mlflow.log_metric(metric_name, metric_value)
            
            # Log additional metadata
            mlflow.set_tag("tuning_method", "grid_search")
            mlflow.set_tag("combination_number", combination_num)
            
            print(f"  F1-Score: {metrics['f1_score']:.4f}")
            
            # Track best model
            if metrics['f1_score'] > best_f1:
                best_f1 = metrics['f1_score']
                best_run_id = mlflow.active_run().info.run_id
                best_params = params.copy()
    
    print(f"\n{'='*60}")
    print("Grid Search Complete!")
    print(f"{'='*60}")
    print(f"Best F1-Score: {best_f1:.4f}")
    print(f"Best Parameters: {best_params}")
    print(f"Best Run ID: {best_run_id}")
    
    return best_run_id, best_params


def hyperparameter_tuning_random_search(X_train, X_test, y_train, y_test, feature_names, n_iter=20):
    """
    Perform random search hyperparameter tuning with MLflow tracking.
    
    Args:
        X_train, X_test, y_train, y_test: Train/test data
        feature_names: List of feature names
        n_iter: Number of random combinations to try
        
    Returns:
        best_run_id: MLflow run ID of the best model
    """
    print("\n" + "="*60)
    print("Random Search Hyperparameter Tuning")
    print("="*60)
    
    # Define parameter distributions
    param_distributions = {
        'n_estimators': [50, 100, 150, 200, 250],
        'max_depth': [5, 10, 15, 20, None],
        'min_samples_split': [2, 5, 10, 15, 20],
        'min_samples_leaf': [1, 2, 4, 8, 12],
        'max_features': ['sqrt', 'log2', None]
    }
    
    print(f"Parameter distributions:")
    for param, values in param_distributions.items():
        print(f"  {param}: {values}")
    print(f"\nNumber of iterations: {n_iter}")
    
    # Perform random search
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    
    random_search = RandomizedSearchCV(
        rf,
        param_distributions,
        n_iter=n_iter,
        cv=5,
        scoring='f1',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    print("\nPerforming random search...")
    random_search.fit(X_train, y_train)
    
    # Log all results
    print("\nLogging results to MLflow...")
    best_f1 = 0
    best_run_id = None
    
    for i, (params, mean_score) in enumerate(zip(
        random_search.cv_results_['params'],
        random_search.cv_results_['mean_test_score']
    )):
        with mlflow.start_run(run_name=f"RandomSearch_{i+1}"):
            # Train model with these parameters
            model = RandomForestClassifier(**params, random_state=42, n_jobs=-1)
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            metrics = calculate_metrics(y_test, y_pred, y_pred_proba)
            
            # Log parameters and metrics
            mlflow.log_params(params)
            mlflow.log_metric("cv_f1_score", mean_score)
            for metric_name, metric_value in metrics.items():
                mlflow.log_metric(metric_name, metric_value)
            
            # Log metadata
            mlflow.set_tag("tuning_method", "random_search")
            mlflow.set_tag("iteration", i+1)
            
            # Track best model
            if metrics['f1_score'] > best_f1:
                best_f1 = metrics['f1_score']
                best_run_id = mlflow.active_run().info.run_id
                best_params = params.copy()
    
    print(f"\n{'='*60}")
    print("Random Search Complete!")
    print(f"{'='*60}")
    print(f"Best F1-Score: {best_f1:.4f}")
    print(f"Best Parameters: {best_params}")
    print(f"Best Run ID: {best_run_id}")
    
    return best_run_id, best_params


def train_and_log_best_model(best_params, X_train, X_test, y_train, y_test, feature_names):
    """
    Train the best model with full logging and artifacts.
    
    Args:
        best_params: Best hyperparameters found
        X_train, X_test, y_train, y_test: Train/test data
        feature_names: List of feature names
        
    Returns:
        run_id: MLflow run ID
    """
    print("\n" + "="*60)
    print("Training Best Model with Full Logging")
    print("="*60)
    
    with mlflow.start_run(run_name="Best_Tuned_Model") as run:
        # Train model
        model = RandomForestClassifier(**best_params, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Log parameters and metrics
        mlflow.log_params(best_params)
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)
        
        # Print metrics
        print_metrics(metrics, "Best Tuned Model")
        
        # Create artifacts
        artifacts_dir = create_artifacts_dir()
        
        # Confusion matrix
        cm_path = os.path.join(artifacts_dir, "best_model_confusion_matrix.png")
        plot_confusion_matrix(y_test, y_pred, save_path=cm_path)
        mlflow.log_artifact(cm_path)
        
        # Feature importance
        fi_path = os.path.join(artifacts_dir, "best_model_feature_importance.png")
        plot_feature_importance(model, feature_names, save_path=fi_path)
        mlflow.log_artifact(fi_path)
        
        # ROC curve
        roc_path = os.path.join(artifacts_dir, "best_model_roc_curve.png")
        plot_roc_curve(y_test, y_pred_proba, save_path=roc_path)
        mlflow.log_artifact(roc_path)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        # Set tags
        mlflow.set_tag("model_type", "RandomForestClassifier")
        mlflow.set_tag("tuning_status", "best_model")
        mlflow.set_tag("dataset", "telco_churn")
        
        print(f"\nBest model logged successfully!")
        print(f"Run ID: {run.info.run_id}")
        
        return run.info.run_id


def main(data_path, experiment_name="customer_churn_hyperparameter_tuning", method="grid"):
    """
    Main function for hyperparameter tuning.
    
    Args:
        data_path: Path to the dataset
        experiment_name: Name of the MLflow experiment
        method: Tuning method ('grid' or 'random')
    """
    # Set MLflow experiment
    mlflow.set_experiment(experiment_name)
    
    print("="*60)
    print("MLflow Hyperparameter Tuning Demo")
    print("="*60)
    print(f"Experiment: {experiment_name}")
    print(f"Method: {method}")
    print(f"Tracking URI: {mlflow.get_tracking_uri()}")
    
    # Load data
    X_train, X_test, y_train, y_test, feature_names, scaler, label_encoders = \
        load_and_preprocess_data(data_path)
    
    # Perform hyperparameter tuning
    if method == "grid":
        best_run_id, best_params = hyperparameter_tuning_grid_search(
            X_train, X_test, y_train, y_test, feature_names
        )
    elif method == "random":
        best_run_id, best_params = hyperparameter_tuning_random_search(
            X_train, X_test, y_train, y_test, feature_names, n_iter=20
        )
    else:
        raise ValueError(f"Unknown method: {method}. Use 'grid' or 'random'")
    
    # Train best model with full logging
    final_run_id = train_and_log_best_model(
        best_params, X_train, X_test, y_train, y_test, feature_names
    )
    
    print("\n" + "="*60)
    print("Hyperparameter Tuning Complete!")
    print("="*60)
    print(f"\nBest Model Run ID: {final_run_id}")
    print(f"\nTo view results, run:")
    print(f"  mlflow ui")
    print(f"\nThen navigate to: http://localhost:5000")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hyperparameter tuning for churn prediction")
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/telco_churn.csv",
        help="Path to the dataset CSV file"
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="customer_churn_hyperparameter_tuning",
        help="Name of the MLflow experiment"
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["grid", "random"],
        default="random",
        help="Tuning method: 'grid' or 'random'"
    )
    
    args = parser.parse_args()
    
    # Check if data file exists
    if not os.path.exists(args.data_path):
        print(f"Error: Data file not found at {args.data_path}")
        print("Please run: python data/download_data.py")
        sys.exit(1)
    
    main(args.data_path, args.experiment_name, args.method)

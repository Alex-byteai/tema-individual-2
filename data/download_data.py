"""
Data Download Script for Customer Churn Demo
Downloads and prepares the Telco Customer Churn dataset
"""

import pandas as pd
import os

def download_data():
    """
    Downloads the Telco Customer Churn dataset.
    For this demo, we'll create a synthetic dataset similar to the Telco dataset.
    In a real scenario, you would download from Kaggle or another source.
    """
    
    print("Generating synthetic customer churn dataset...")
    
    # Set random seed for reproducibility
    import numpy as np
    np.random.seed(42)
    
    # Number of samples
    n_samples = 7043
    
    # Generate synthetic data
    data = {
        'customerID': [f'CUST{i:04d}' for i in range(n_samples)],
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.84, 0.16]),
        'Partner': np.random.choice(['Yes', 'No'], n_samples, p=[0.52, 0.48]),
        'Dependents': np.random.choice(['Yes', 'No'], n_samples, p=[0.30, 0.70]),
        'tenure': np.random.randint(0, 73, n_samples),
        'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.90, 0.10]),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples, p=[0.42, 0.48, 0.10]),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.34, 0.44, 0.22]),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.29, 0.49, 0.22]),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.34, 0.44, 0.22]),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.34, 0.44, 0.22]),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.29, 0.49, 0.22]),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.38, 0.40, 0.22]),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.39, 0.39, 0.22]),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.55, 0.21, 0.24]),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples, p=[0.59, 0.41]),
        'PaymentMethod': np.random.choice([
            'Electronic check', 
            'Mailed check', 
            'Bank transfer (automatic)', 
            'Credit card (automatic)'
        ], n_samples, p=[0.34, 0.23, 0.22, 0.21]),
        'MonthlyCharges': np.random.uniform(18.25, 118.75, n_samples),
        'TotalCharges': np.random.uniform(18.8, 8684.8, n_samples),
    }
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Generate churn based on some logical rules to make it realistic
    # Higher churn probability for: short tenure, month-to-month contract, high charges
    churn_prob = np.zeros(n_samples)
    
    # Tenure effect (shorter tenure = higher churn)
    churn_prob += (73 - df['tenure']) / 73 * 0.3
    
    # Contract effect
    contract_effect = df['Contract'].map({
        'Month-to-month': 0.4,
        'One year': 0.15,
        'Two year': 0.05
    })
    churn_prob += contract_effect
    
    # Monthly charges effect (higher charges = higher churn)
    churn_prob += (df['MonthlyCharges'] - df['MonthlyCharges'].min()) / \
                   (df['MonthlyCharges'].max() - df['MonthlyCharges'].min()) * 0.2
    
    # Add some randomness
    churn_prob += np.random.uniform(-0.1, 0.1, n_samples)
    
    # Clip to [0, 1] and generate binary churn
    churn_prob = np.clip(churn_prob, 0, 1)
    df['Churn'] = (np.random.random(n_samples) < churn_prob).astype(int)
    df['Churn'] = df['Churn'].map({0: 'No', 1: 'Yes'})
    
    # Save to CSV
    output_path = os.path.join(os.path.dirname(__file__), 'telco_churn.csv')
    df.to_csv(output_path, index=False)
    
    print(f"Dataset saved to: {output_path}")
    print(f"Total samples: {len(df)}")
    print(f"Churn distribution:\n{df['Churn'].value_counts()}")
    print(f"Churn rate: {(df['Churn'] == 'Yes').sum() / len(df) * 100:.2f}%")
    
    return output_path

if __name__ == "__main__":
    download_data()

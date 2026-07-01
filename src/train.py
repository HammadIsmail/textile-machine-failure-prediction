import os
import argparse
import pickle
import numpy as np
import pandas as pd
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, precision_recall_curve

from src.visualization import (
    plot_confusion_matrix, plot_roc_curve, plot_precision_recall,
    plot_threshold_analysis, plot_feature_importance
)

warnings.filterwarnings('ignore')

def find_optimal_threshold(y_true, y_proba, target_recall=0.80):
    """Find threshold that achieves target recall"""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    idx = np.argmin(np.abs(recall - target_recall))
    optimal_threshold = thresholds[idx] if idx < len(thresholds) else 0.5
    
    print(f"\n{'='*60}")
    print(f"Threshold Optimization (Target Recall: {target_recall:.0%})")
    print(f"{'='*60}")
    print(f"Optimal Threshold: {optimal_threshold:.3f}")
    print(f"Achieved Recall: {recall[idx]:.3f}")
    print(f"Achieved Precision: {precision[idx]:.3f}")
    
    return optimal_threshold

def train_and_evaluate(data_path, models_dir, reports_dir, use_tuning=False):
    print("Loading dataset...")
    df = pd.read_csv(data_path)
    
    le = LabelEncoder()
    df['Machine_Type_Encoded'] = le.fit_transform(df['Machine_Type'])
    
    feature_columns = [
        'Temperature', 'Vibration', 'RPM', 'Power_Consumption',
        'Operating_Hours', 'Motor_Current', 'Bearing_Temperature',
        'Noise_Level', 'Yarn_Tension'
    ]
    
    print(f"\nUsing {len(feature_columns)} features (removed Machine_Type_Encoded)")
    X = df[feature_columns]
    y = df['Failure']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    if use_tuning:
        print("\n" + "="*60)
        print("Hyperparameter Tuning (Quick Version - 2-3 minutes)")
        print("="*60)
        param_grid = {
            'n_estimators': [150, 200],
            'learning_rate': [0.1, 0.15],
            'max_depth': [4, 5],
            'min_samples_split': [5, 10],
        }
        grid_search = GridSearchCV(
            GradientBoostingClassifier(random_state=42, subsample=0.8, min_samples_leaf=2),
            param_grid, cv=3, scoring='f1', n_jobs=-1, verbose=2
        )
        grid_search.fit(X_train_scaled, y_train)
        print(f"\n✅ Tuning Complete!")
        print(f"Best Parameters: {grid_search.best_params_}")
        best_model = grid_search.best_estimator_
    else:
        print("\nUsing pre-optimized parameters (no tuning)...")
        best_model = GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.1, max_depth=5,
            min_samples_split=5, min_samples_leaf=2, subsample=0.8, random_state=42
        )
        best_model.fit(X_train_scaled, y_train)
        
    print("\n" + "="*60)
    print("Tuned Model Performance")
    print("="*60)
    
    y_pred = best_model.predict(X_test_scaled)
    y_proba = best_model.predict_proba(X_test_scaled)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print("\nClassification Report (Default Threshold 0.5):")
    print(classification_report(y_test, y_pred, target_names=['Healthy', 'Failing']))
    
    optimal_threshold = find_optimal_threshold(y_test, y_proba, target_recall=0.80)
    y_pred_optimized = (y_proba >= optimal_threshold).astype(int)
    
    print("\nOptimized Model Performance (with adjusted threshold):")
    print(classification_report(y_test, y_pred_optimized, target_names=['Healthy', 'Failing']))
    
    # Generate Plots
    print("\n" + "="*60)
    print("Generating Visual Reports")
    print("="*60)
    os.makedirs(reports_dir, exist_ok=True)
    plot_confusion_matrix(y_test, y_pred, 'Confusion Matrix (Threshold 0.5)', os.path.join(reports_dir, 'confusion_matrix_default.png'))
    plot_confusion_matrix(y_test, y_pred_optimized, f'Confusion Matrix (Threshold {optimal_threshold:.3f})', os.path.join(reports_dir, 'confusion_matrix_optimized.png'))
    plot_roc_curve(y_test, y_proba, os.path.join(reports_dir, 'roc_curve.png'))
    plot_precision_recall(y_test, y_proba, os.path.join(reports_dir, 'precision_recall_curve.png'))
    plot_threshold_analysis(y_test, y_proba, os.path.join(reports_dir, 'threshold_analysis.png'))
    plot_feature_importance(best_model, feature_columns, os.path.join(reports_dir, 'feature_importance.png'))
    
    # Save artifacts
    print("\n" + "="*60)
    print("Saving Model Artifacts")
    print("="*60)
    os.makedirs(models_dir, exist_ok=True)
    with open(os.path.join(models_dir, 'gradient_boosting_model.pkl'), 'wb') as f:
        pickle.dump(best_model, f)
    with open(os.path.join(models_dir, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
    with open(os.path.join(models_dir, 'label_encoder.pkl'), 'wb') as f:
        pickle.dump(le, f)
    with open(os.path.join(models_dir, 'optimal_threshold.pkl'), 'wb') as f:
        pickle.dump(optimal_threshold, f)
    with open(os.path.join(models_dir, 'feature_columns.pkl'), 'wb') as f:
        pickle.dump(feature_columns, f)
        
    print("✅ Model, Scaler, and config saved to models/ directory.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Textile Machine Failure Prediction Model")
    parser.add_argument('--data', type=str, default='data/textile_machine_data.csv', help='Path to dataset')
    parser.add_argument('--models-dir', type=str, default='models', help='Directory to save models')
    parser.add_argument('--reports-dir', type=str, default='reports', help='Directory to save report graphs')
    parser.add_argument('--tune', action='store_true', help='Perform GridSearchCV hyperparameter tuning')
    args = parser.parse_args()
    
    train_and_evaluate(args.data, args.models_dir, args.reports_dir, use_tuning=args.tune)

# src/baseline_study.py
import os

# --- SILENCE TENSORFLOW WARNINGS ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0=All, 1=Filter INFO, 2=Filter INFO & WARNING, 3=Filter ALL
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' # Disable oneDNN custom operations warning

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, average_precision_score)
from xgboost import XGBClassifier

# Import your actual model builders
from data_loader import load_data
from preprocessor import clean_and_scale, create_sequences
from tier1_models import build_bilstm_attention, build_bigru, build_cnn
import config

# Note: TensorFlow import must happen AFTER setting the environment variables
from tensorflow.keras.backend import clear_session

# ---------------------------------------------------------
# HELPER: FLATTEN FOR XGBOOST
# ---------------------------------------------------------
def flatten_sequences(X):
    # XGBoost needs 2D data (Samples, Features). 
    # We flatten (Samples, 10, 5) -> (Samples, 50)
    return X.reshape(X.shape[0], -1)

def evaluate_model(name, model_builder, X, y, input_shape=None, is_dl=True):
    """
    Runs 5-Fold CV on a single model type
    """
    # 5-Fold CV means we split data into 5 parts. 
    # We train on 4 parts and test on 1 part, repeating 5 times.
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold = 1
    
    # Store metrics for averaging
    metrics = {'acc': [], 'prec': [], 'rec': [], 'f1': [], 'roc': [], 'pr': []}
    
    print(f"\n--- Evaluating {name} (5-Fold CV) ---")
    
    for train_ix, val_ix in kfold.split(X, y):
        # Split Data
        X_train, X_val = X[train_ix], X[val_ix]
        y_train, y_val = y[train_ix], y[val_ix]
        
        # Flatten for XGBoost only
        if not is_dl:
            X_train = flatten_sequences(X_train)
            X_val = flatten_sequences(X_val)
        
        # Train
        if is_dl:
            clear_session() # Clear GPU memory between folds
            model = model_builder(input_shape)
            model.fit(X_train, y_train, epochs=5, batch_size=64, verbose=0) # Fast epochs for CV
            y_prob = model.predict(X_val, verbose=0).flatten()
        else:
            model = model_builder # XGBoost instance
            model.fit(X_train, y_train)
            y_prob = model.predict_proba(X_val)[:, 1]
            
        y_pred = (y_prob > 0.5).astype(int)
        
        # Calculate Scores
        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred, zero_division=0)
        rec = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        
        try:
            roc = roc_auc_score(y_val, y_prob)
            pr = average_precision_score(y_val, y_prob)
        except:
            roc, pr = 0, 0 # Handle edge cases
            
        metrics['acc'].append(acc)
        metrics['prec'].append(prec)
        metrics['rec'].append(rec)
        metrics['f1'].append(f1)
        metrics['roc'].append(roc)
        metrics['pr'].append(pr)
        
        print(f"Fold {fold}: F1={f1:.4f} | ROC={roc:.4f}")
        fold += 1
        
    # Return Average
    return {
        'Model': name,
        'Accuracy': np.mean(metrics['acc']),
        'Precision': np.mean(metrics['prec']),
        'Recall': np.mean(metrics['rec']),
        'F1-Score': np.mean(metrics['f1']),
        'ROC-AUC': np.mean(metrics['roc']),
        'PR-AUC': np.mean(metrics['pr'])
    }

def main():
    print("\n[PHASE] INITIALIZING BASELINE STUDY (YOUR MODELS)...")
    
    # 1. LOAD DATA
    df = load_data()
    if df.empty: return

    # 2. CLEAN & PREP (Unbalanced)
    # Remove Duplicates
    print("Removing duplicates...")
    df = df.drop_duplicates()
    
    # Preprocess
    print("Scaling and Extracting Features...")
    df_clean, feature_cols = clean_and_scale(df)
    
    # Visuals: Imbalance Ratio
    os.makedirs('reports', exist_ok=True)
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Attack_Status', data=df_clean, palette='viridis')
    plt.title('Class Distribution (Unbalanced)')
    plt.savefig('reports/baseline_class_dist.png')
    plt.close()
    
    # 3. CREATE SEQUENCES
    print("Creating Sequences...")
    X_seq, y_seq = create_sequences(df_clean, feature_cols, config.TIME_STEPS)
    input_shape = (X_seq.shape[1], X_seq.shape[2])
    
    print(f"\nTotal Samples: {len(X_seq)}")
    print(f"Input Shape: {input_shape}")
    
    # 4. RUN EVALUATION
    results = []
    
    # --- MODEL 1: BiLSTM + Attention ---
    res_lstm = evaluate_model("BiLSTM+Attn", build_bilstm_attention, X_seq, y_seq, input_shape, is_dl=True)
    results.append(res_lstm)
    
    # --- MODEL 2: BiGRU ---
    res_gru = evaluate_model("BiGRU", build_bigru, X_seq, y_seq, input_shape, is_dl=True)
    results.append(res_gru)
    
    # --- MODEL 3: Deep CNN ---
    res_cnn = evaluate_model("Deep CNN", build_cnn, X_seq, y_seq, input_shape, is_dl=True)
    results.append(res_cnn)
    
    # --- MODEL 4: XGBoost (Raw Baseline) ---
    # Note: We pass the Class instance, not a builder function
    xgb_instance = XGBClassifier(n_estimators=100, learning_rate=0.05, use_label_encoder=False, eval_metric='logloss', random_state=42)
    res_xgb = evaluate_model("XGBoost (Raw)", xgb_instance, X_seq, y_seq, input_shape=None, is_dl=False)
    results.append(res_xgb)

    # 5. GENERATE FINAL TABLE
    results_df = pd.DataFrame(results)
    
    print("\n" + "="*100)
    print("BASELINE PERFORMANCE TABLE (5-FOLD CV | UNBALANCED DATA)")
    print("="*100)
    print(results_df.round(4).to_string(index=False))
    print("="*100)
    
    results_df.to_csv('reports/final_baseline_metrics.csv', index=False)
    print("\nReport saved to 'reports/final_baseline_metrics.csv'")

if __name__ == "__main__":
    main()
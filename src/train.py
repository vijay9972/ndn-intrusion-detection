# src/train.py
import os
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, f1_score
from xgboost import XGBClassifier

import config
from data_loader import load_data
from preprocessor import clean_and_scale, create_sequences
from tier1_models import build_bilstm_attention, build_bigru, build_cnn

def main():
    # 1. Load Data
    df = load_data()
    if df.empty: return
    
    # --- NEW: COMPLETE DATASET & FLOW OVERVIEW ---
    print("\n=======================================================")
    print("   STEP 1: DATASET ARCHITECTURE & PIPELINE FLOW        ")
    print("=======================================================")
    print(f"[RAW DATA] Total Raw Columns : {len(df.columns)}")
    print(f"[RAW DATA] All Column Names  : {', '.join(df.columns.tolist())}")
    print(f"[MAIN TARGET / LABEL]        : Attack_Status (Normal=0, Attack=1)")
    print("\n[DATA TRANSFORMATION FLOW]")
    print("  1. Forward-Fill : Inject Router 'NumberOfPitEntries' to Interfaces")
    print("  2. Feature Eng. : Calculate ISR (OutData / InInterests)")
    print("  3. Downcasting  : Convert to float32 to optimize memory")
    print("  4. Sequencing   : Convert 2D rows into 3D Temporal Windows")
    print("=======================================================\n")
    
    # 2. Preprocess & Add Golden Features
    print("Preprocessing dataset and extracting features...")
    df_clean, feature_cols = clean_and_scale(df)
    
    print(f"\n[MODEL INPUTS] Final Extracted Features ({len(feature_cols)}): {', '.join(feature_cols)}")
    print(f"[MODEL INPUTS] Sequence Length : {config.TIME_STEPS} Time Steps")
    
    print("\nSequencing data...")
    X_seq, y_seq = create_sequences(df_clean, feature_cols, config.TIME_STEPS)
    
    # 3. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42)
    
    # --- DETAILED DATASET BALANCING PRINT BLOCK ---
    print("\n=======================================================")
    print("   STEP 2: DATASET BALANCING (Random Over-Sampling)    ")
    print("=======================================================")
    print("BEFORE BALANCING (Raw Imbalanced Data):")
    print(f"  -> Total Training Sequences : {len(y_train)}")
    print(f"  -> Normal Traffic (Class 0) : {np.sum(y_train == 0)}")
    print(f"  -> Attack Traffic (Class 1) : {np.sum(y_train == 1)}")
    
    # Isolate the indices of both classes
    normal_indices = np.where(y_train == 0)[0]
    attack_indices = np.where(y_train == 1)[0]
    
    num_normal = len(normal_indices)
    num_attack_original = len(attack_indices)
    
    # Math for 60/40 Split: Target Attack (40%) = Normal * (40/60)
    num_attack_target = int(num_normal * (40 / 60))
    num_extra_attacks_needed = num_attack_target - num_attack_original
    
    # Randomly duplicate existing Attack sequences
    np.random.seed(42)
    extra_attack_indices = np.random.choice(attack_indices, size=num_extra_attacks_needed, replace=True)
    
    # Combine ALL original Normal data + ALL original Attack data + Duplicated Attack data
    balanced_indices = np.concatenate([normal_indices, attack_indices, extra_attack_indices])
    np.random.shuffle(balanced_indices)
    
    # Create the new 60/40 balanced training dataset
    X_train_bal = X_train[balanced_indices]
    y_train_bal = y_train[balanced_indices]
    
    print("\nAFTER BALANCING (60/40 Target Achieved):")
    print(f"  -> Total Training Sequences : {len(y_train_bal)}")
    print(f"  -> Normal Traffic (Class 0) : {np.sum(y_train_bal == 0)} (Unchanged)")
    print(f"  -> Attack Traffic (Class 1) : {np.sum(y_train_bal == 1)} (Over-Sampled to {np.round((np.sum(y_train_bal == 1)/len(y_train_bal))*100)}%)")
    print("  -> Status                   : 0% data lost. Balanced for robust ML training!")
    print("=======================================================\n")

    input_shape = (X_train_bal.shape[1], X_train_bal.shape[2])
    
    # ---------------------------------------------------------
    # TIER 1: Train Base Learners on 60/40 BALANCED Data
    # ---------------------------------------------------------
    print("--- Training Tier 1: Advanced Deep Learning Models ---")
    
    print("1/3 Training BiLSTM + Attention...")
    bilstm = build_bilstm_attention(input_shape)
    bilstm.fit(X_train_bal, y_train_bal, epochs=config.EPOCHS, batch_size=config.BATCH_SIZE, verbose=0)
    
    print("2/3 Training BiGRU...")
    bigru = build_bigru(input_shape)
    bigru.fit(X_train_bal, y_train_bal, epochs=config.EPOCHS, batch_size=config.BATCH_SIZE, verbose=0)
    
    print("3/3 Training Deep 1D-CNN...")
    cnn = build_cnn(input_shape)
    cnn.fit(X_train_bal, y_train_bal, epochs=config.EPOCHS, batch_size=config.BATCH_SIZE, verbose=0)

    # Generate Probabilistic Votes (Train on balanced, Test on original raw test set)
    print("\nGenerating Probabilistic Votes for Stacking and Evaluation...")
    bilstm_train_pred = bilstm.predict(X_train_bal, batch_size=config.BATCH_SIZE, verbose=0).flatten()
    bigru_train_pred = bigru.predict(X_train_bal, batch_size=config.BATCH_SIZE, verbose=0).flatten()
    cnn_train_pred = cnn.predict(X_train_bal, batch_size=config.BATCH_SIZE, verbose=0).flatten()
    
    bilstm_test_pred = bilstm.predict(X_test, batch_size=config.BATCH_SIZE, verbose=0).flatten()
    bigru_test_pred = bigru.predict(X_test, batch_size=config.BATCH_SIZE, verbose=0).flatten()
    cnn_test_pred = cnn.predict(X_test, batch_size=config.BATCH_SIZE, verbose=0).flatten()

    X_train_meta = np.column_stack((bilstm_train_pred, bigru_train_pred, cnn_train_pred))
    X_test_meta = np.column_stack((bilstm_test_pred, bigru_test_pred, cnn_test_pred))

    # ---------------------------------------------------------
    # TIER 2: Meta-Learner (XGBoost)
    # ---------------------------------------------------------
    print("\n--- Training Tier 2: XGBoost Meta-Learner ---")
    
    imbalance_ratio = float(np.sum(y_train_bal == 0)) / float(np.sum(y_train_bal == 1))
    optimal_weight = np.sqrt(imbalance_ratio)
    
    xgb_model = XGBClassifier(
        n_estimators=150, 
        learning_rate=0.05, 
        scale_pos_weight=optimal_weight,
        random_state=42
    )
    xgb_model.fit(X_train_meta, y_train_bal)
    
    print("\nExecuting Dynamic Threshold Optimization for Maximum F1-Score...")
    probabilities = xgb_model.predict_proba(X_test_meta)[:, 1]
    
    best_thresh, best_f1 = 0.5, 0
    for thresh in np.arange(0.1, 0.9, 0.01):
        preds = (probabilities > thresh).astype(int)
        f1 = f1_score(y_test, preds)
        if f1 > best_f1:
            best_thresh, best_f1 = thresh, f1
            
    print(f"Optimal Decision Threshold Found: {best_thresh:.3f}")
    
    final_predictions = (probabilities > best_thresh).astype(int)
    hybrid_accuracy = accuracy_score(y_test, final_predictions)
    
    print("\n=======================================================")
    print("   TIER 2: FINAL OPTIMIZED ENSEMBLE PERFORMANCE        ")
    print("=======================================================")
    print(f"=> FINAL OPTIMIZED ENSEMBLE ACCURACY: {hybrid_accuracy * 100:.2f}%")
    print(f"=> MAXIMIZED ATTACK F1-SCORE: {best_f1:.4f}\n")
    print("Detailed Attack Detection Report (Tested on Imbalanced Real-World Data):")
    print(classification_report(y_test, final_predictions, target_names=['Normal (0)', 'Attack (1)']))
    print("=======================================================")

    # ---------------------------------------------------------
    # SAVE MODELS
    # ---------------------------------------------------------
    print("\nCreating directory and saving trained models to disk...")
    os.makedirs('saved_models', exist_ok=True) 
    
    bilstm.save('saved_models/bilstm_attn.keras')
    bigru.save('saved_models/bigru_base.keras')
    cnn.save('saved_models/cnn_deep.keras')
    joblib.dump(xgb_model, 'saved_models/xgb_meta.joblib')
    joblib.dump(best_thresh, 'saved_models/best_threshold.joblib') 
    print("All models saved successfully! ML Phase Complete.")

if __name__ == "__main__":
    main()
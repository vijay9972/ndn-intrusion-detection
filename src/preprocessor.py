# src/preprocessor.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def clean_and_scale(df):
    print("Sorting and aligning data...")
    df = df.sort_values(by=['Node', 'Time']).reset_index(drop=True)
    
    # Map labels and instantly downcast to 8-bit integer to save RAM
    df['Attack_Status'] = df['Attack_Status'].map({'ATTACK': 1, 'NO_ATTACK': 0}).astype(np.int8)
    
    print("Forward-filling PIT entries to Interfaces...")
    # Broadcast the Router's PIT memory state down to the individual interfaces
    df['NumberOfPitEntries'] = df.groupby('Node')['NumberOfPitEntries'].ffill().fillna(0)
    
    # --- THE FIX ---
    # Drop the Router-only rows. We only want the Interface rows for the LSTM!
    # Interface rows have a 'Node_FaceId'. Router rows have NaN.
    df = df.dropna(subset=['Node_FaceId']).reset_index(drop=True)
    
    print("Calculating ISR...")
    df['InInterests'] = df['InInterests'].fillna(0)
    df['OutData'] = df['OutData'].fillna(0)
    df['Loss'] = df['Loss'].fillna(0)
    
    # Calculate Interest Satisfaction Ratio
    df['ISR'] = df['OutData'] / (df['InInterests'] + 1e-6)
    
    features = ['InInterests', 'OutData', 'Loss', 'NumberOfPitEntries', 'ISR']
    
    print("Scaling features...")
    scaler = MinMaxScaler()
    df[features] = scaler.fit_transform(df[features])
    
    # Downcast all floating point features to 32-bit (Cuts RAM usage in half)
    df[features] = df[features].astype(np.float32)
    
    df = df.dropna(subset=['Attack_Status'])
    
    return df, features

def create_sequences(df, features, time_steps):
    grouped = df.groupby('Node_FaceId')
    
    print("Calculating memory requirements...")
    total_seqs = sum(max(0, len(group) - time_steps) for _, group in grouped)
    
    print(f"Pre-allocating RAM for {total_seqs} sequences...")
    X = np.zeros((total_seqs, time_steps, len(features)), dtype=np.float32)
    y = np.zeros(total_seqs, dtype=np.int8)
    
    print("Populating sequences...")
    idx = 0
    for _, group in grouped:
        group_features = group[features].values
        group_labels = group['Attack_Status'].values
        seq_len = len(group) - time_steps
        
        for i in range(seq_len):
            X[idx] = group_features[i:(i + time_steps)]
            y[idx] = group_labels[i + time_steps - 1]
            idx += 1
            
    return X, y
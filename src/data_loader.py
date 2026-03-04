# src/data_loader.py
import pandas as pd
import glob
from config import DATA_PATH

def load_data():
    print("Loading data from dataset folders...")
    files = glob.glob(DATA_PATH, recursive=True)
    
    if not files:
        print("No files found! Please check the path in config.py.")
        return pd.DataFrame()

    df_list = []
    for f in files:
        if "readme" in f.lower():
            continue
        try:
            temp_df = pd.read_csv(f, sep=r'\s+', on_bad_lines='skip', skip_blank_lines=True)
            df_list.append(temp_df)
        except Exception as e:
            print(f"Could not read file {f}: {e}")
            
    if not df_list:
        return pd.DataFrame()
        
    df = pd.concat(df_list, ignore_index=True)
    return df
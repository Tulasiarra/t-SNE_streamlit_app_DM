import os
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

def prepare_tsne_pipeline():
    # Enforce directory boundaries automatically
    os.makedirs("models", exist_ok=True)
    data_path = "data/wine_clustering.csv"
    
    if not os.path.exists(data_path):
        raise FileNotFoundError("Missing wine dataset! Please run your previous setup script or ensure 'data/wine_clustering.csv' is present.")
        
    df = pd.read_csv(data_path)
    
    # Standardize data matrices (Mandatory for distance-based similarity calculations)
    scaler = StandardScaler()
    scaler.fit(df)
    
    # Save standardizer artifact
    joblib.dump(scaler, "models/scaler.pkl", compress=3)
    print("[SUCCESS] Production data scaling pipelines saved to 'models/' directory.")

if __name__ == "__main__":
    prepare_tsne_pipeline()
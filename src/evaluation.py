import os
import sys
import warnings

# 1. SILENCE WINDOWS PARALLEL PROCESSING AND DEPRECATION WARNINGS
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="joblib")

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def evaluate_tsne_convergence():
    if not os.path.exists("data/wine_clustering.csv") or not os.path.exists("models/scaler.pkl"):
        raise FileNotFoundError("Missing operational pipeline logs. Execute 'src/model_training.py' first.")
        
    df = pd.read_csv("data/wine_clustering.csv")
    scaler = joblib.load("models/scaler.pkl")
    X_scaled = scaler.transform(df)
    
    perplexities = [5, 30]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#f8fafc')
    
    for idx, perp in enumerate(perplexities):
        # Using max_iter instead of n_iter to ensure future-proof execution
        tsne = TSNE(n_components=2, perplexity=perp, random_state=42, max_iter=1000)
        X_tsne = tsne.fit_transform(X_scaled)
        
        ax = axes[idx]
        ax.set_facecolor('#ffffff')
        ax.scatter(X_tsne[:, 0], X_tsne[:, 1], color='#db2777', alpha=0.7, edgecolors='k', s=50)
        ax.set_title(f"t-SNE Subspace Structure (Perplexity = {perp})", fontsize=11, weight='bold')
        ax.grid(True, linestyle=':', alpha=0.5)
        
        print(f"• Perplexity {perp:2d} -> Final Optimization KL Divergence Score: {tsne.kl_divergence_:.4f}")
        
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    evaluate_tsne_convergence()
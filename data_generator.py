import numpy as np
import pandas as pd
from scipy.stats import rankdata
from joblib import Parallel, delayed
import time
from tqdm import tqdm
import os

def generate_clustered_data(filepath,
    n_rows=1000,
    n_clusters=3,
    noise_ratio=0.1,
    modalities_per_col=None,
    random_state=38775
):
    """
    Genera un dataset clusterizzato con colonne personalizzate.
    modalities_per_col: lista con il numero di modalità per ogni colonna (es. [4,4,5,10,...])
    """
    rng = np.random.RandomState(random_state)  # Stato locale

    if modalities_per_col is None:
        modalities_per_col = [4]*10 + [5]*5 + [10]*5  # default come prima

    modalities = [list(range(1, m+1)) for m in modalities_per_col]
    n_features = len(modalities)
    n_noise = int(n_rows * noise_ratio)
    n_cluster_samples = (n_rows - n_noise) // n_clusters
    data = []
    labels = []
    
    # Creazione centri cluster
    centers = [
        [rng.choice(mod) for mod in modalities]  # rng.choice invece di np.random.choice
        for _ in range(n_clusters)
    ]
    
    # Generazione punti cluster
    for cid, center in enumerate(centers):
        for _ in range(n_cluster_samples):
            sample = [
                rng.choice([c, rng.choice(mod)], p=[0.85, 0.15])
                for c, mod in zip(center, modalities)
            ]
            data.append(sample)
            labels.append(cid)
    
    # Generazione punti rumore
    for _ in range(n_noise):
        sample = [rng.choice(mod) for mod in modalities]
        data.append(sample)
        labels.append(-1)  # -1 per rumore
    
    # Completa fino a n_rows se necessario
    while len(data) < n_rows:
        sample = [rng.choice(mod) for mod in modalities]
        data.append(sample)
        labels.append(-1)
    
    # Creazione DataFrame
    col_names = [f"var_{m}_{i+1}" for i, m in enumerate(modalities_per_col)]
    df = pd.DataFrame(data, columns=col_names)
    df['true_label'] = labels
    
    
    # Salva il dataset SENZA le etichette (per simulare caso reale)
    df_save = df.drop(columns=['true_label'])
    df_save.to_csv(filepath, index=False)
    
    return df, col_names
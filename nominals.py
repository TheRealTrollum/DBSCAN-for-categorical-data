
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import time
from tqdm import tqdm
import os
from data_generator import generate_clustered_data


def simple_matching_distance(x, y):
    """Calcola distanza Simple Matching: proporzione di attributi diversi tra due osservazioni"""
    return np.sum(x != y) / len(x)

def compute_distance_pair(i, j, X):
    """Calcola distanza tra coppia di osservazioni (i,j) per elaborazione parallela"""
    dist = simple_matching_distance(X[i], X[j])
    return i, j, dist

def compute_distance(filepath, n, mod = None, seed = None):
    """
    Genera dataset nominale e calcola matrice delle distanze Simple Matching
    
    Args:
        filepath: percorso file output (viene generato nuovo dataset)
        n: numero osservazioni
        mod: modalità per colonna (default: [4]*10 + [5]*5 + [10]*5)
        seed: seed per riproducibilità
    
    Returns:
        dist_matrix: matrice simmetrica delle distanze
        df: dataset generato
    """
    # Generazione dataset con configurazione modalità
    if mod is None:
        df, col_names = generate_clustered_data(filepath,n_rows=n, random_state=seed)
    else:
        df, col_names = generate_clustered_data(filepath, n_rows=n, modalities_per_col=mod, random_state=seed)

    # Conversione a numpy per efficienza
    X = df[col_names].to_numpy()
    
    n_jobs = -1  # Usa tutti i core disponibili

    # Calcolo parallelo delle distanze (solo triangolo superiore per simmetria)
    start = time.time()
    results = Parallel(n_jobs=n_jobs)(
        delayed(compute_distance_pair)(i, j, X)
        for i in tqdm(range(X.shape[0]), desc="Calcolo distanze")  # Progress bar sulle righe
        for j in range(i, X.shape[0])  # Solo triangolo superiore
    )
    
    # Ricostruzione matrice simmetrica dai risultati paralleli
    dist_matrix = np.zeros((X.shape[0], X.shape[0]))
    for i, j, dist in results:
        dist_matrix[i, j] = dist  # Triangolo superiore
        dist_matrix[j, i] = dist  # Simmetria
    
    # Timing e output
    end = time.time()
    elapsed_time = end - start
    print(f"Tempo di esecuzione: {elapsed_time:.2f} secondi ({elapsed_time/60:.2f} minuti)")
    return dist_matrix, df



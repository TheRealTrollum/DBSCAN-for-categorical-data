# =========================
# SEZIONE 1: Import e Setup
# =========================
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from joblib import Parallel, delayed
import time
from tqdm import tqdm
import os
from data_generator import generate_clustered_data
# =========================
# SEZIONE 1: Caricamento e preparazione del dataset
# =========================



def dataset_to_ranks(filepath, n_rows, mod=None, seed=None):
    # Genera dataset categorico ordinale
    if mod is None:
        df, col_names = generate_clustered_data(filepath, n_rows=n_rows, random_state=seed)
    else:
        df, col_names = generate_clustered_data(filepath, n_rows=n_rows, modalities_per_col=mod, random_state=seed)
    
    X = df[col_names].to_numpy()
    
    # Trasforma valori categorici in ranghi (1, 2, 3, ...)
    ranks_df = df.apply(lambda col: rankdata(col, method='average'), axis=0)
    return ranks_df



# =========================
# SEZIONE 2: Precalcolo statistiche per la distanza di Podani
# =========================
def precompute(ranks_df, n):
    """
    Precalcola le frequenze, minimi, massimi e denominatori per ogni colonna.
    Restituisce solo le prime n righe per velocità.
    """

    # Frequenze di ogni valore di rango per colonna
    col_freqs = {col: ranks_df[col].value_counts().sort_index() for col in ranks_df.columns}
    col_mins = {col: ranks_df[col].min() for col in ranks_df.columns}  # Rango minimo per colonna
    col_maxs = {col: ranks_df[col].max() for col in ranks_df.columns}  # Rango massimo per colonna

    # Calcola denominatore della formula di Podani per ogni colonna
    col_denoms = {}
    for col in ranks_df.columns:
        freq = col_freqs[col]
        min_val = col_mins[col]
        max_val = col_maxs[col]
        T_min = freq.get(min_val, 0)  # Frequenza del valore minimo
        T_max = freq.get(max_val, 0)  # Frequenza del valore massimo
        # Formula denominatore Podani 1999
        col_denoms[col] = (max_val - min_val) - (T_max - 1)/2 - (T_min - 1)/2

    return ranks_df, col_freqs, col_mins, col_maxs, col_denoms

# =========================
# SEZIONE 3: Distanza di Podani 1999 tra due osservazioni
# =========================
def podani_ordinal_distance(x, y, col_freqs, col_mins, col_maxs, col_denoms):
    """
    Calcola la distanza di Podani tra due vettori di ranghi.
    Formula: d = (1/p) * Σ(1 - s_j) dove s_j è la similarità per variabile j
    """
    dist = 0
    n_var = len(x)
    for i, col in enumerate(col_freqs.keys()):
        r_ij = x[i]  # Rango osservazione i per variabile j
        r_ik = y[i]  # Rango osservazione k per variabile j
        if r_ij == r_ik:
            continue  # Ranghi uguali → similarità massima (s=1), distanza nulla
        freq = col_freqs[col]
        T_ij = freq.get(r_ij, 0)  # Frequenza del rango r_ij
        T_ik = freq.get(r_ik, 0)  # Frequenza del rango r_ik
        denom = col_denoms[col]   # Denominatore precompiltato
        # Formula numeratore Podani: differenza ranghi - correzioni per ties
        numer = abs(r_ij - r_ik) - (T_ij - 1)/2 - (T_ik - 1)/2
        s = 1 - numer / denom if denom != 0 else 0  # Similarità per questa variabile
        dist += 1 - s  # Accumula distanza (1 - similarità)
    return dist / n_var  # Media su tutte le variabili

# =========================
# SEZIONE 4: Calcolo parallelo matrice delle distanze
# =========================
def compute_distance_pair(i, j, X, col_freqs, col_mins, col_maxs, col_denoms):
    """
    Calcola la distanza tra la riga i e la riga j della matrice X.
    Funzione wrapper per elaborazione parallela
    """
    dist = podani_ordinal_distance(
        x=X[i], y=X[j],
        col_freqs=col_freqs, col_mins=col_mins, col_maxs=col_maxs, col_denoms=col_denoms
    )
    return i, j, dist

def compute_distance(filepath, n, mod = None, seed = None):
    """
    Calcola la matrice delle distanze tra le prime n osservazioni del dataset.
    Usa joblib per parallelizzare il calcolo su tutti i core disponibili.
    """
    # Genera dataset e trasforma in ranghi
    ranks_df = dataset_to_ranks(filepath,n_rows= n,mod=mod,seed=seed)
    #ranks_df = load_and_prepare_dataset(filepath)
    
    # Precalcola statistiche per formula Podani
    ranks_df, col_freqs, col_mins, col_maxs, col_denoms = precompute(ranks_df, n)
    X = ranks_df.to_numpy()
    n_jobs = -1  # Usa tutti i core disponibili

    start = time.time()

    # Calcola solo il triangolo superiore della matrice (ottimizzazione simmetria)
    results = Parallel(n_jobs=n_jobs)(
        delayed(compute_distance_pair)(i, j, X, col_freqs, col_mins, col_maxs, col_denoms)
        for i in tqdm(range(X.shape[0]), desc="Calcolo distanze")  # Progress bar sulle righe
        for j in range(i, X.shape[0])  # Solo triangolo superiore
    )

    # Ricostruisci la matrice delle distanze simmetrica completa
    dist_matrix = np.zeros((X.shape[0], X.shape[0]))
    for i, j, dist in results:
        dist_matrix[i, j] = dist  # Triangolo superiore
        dist_matrix[j, i] = dist  # Simmetria (copia nel triangolo inferiore)

    # Timing e output
    end = time.time()
    elapsed_time = end - start
    print(f"Tempo di esecuzione: {elapsed_time:.2f} secondi ({elapsed_time/60:.2f} minuti)")

    return dist_matrix, ranks_df













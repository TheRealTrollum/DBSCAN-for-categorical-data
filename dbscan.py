from ordinals import compute_distance
from joblib import Parallel, delayed
from tqdm import tqdm
import numpy as np
import time
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, silhouette_samples, adjusted_rand_score
from sklearn.manifold import MDS

np.random.seed(42)

datasets_folder = r"C:\\Users\\loren\\Desktop\\code_thesis\\datasets"
distances_folder = r"C:\\Users\\loren\\Desktop\\code_thesis\\distances"


def find_elbow_point(knn_distances):
    """
    Trova il punto di gomito (elbow) nel vettore delle k-distances ordinato.
    Restituisce l'indice del gomito e il valore corrispondente.
    """
    # Normalizza gli indici e le distanze
    n_points = len(knn_distances)
    all_indices = np.arange(n_points)
    knn_distances = np.array(knn_distances)
    
    # Linea tra il primo e l'ultimo punto
    line_start = np.array([0, knn_distances[0]])
    line_end = np.array([n_points-1, knn_distances[-1]])
    
    # Calcola la distanza di ogni punto dalla linea
    line_vec = line_end - line_start
    line_vec = line_vec / np.linalg.norm(line_vec)
    vec_from_start = np.vstack([all_indices, knn_distances]).T - line_start
    scalar_proj = np.dot(vec_from_start, line_vec)
    proj = np.outer(scalar_proj, line_vec) + line_start
    distances = np.linalg.norm(vec_from_start - (proj - line_start), axis=1)
    
    elbow_idx = np.argmax(distances)
    elbow_value = knn_distances[elbow_idx]
    return elbow_idx, elbow_value

def procedure(d_matrix, min_samples):
    k = min_samples - 1
    knn_distances = np.sort(d_matrix, axis=1)[:, k]
    d_sorted = np.sort(knn_distances)

    # Trova il gomito
    elbow_idx, elbow_value = find_elbow_point(d_sorted)
    return elbow_value

def dbscan_procedure_representation(
    d_matrix, df_original, eps=0.20, min_samples=10, hide=False, automatic_eps=False, return_labels=False
):
    """
    Esegue DBSCAN su una matrice di dissimilarità precomputata,
    visualizza i cluster tramite NMDS e stampa silhouette score e % rumore.
    Se return_labels=True, restituisce solo le etichette dei cluster e non mostra alcun grafico.
    """
    k = min_samples - 1
    knn_distances = np.sort(d_matrix, axis=1)[:, k]
    d_sorted = np.sort(knn_distances)

    if hide == False:
        print(f"eps automatico o manuale? 1 per automatico, 0 per manuale:")
        choice = input("Inserisci il numero della scelta: ")
        if choice == '1':
            elbow_idx, elbow_value = find_elbow_point(d_sorted)
            eps = elbow_value
            print(f"eps automatico: {eps}")
        elif choice == '0':
            elbow_idx, elbow_value = find_elbow_point(d_sorted)
            eps = float(input(f"Inserisci eps manuale (valore suggerito: {elbow_value}): "))
            print(f"eps manuale: {eps}")
        else:
            print("Scelta non valida, usa eps automatico.")
            elbow_idx, elbow_value = find_elbow_point(d_sorted)
            eps = elbow_value
        # Visualizza il punto sul grafico solo se return_labels è False
        if not return_labels:
            plt.figure(figsize=(8, 4))
            plt.plot(d_sorted)
            plt.scatter(elbow_idx, elbow_value, color='red', label='Elbow')
            plt.title(f"{k}-NN Distance Plot con Gomito")
            plt.xlabel("Sorted points")
            plt.ylabel(f"{k}-NN Distance")
            plt.legend()
            plt.show()
            plt.close()  # Chiude la figura per evitare errori tkinter
    elbow_idx, elbow_value = find_elbow_point(d_sorted)
    eps = elbow_value
    # DBSCAN con matrice precomputed
    db = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed')
    labels = db.fit_predict(d_matrix)

    # Calcolo indice di Rand corretto
    # Costruisce le etichette vere basate sulla struttura del dataset generato
    n_total = len(labels)
    true_labels = []
    
    # Prime 300: cluster 0, successive 300: cluster 1, successive 300: cluster 2, ultime 100: noise (-1)
    cluster_size = 300
    noise_size = 100
    
    for i in range(n_total):
        if i < cluster_size:
            true_labels.append(0)
        elif i < 2 * cluster_size:
            true_labels.append(1)
        elif i < 3 * cluster_size:
            true_labels.append(2)
        else:
            true_labels.append(-1)  # noise
    
    true_labels = np.array(true_labels)
    adjusted_rand = adjusted_rand_score(true_labels, labels)
    
    if hide == False:
        print(f"Adjusted Rand Index: {adjusted_rand:.3f}")
    
    if return_labels:
        return labels

    unique_labels = np.unique(labels)
    n_cluster = len(unique_labels) - (1 if -1 in unique_labels else 0)

    n_noise = np.sum(labels == -1)
    perc_noise = n_noise / len(labels) * 100
    if hide == False:
        print(f"Percentuale di rumore: {perc_noise:.2f}%")

    mask = labels != -1
    labels_valid = labels[mask]
    d_matrix_valid = d_matrix[mask][:, mask]
    if len(set(labels_valid)) > 1:
        avg_silhouette = silhouette_score(d_matrix_valid, labels_valid, metric='precomputed')
        if hide == False:
            print(f"Average silhouette score: {avg_silhouette:.3f}")
    else:
        if hide == False:
            print("Average silhouette score: non calcolabile (meno di 2 cluster validi)")
        if hide: avg_silhouette = -2
    if hide:
        return avg_silhouette, perc_noise, n_cluster, adjusted_rand

    print(unique_labels)
    # NMDS plot solo se return_labels è False
    if not return_labels:
        nmds = MDS(n_components=2, metric=False, dissimilarity='precomputed', random_state=42)
        data_nmds = nmds.fit_transform(d_matrix)
        plt.figure(figsize=(8, 6))
        
        # Colori ben distinti per una migliore visualizzazione
        distinct_colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan', 'magenta', 'yellow', 'navy', 'lime', 'maroon', 'teal', 'silver', 'indigo']
        
        for i, k in enumerate(unique_labels):
            mask = labels == k
            if k == -1:
                # Rumore sempre nero con marker diverso
                plt.scatter(data_nmds[mask, 0], data_nmds[mask, 1], c='black', label='Noise', marker='x', s=30, alpha=0.7)
            else:
                # Cluster con colori distinti
                color = distinct_colors[i % len(distinct_colors)]
                plt.scatter(data_nmds[mask, 0], data_nmds[mask, 1], c=color, label=f'Cluster {k}', edgecolors='k', alpha=0.8, s=50)
        
        plt.title("DBSCAN su matrice di dissimilarità - NMDS")
        plt.xlabel("NMDS 1")
        plt.ylabel("NMDS 2")
        plt.legend()
        plt.show()
        plt.close()  # Chiude la figura per evitare errori tkinter
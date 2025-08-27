from ordinals import compute_distance as compute_ordinal_distance
from dbscan import dbscan_procedure_representation
import numpy as np
import os
from sklearn.metrics import silhouette_score 
from nominals import compute_distance as compute_nominal_distance
from mixed import compute_distance_mixed
from graph import plot_silhouette_vs_nmin
import matplotlib.pyplot as plt

distances_folder = r"C:\\Users\\loren\\Desktop\\code_thesis\\distances"
datasets_folder = r"C:\\Users\\loren\\Desktop\\code_thesis\\datasets"

RANGE_MIN_SAMPLES = np.arange(5, 51, 1)
N_TRIES = 100
N_CLUSTERS_TARGET = 3
SEED = 2

def main():
    while True:
        # Stampa le opzioni disponibili
        print("\nOperazioni disponibili:")
        print("1: Calcola distanza dataset artificiale, variabili ordinali (Podani 1999)")
        print("2: Calcola distanza dataset artificiale, variabili nominali (Jaccard 1901)")
        print("3: Calcola distanza dataset artificiale, variabili miste (ordinali e nominali)")
        print("4: Applica DBSCAN su dataset artificiale, variabili ordinali")
        print("5: Applica DBSCAN su dataset artificiale, variabili nominali")
        print("6: Applica DBSCAN su dataset artificiale, variabili miste")
        print("0: Carica e stampa le matrici delle distanze calcolate")
        print("101: Statistiche clustering su dati ordinali (100 tries, silhouette mediana)")
        print("102: Statistiche clustering su dati nominali (100 tries, silhouette mediana)")
        print("103: Statistiche clustering su dati misti (100 tries, silhouette mediana)")
        print("1001: Analisi approfondita clustering su dati ordinali")
        print("1002: Analisi approfondita clustering su dati nominali")
        print("1003: Analisi approfondita clustering su dati misti")


        choice = input("Inserisci il numero della scelta: ")
        #Genera la matrice delle distanze variabili ordinali
        if choice == '1':
            temp_npy = "d_matrix_ordinal.npy"
            file_path_npy = os.path.join(distances_folder, temp_npy)
            file_path = os.path.join(distances_folder, "ordinal.npy")
            n = int(input("Inserisci un numero intero (es. 1000): "))
            d_matrix, dataset = compute_ordinal_distance(os.path.join(datasets_folder, "ordinal.csv"), n, seed=SEED)
            np.save(file_path_npy, d_matrix)
            np.save(file_path, dataset)
        #Genera la matrice delle distanze variabili nominali
        elif choice == '2':
            temp_npy = "d_matrix_nominal.npy"
            file_path_npy = os.path.join(distances_folder, temp_npy)
            file_path = os.path.join(distances_folder, "nominal.npy")
            n = int(input("Inserisci un numero intero (es. 1000): "))
            d_matrix, dataset = compute_nominal_distance(os.path.join(datasets_folder, "nominal.csv"), n, seed=SEED)
            np.save(file_path_npy, d_matrix)
            np.save(file_path, dataset)
        #Genera la matrice delle distanze variabili miste
        elif choice == '3':
            temp_npy = "d_matrix_mixed.npy"
            file_path_npy = os.path.join(distances_folder, temp_npy)
            file_path = os.path.join(distances_folder, "mixed.npy")
            n = int(input("Inserisci un numero intero (es. 1000): "))
            d_matrix, dataset = compute_distance_mixed(os.path.join(datasets_folder), n, seed=SEED)
            np.save(file_path_npy, d_matrix)
            np.save(file_path, dataset)
        #Applica DBSCAN su dataset artificiale, variabili ordinali
        elif choice == '4':
            temp_npy = "d_matrix_ordinal.npy"
            file_path_npy = os.path.join(distances_folder, temp_npy)
            file_path = os.path.join(distances_folder, "ordinal.npy")
            d_matrix = np.load(file_path_npy)
            dataset = np.load(file_path, allow_pickle=True)
            dbscan_procedure_representation(d_matrix, dataset, min_samples=11)
        #Applica DBSCAN su dataset artificiale, variabili nominali
        elif choice == '5':
            temp_npy = "d_matrix_nominal.npy"
            file_path_npy = os.path.join(distances_folder, temp_npy)
            file_path = os.path.join(distances_folder, "nominal.npy")
            d_matrix = np.load(file_path_npy)
            dataset = np.load(file_path, allow_pickle=True)
            dbscan_procedure_representation(d_matrix, dataset, min_samples=25)
        #Applica DBSCAN su dataset artificiale, variabili miste
        elif choice == '6':
            temp_npy = "d_matrix_mixed.npy"
            file_path_npy = os.path.join(distances_folder, temp_npy)
            file_path = os.path.join(distances_folder, "mixed.npy")
            d_matrix = np.load(file_path_npy)
            dataset = np.load(file_path, allow_pickle=True)
            dbscan_procedure_representation(d_matrix, dataset, min_samples=21)
        #Stampa le matrici delle distanze
        elif choice == '0':
            print("Matrice delle distanze ordinals caricata:")
            load_d_matrix_o = np.load(os.path.join(distances_folder, "d_matrix_ordinal.npy"))
            print(load_d_matrix_o)
            print("Matrice delle distanze nominals caricata:")
            load_d_matrix_n = np.load(os.path.join(distances_folder, "d_matrix_nominal.npy"))
            print(load_d_matrix_n)
            print("Matrice delle distanze mixed caricata:")
            load_d_matrix_m = np.load(os.path.join(distances_folder, "d_matrix_mixed.npy"))
            print(load_d_matrix_m)
        #Applica DBSCAN su dataset artificiale, variabili ordinali con 45 n_min diversi
        #Restituisce tabella con: Average silhouette scores and noise percentage for different min_samples values
        elif choice == '101':
            
            # Caricamento dei file salvati in precedenza
            temp_npy = "d_matrix_ordinal.npy"
            file_path_npy = os.path.join(distances_folder, temp_npy)
            file_path = os.path.join(distances_folder, "ordinal.npy")
            d_matrix = np.load(file_path_npy)          # Matrice distanze Podani precomputata
            dataset = np.load(file_path, allow_pickle=True)  # Dataset originale ordinale

            # Inizializzazione liste per raccogliere i risultati
            tot_avg_silhouette = []  # Silhouette score per ogni valore di min_samples
            tot_perc_noise = []      # Percentuale di rumore per ogni valore di min_samples
            tot_clusters = []        # Numero di cluster trovati per ogni valore di min_samples

            # CICLO PRINCIPALE: Test con 46 valori diversi di min_samples (da 5 a 50)
            for min_samples in RANGE_MIN_SAMPLES:
                # Esegue DBSCAN con:
                # - hide=True: nessun grafico o input utente
                # - automatic_eps=True: calcola eps automaticamente con elbow method
                # - min_samples: valore variabile da testare
                # Nota: quando automatic_eps=True, il valore di eps viene ignorato e determinato automaticamente all'interno di dbscan_procedure_representation
                temp_silhouette, temp_noise, n_cluster, adjusted_rand = dbscan_procedure_representation(d_matrix, dataset, hide=True, eps=0.2, min_samples=min_samples, automatic_eps=True)
                
                # Raccolta dei risultati per questo specifico min_samples
                tot_avg_silhouette.append(temp_silhouette)  # Silhouette (-2 se meno di 2 cluster)
                tot_perc_noise.append(temp_noise)           # Percentuale punti classificati come rumore
                tot_clusters.append(n_cluster)              # Numero totale di cluster identificati

            # STAMPA TABELLA RIASSUNTIVA: Mostra tutti i risultati in formato tabulare
            print("Average silhouette scores and noise percentage for different min_samples values:")
            for i, min_samples in enumerate(RANGE_MIN_SAMPLES):
                print(f"min_samples={min_samples}: {tot_avg_silhouette[i]:.3f} -> {tot_perc_noise[i]:.2f}% -> {tot_clusters[i]} clusters")

            # GENERAZIONE GRAFICO: Scatter plot con:
            # - Asse X: valori min_samples (5-50)
            # - Asse Y: silhouette scores
            # - Dimensione punti: proporzionale alla percentuale di rumore
            # Questo permette di visualizzare graficamente l'effetto del parametro min_samples
            plot_silhouette_vs_nmin(RANGE_MIN_SAMPLES, tot_avg_silhouette, tot_perc_noise)
            
        #Applica DBSCAN su dataset artificiale, variabili nominali con 45 n_min diversi
        #Restituisce tabella con: Average silhouette scores and noise percentage for different min_samples values
        elif choice == '102':
            temp_npy = "d_matrix_nominal.npy"
            file_path_npy = os.path.join(distances_folder, temp_npy)
            file_path = os.path.join(distances_folder, "nominal.npy")
            d_matrix = np.load(file_path_npy)
            dataset = np.load(file_path, allow_pickle=True)

            tot_avg_silhouette = []
            tot_perc_noise = []
            tot_clusters = []
            
            for min_samples in RANGE_MIN_SAMPLES:
                temp_silhouette, temp_noise, n_cluster, adjusted_rand = dbscan_procedure_representation(d_matrix, dataset, hide=True, eps=0.053, min_samples=min_samples, automatic_eps=True)
                tot_avg_silhouette.append(temp_silhouette)
                tot_perc_noise.append(temp_noise)
                tot_clusters.append(n_cluster)

            print("Average silhouette scores and noise percentage for different min_samples values:")
            for i, min_samples in enumerate(RANGE_MIN_SAMPLES):
                print(f"min_samples={min_samples}: {tot_avg_silhouette[i]:.3f} -> {tot_perc_noise[i]:.2f}% -> {tot_clusters[i]} clusters")

            plot_silhouette_vs_nmin(RANGE_MIN_SAMPLES, tot_avg_silhouette, tot_perc_noise)

        #Applica DBSCAN su dataset artificiale, variabili miste con 45 n_min diversi
        #Restituisce tabella con: Average silhouette scores and noise percentage for different min_samples values
        elif choice == '103':
            temp_npy = "d_matrix_mixed.npy"
            file_path_npy = os.path.join(distances_folder, temp_npy)
            file_path = os.path.join(distances_folder, "mixed.npy")
            d_matrix = np.load(file_path_npy)
            dataset = np.load(file_path, allow_pickle=True)

            tot_avg_silhouette = []
            tot_perc_noise = []
            tot_clusters = []

            for min_samples in RANGE_MIN_SAMPLES:
                temp_silhouette, temp_noise, n_cluster, adjusted_rand = dbscan_procedure_representation(d_matrix, dataset, hide=True, eps=0.2, min_samples=min_samples, automatic_eps=True)
                tot_avg_silhouette.append(temp_silhouette)
                tot_perc_noise.append(temp_noise)
                tot_clusters.append(n_cluster)

            print("Average silhouette scores and noise percentage for different min_samples values:")
            for i, min_samples in enumerate(RANGE_MIN_SAMPLES):
                print(f"min_samples={min_samples}: {tot_avg_silhouette[i]:.3f} -> {tot_perc_noise[i]:.2f}% -> {tot_clusters[i]} clusters")

            plot_silhouette_vs_nmin(RANGE_MIN_SAMPLES, tot_avg_silhouette, tot_perc_noise)

        #=====================================================================
        # COMANDO 1001: Analisi statistica robusta DBSCAN su dati ordinali
        #=====================================================================
        # Questo comando esegue 100 esperimenti indipendenti per valutare la
        # robustezza dell'algoritmo DBSCAN su dati ordinali. Ogni esperimento:
        # 1. Genera un nuovo dataset ordinale con seed casuale
        # 2. Testa 46 valori diversi di min_samples (5-50)
        # 3. Seleziona il risultato con silhouette MEDIANA (approccio robusto)
        # 4. Calcola statistiche  su tutti gli esperimenti
        elif choice == '1001':

            # Inizializzazione contatori e liste per statistiche 
            found_3_clusters = 0     # Conta esperimenti che hanno trovato esattamente 3 cluster
            noise_percentages = []   # Lista percentuali di rumore per ogni esperimento
            rand_indices = []        # Lista Adjusted Rand Index per ogni esperimento

            # LOOP PRINCIPALE: Esegue N_TRIES (100) esperimenti indipendenti
            for i in range(N_TRIES):
                
                # GENERAZIONE DATASET: Nuovo dataset per ogni esperimento
                seed = np.random.randint(0, 100000)  # Seed casuale per garantire variabilità
                print(f"Seed usato per la generazione dati: {seed}")
                
                # Genera dataset ordinale con 1000 osservazioni
                # (prime 300: cluster 0, successive 300: cluster 1, successive 300: cluster 2, ultime 100: rumore)
                d_matrix, dataset = compute_ordinal_distance(
                    os.path.join(datasets_folder, "ordinal.csv"),
                    1000,        # Numero osservazioni
                    mod=None,    # Usa configurazione default: [4]*10 + [5]*5 + [10]*5 modalità
                    seed=seed    # Seed per riproducibilità di questo specifico esperimento
                )

                # TEST PARAMETRICI: Prova 46 valori diversi di min_samples su questo dataset
                silhouettes = []  # Raccoglie silhouette score per ogni min_samples testato
                rand_list = []    # Raccoglie Adjusted Rand Index per ogni min_samples testato

                # CICLO INTERNO: Test con tutti i valori min_samples da 5 a 50
                for min_samples in RANGE_MIN_SAMPLES:
                    # Esegue DBSCAN con:
                    # - eps=None: calcola eps automaticamente con elbow method
                    # - min_samples: valore variabile da testare
                    # - hide=True: nessun output grafico
                    avg_silhouette, temp_noise, n_clusters, adjusted_rand = dbscan_procedure_representation(
                        d_matrix, dataset, eps=None, min_samples=int(min_samples), hide=True
                    )
                    silhouettes.append(avg_silhouette)  # Raccoglie silhouette (-2 se < 2 cluster)
                    rand_list.append(adjusted_rand)     # Raccoglie ARI (confronto con etichette vere)

                # SELEZIONE SILHOUETTE MEDIANA: Approccio robusto invece del "migliore"
                # Filtra solo risultati con silhouette valida (diversa da -2)
                valid_indices = [i for i, s in enumerate(silhouettes) if s != -2]
                
                if valid_indices:  # Se almeno un test ha prodotto ≥2 cluster
                    
                    # Estrae solo silhouette e ARI corrispondenti ai test validi
                    valid_silhouettes = [silhouettes[i] for i in valid_indices]
                    valid_rand_list = [rand_list[i] for i in valid_indices]
                    
                    # CALCOLO MEDIANA: Trova l'indice del valore mediano di silhouette
                    # Usa mediana invece di massimo per robustezza statistica
                    median_idx = np.argsort(valid_silhouettes)[len(valid_silhouettes)//2]
                    best_rand = valid_rand_list[median_idx]  # ARI corrispondente alla mediana
                    
                    # RICALCOLO ETICHETTE: Ottiene le etichette del clustering mediano
                    # per calcolare statistiche dettagliate (rumore, numero cluster)
                    median_min_samples = [RANGE_MIN_SAMPLES[i] for i in valid_indices][median_idx]
                    best_labels = dbscan_procedure_representation(
                        d_matrix, dataset, 
                        eps=None, 
                        min_samples=int(median_min_samples), 
                        hide=True, 
                        return_labels=True  # Restituisce solo etichette, non statistiche
                    )
                    
                    # CALCOLO STATISTICHE per questo try
                    print(f"Labels ottenute: {np.unique(best_labels)}")
                    n_clusters = len(set(best_labels)) - (1 if -1 in best_labels else 0)  # Conta cluster (esclude rumore -1)
                    
                    # Calcola percentuale di rumore per questa prova
                    perc_noise = np.sum(best_labels == -1) / len(best_labels) * 100
                    noise_percentages.append(perc_noise)  # Aggiunge alla lista aggregata
                    rand_indices.append(best_rand)        # Aggiunge ARI alla lista aggregata
                    
                    # Conta se ha trovato esattamente il numero target di cluster (3)
                    if n_clusters == N_CLUSTERS_TARGET:
                        found_3_clusters += 1
                        
                else:  # Nessun test ha prodotto cluster validi
                    print("Nessuna silhouette valida in questa prova.")
                    noise_percentages.append(np.nan)  # Valore mancante per % rumore
                    rand_indices.append(np.nan)       # Valore mancante per ARI

            # CALCOLO STATISTICHE: Riassunto di tutti i 100 esperimenti
            proportion = found_3_clusters / N_TRIES            # Proporzione esperimenti con 3 cluster
            avg_noise = np.nanmean(noise_percentages)          # Media % rumore (ignora NaN)
            median_noise = np.nanmedian(noise_percentages)     # Mediana % rumore (ignora NaN)
            avg_rand = np.nanmean(rand_indices)                # Media ARI (ignora NaN)
            median_rand = np.nanmedian(rand_indices)           # Mediana ARI (ignora NaN)

            # REPORT FINALE: Stampa risultati statistici aggregati
            print(f"Proporzione di prove con esattamente {N_CLUSTERS_TARGET} cluster (mediana silhouette): {proportion:.2f}")
            print(f"Percentuale media di rumore sulle prove (mediana silhouette): {avg_noise:.2f}%")
            print(f"Percentuale di rumore mediana (mediana silhouette): {median_noise:.2f}%")
            print(f"Adjusted Rand Index medio (mediana silhouette): {avg_rand:.3f}")
            print(f"Adjusted Rand Index mediano (mediana silhouette): {median_rand:.3f}")
        # Applica DBSCAN su dataset artificiale, variabili ordinali con 45 n_min diversi
        # Restituisce tabella con: Average silhouette scores and noise percentage for different min_samples values
        elif choice == '1002':
            n_tries = 100
            n_clusters_target = 3
            found_3_clusters = 0
            noise_percentages = []
            rand_indices = []  

            for i in range(n_tries):
                seed = np.random.randint(0, 100000)
                print(f"Seed usato per la generazione dati: {seed}")
                d_matrix, dataset = compute_nominal_distance(
                    os.path.join(datasets_folder, "nominal.csv"),
                    1000,
                    mod=None,
                    seed=seed
                )

                # Esegui DBSCAN con min_samples diversi
                min_samples_list = np.random.randint(5, 50, size=50)
                silhouettes = []
                rand_list = []      

                for min_samples in min_samples_list:
                    avg_silhouette, temp_noise, n_clusters, adjusted_rand = dbscan_procedure_representation(
                        d_matrix, dataset, eps=None, min_samples=int(min_samples), hide=True
                    )
                    silhouettes.append(avg_silhouette)
                    rand_list.append(adjusted_rand)
             

                valid_indices = [i for i, s in enumerate(silhouettes) if s != -2]
                if valid_indices:
                    valid_silhouettes = [silhouettes[i] for i in valid_indices]
                    valid_rand_list = [rand_list[i] for i in valid_indices]
                    median_idx = np.argsort(valid_silhouettes)[len(valid_silhouettes)//2]
                    best_rand = valid_rand_list[median_idx]
                    
                    median_min_samples = min_samples_list[valid_indices[median_idx]]
                    best_labels = dbscan_procedure_representation(
                        d_matrix, dataset, eps=None, min_samples=int(median_min_samples), hide=True, return_labels=True
                    )
                    
                    print(f"Labels ottenute (mediana silhouette): {np.unique(best_labels)}")
                    n_clusters = len(set(best_labels)) - (1 if -1 in best_labels else 0)
                    perc_noise = np.sum(best_labels == -1) / len(best_labels) * 100
                    noise_percentages.append(perc_noise)
                    rand_indices.append(best_rand)  
                    if n_clusters == n_clusters_target:
                        found_3_clusters += 1
                else:
                    print("Nessuna silhouette valida in questa prova.")
                    noise_percentages.append(np.nan)
                    rand_indices.append(np.nan)

            proportion = found_3_clusters / n_tries
            avg_noise = np.nanmean(noise_percentages)
            median_noise = np.nanmedian(noise_percentages)
            avg_rand = np.nanmean(rand_indices)
            median_rand = np.nanmedian(rand_indices)

            print(f"Proporzione di prove con esattamente {n_clusters_target} cluster (mediana silhouette): {proportion:.2f}")
            print(f"Percentuale media di rumore sulle prove (mediana silhouette): {avg_noise:.2f}%")
            print(f"Percentuale di rumore mediana (mediana silhouette): {median_noise:.2f}%")
            print(f"Adjusted Rand Index medio (mediana silhouette): {avg_rand:.3f}")
            print(f"Adjusted Rand Index mediano (mediana silhouette): {median_rand:.3f}")

        # Applica DBSCAN su dataset artificiale, variabili miste con 45 n_min diversi
        # Restituisce tabella con: Average silhouette scores and noise percentage for different min_samples values
        elif choice == '1003':
            n_tries = 100   
            n_clusters_target = 3  
            found_3_clusters = 0   
            noise_percentages = []
            rand_indices = []  

            for i in range(n_tries):
                seed = np.random.randint(0, 100000)  
                print(f"Seed usato per la generazione dati: {seed}")
          
                d_matrix, dataset = compute_distance_mixed(
                    os.path.join(datasets_folder),
                    1000,
                    seed=seed  
                )

                # Esegui  DBSCAN con min_samples diversi
                min_samples_list = np.random.randint(5, 50, size=50)
                silhouettes = []
                labels_list = []
                rand_list = [] # Lista per ARI di questa prova

                for min_samples in min_samples_list:
                    avg_silhouette, temp_noise, n_clusters, adjusted_rand = dbscan_procedure_representation(
                        d_matrix, dataset, eps=None, min_samples=int(min_samples), hide=True
                    )
                    silhouettes.append(avg_silhouette)
                    rand_list.append(adjusted_rand)

                # Filtra silhouette diverse da -2
                valid_indices = [i for i, s in enumerate(silhouettes) if s != -2]
                if valid_indices:
                    valid_silhouettes = [silhouettes[i] for i in valid_indices]
                    valid_rand_list = [rand_list[i] for i in valid_indices]
              
                    median_idx = np.argsort(valid_silhouettes)[len(valid_silhouettes)//2]
                    best_rand = valid_rand_list[median_idx]
                    
              
                    median_min_samples = min_samples_list[valid_indices[median_idx]]
                    best_labels = dbscan_procedure_representation(
                        d_matrix, dataset, eps=None, min_samples=int(median_min_samples), hide=True, return_labels=True
                    )
                    
                    print(f"Labels ottenute (mediana silhouette): {np.unique(best_labels)}")
                    n_clusters = len(set(best_labels)) - (1 if -1 in best_labels else 0)
             
                    perc_noise = np.sum(best_labels == -1) / len(best_labels) * 100
                    noise_percentages.append(perc_noise)
                    rand_indices.append(best_rand)  
                    if n_clusters == n_clusters_target:
                        found_3_clusters += 1
                else:
                    print("Nessuna silhouette valida in questa prova.")
                    noise_percentages.append(np.nan)
                    rand_indices.append(np.nan) 

            # Statistiche finali
            proportion = found_3_clusters / n_tries
            avg_noise = np.nanmean(noise_percentages)
            median_noise = np.nanmedian(noise_percentages)
            avg_rand = np.nanmean(rand_indices) 
            median_rand = np.nanmedian(rand_indices) 

            print(f"Proporzione di prove con esattamente {n_clusters_target} cluster (mediana silhouette): {proportion:.2f}")
            print(f"Percentuale media di rumore sulle prove (mediana silhouette): {avg_noise:.2f}%")
            print(f"Percentuale di rumore mediana (mediana silhouette): {median_noise:.2f}%")
            print(f"Adjusted Rand Index medio (mediana silhouette): {avg_rand:.3f}")
            print(f"Adjusted Rand Index mediano (mediana silhouette): {median_rand:.3f}")
        else:
            print("Scelta non valida o funzionalità non ancora implementata.")

if __name__ == "__main__":
    main()


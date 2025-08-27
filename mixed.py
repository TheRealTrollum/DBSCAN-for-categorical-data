# =========================
# SEZIONE 1: Import e Setup
# =========================
from ordinals import compute_distance as compute_ordinal_distance
from nominals import compute_distance as compute_nominal_distance
import numpy as np
import os
import pandas as pd



def compute_distance_mixed(filepath, n, seed=None):
    """
    Calcola matrice distanze per dati misti (ordinali + nominali)
    utilizzando media pesata delle due metriche
    """
    # Configurazione modalità per entrambi i tipi di variabili
    mod_nominals = [4]*10 + [5]*5 + [10]*5    # 20 variabili nominali
    mod_ordinals = [4]*10 + [5]*5 + [10]*5    # 20 variabili ordinali

    # Percorsi dei file CSV temporanei
    ordinal_csv = os.path.join(filepath, "ordinal_m.csv")
    nominal_csv = os.path.join(filepath, "nominal_m.csv")

    # Calcola distanze separate per ciascun tipo di variabile
    d_matrix_o, shuffled_dataset_o = compute_ordinal_distance(
        ordinal_csv, n, mod=mod_ordinals, seed=seed
    )
    d_matrix_n, shuffled_dataset_n = compute_nominal_distance(
        nominal_csv, n, mod=mod_nominals, seed=seed*2    # Seed diverso per variabilità
    )

    # Calcola i pesi proporzionali al numero di variabili
    n_ord = len(mod_ordinals)    # 20 variabili ordinali
    n_nom = len(mod_nominals)    # 20 variabili nominali
    total = n_ord + n_nom        # 40 variabili totali
    weight_ord = n_ord / total   # Peso 0.5 (20/40)
    weight_nom = n_nom / total   # Peso 0.5 (20/40)

    # Matrice di distanza pesata (combinazione lineare)
    d_matrix = weight_ord * d_matrix_o + weight_nom * d_matrix_n

    # Carica i due CSV, concatenali orizzontalmente e cancella i singoli
    df_ord = pd.read_csv(ordinal_csv)
    df_nom = pd.read_csv(nominal_csv)
    df_mixed = pd.concat([df_ord, df_nom], axis=1)    # Unisce colonne
    df_mixed.to_csv( os.path.join(filepath, "mixed.csv"), index=False)

    # Pulizia file temporanei
    os.remove(ordinal_csv)
    os.remove(nominal_csv)

    return d_matrix, df_mixed
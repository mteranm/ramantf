import os
import sys
import json
import random
import itertools

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from scipy.signal import savgol_filter
from BaselineRemoval import BaselineRemoval

from ramanbiolib.search import SpectraSimilaritySearch

from util import *

DATASET_DIR = "cells_mixtures"

# Load components

def load_components():
    """
    Loads and preprocesses spectral components from a database and CSV files.

    Returns:
        dict: Dictionary with keys corresponding to component names (e.g., 'dna', 'proteins'),
        and values as normalized intensity spectra truncated to 1345 elements.
    """
    database = SpectraSimilaritySearch().database
    na = np.array(database[database['component'] == 'b-dna'].iloc[0]['intensity'])
    protein = np.array(database[(database['component'] == 'ubiquitin')&(database['laser'] == 532)].iloc[0]['intensity'])
    cytochrome_c = np.array(database[(database['component'] == 'cytochrome c')&(database['laser'] == 532)].iloc[0]['intensity'])
    phospholipid = np.array(database[(database['component'] == 'l-α-phosphatidylcholine')&(database['laser'] == 532)].iloc[0]['intensity'])

    quartz = pd.read_csv("data/quartz.csv")['intensity']
    pbs = pd.read_csv("data/pbs.csv")['intensity']
    hydrogel = pd.read_csv("data/hydrogel.csv")['intensity']

    baseObj=BaselineRemoval(quartz)
    quartz_no_base = baseObj.ZhangFit(lambda_=1000)

    baseObj=BaselineRemoval(pbs)
    pbs_no_base = baseObj.ZhangFit(lambda_=100)
    pbs_smoothed = savgol_filter(pbs_no_base, 61, 2)

    components = {
        "dna": database[database['component'] == 'b-dna'].iloc[0]['intensity'][:1335+10],
        "proteins": protein[:1335+10].tolist(),
        "cytochrome_c":database[(database['component'] == 'cytochrome c')&(database['laser'] == 532)].iloc[0]['intensity'][:1335+10],
        "phospholipids": ((
            np.array(database[(database['component'] == 'l-α-phosphatidylcholine')&(database['laser'] == 532)].iloc[0]['intensity'])
            +np.array(database[(database['component'] == 'l-α-phosphatidylethanolamine')&(database['laser'] == 532)].iloc[0]['intensity'])
            
        )/2).tolist()[:1335+10],
        "quartz": ((quartz_no_base-quartz_no_base.min())/(quartz_no_base.max()-quartz_no_base.min())).tolist()[:1335+10],
        "pbs": ((pbs_smoothed-pbs_smoothed.min())/(pbs_smoothed.max()-pbs_smoothed.min())).tolist()[:1335+10],
        "hydrogel": hydrogel[:1335+10]
    }
    return components

# Mixtures generation

def min_max_norm(spectrum):
    """
    Applies min-max normalization to a spectrum.

    Args:
        spectrum: Input array.

    Returns:
        np.ndarray: Normalized array in range [0, 1].
    """
    return (spectrum - np.min(spectrum))/(np.max(spectrum) - np.min(spectrum))

def random_shift(spectrum, max_shift=5):
    """
    Randomly shifts a spectrum left or right within a maximum range.

    Args:
        spectrum: Input spectrum.
        max_shift: Maximum shift allowed. Defaults to 5.

    Returns:
        np.ndarray: Shifted spectrum of fixed length.
    """
    shift = np.random.randint(0, max_shift+1)
    right =  np.random.randint(0, 2)
    if right:
        return spectrum[max_shift+shift:1335+shift+max_shift]
    else:
        return spectrum[len(spectrum)-shift-1335-max_shift:len(spectrum)-shift-max_shift]

def generate_mixture_spectrum(concentrations, spectrums, snr=30):
    """
    Generates a synthetic mixture spectrum from weighted components.

    Args:
        concentrations: Weights for each component.
        spectrums: List of individual component spectra.
        snr: Signal-to-noise ratio. Defaults to 30.

    Returns:
        np.ndarray: Combined and baseline-augmented spectrum.
    """
    spectrum = np.sum(concentrations*np.array([ random_noise(random_shift(s, max_shift=5), snr=snr) for s in spectrums]).transpose(), axis=1)
    coef = np.random.uniform(0.000000001, 0.00000005)
    bias = np.random.uniform(0, 0.1)
    baseline = coef * (np.arange(0, 1335) - 1335) ** 2 + bias
    return spectrum + baseline

def generate_sample_random_abundances(components):
    """
    Randomly generates a component abundance profile for a synthetic sample.

    Args:
        components: Dictionary of available components.

    Returns:
        dict: Dictionary of component abundances with zero for unused ones.
    """
    background_size = np.random.choice([1, 2, 3])
    mixture_size = np.random.choice([background_size+1, background_size+2, background_size+3, background_size+4], p=[0.1, 0.2, 0.3, 0.4])
    abundances_limits = {
        "dna": (0.03, 1),
        "proteins": (0.03, 1),
        "cytochrome_c": (0.03, 1),
        "phospholipids": (0.03, 1),
        "quartz": (0.03, 1),
        "pbs": (0.03, 1),
        "hydrogel": (0.03, 1),
    }   
    selected_components = list(np.random.choice(["quartz", "pbs", "hydrogel"], size=background_size, replace=False))
    selected_components.extend(np.random.choice([ v for v in components.keys() if v not in ["quartz", "pbs", "hydrogel"]], size=mixture_size-background_size, replace=False))
    sample_abundances = { klass:np.random.uniform(*v)*(1 if klass in selected_components else 0) 
                         for klass, v in abundances_limits.items()}
    return sample_abundances

def generate_abudnances_df(components):
    """
    Creates a DataFrame containing random abundances for synthetic mixtures.

    Args:
        components: Dictionary of component spectra.

    Returns:
        pd.DataFrame: DataFrame with mixture ID, partition, mixture size, and abundances.
    """
    abundances = generate_sample_random_abundances(components)
    mixtures_df_rows = []
    for i in range(1100000):
        abundances = generate_sample_random_abundances(components)
        mxiture_size = len(np.where(np.array(list(abundances.values())) > 0)[0])
        abundances['mixture_id'] = i
        abundances['partition'] = int(i/5000)
        abundances['mixture_size'] = mxiture_size
        mixtures_df_rows.append(abundances)
    return pd.DataFrame(mixtures_df_rows)

def generate_spectra_mixtures(phase, components):
    """
    Generates and saves spectra for all mixtures in a given dataset phase.

    Args:
        phase: Phase name (e.g., 'train', 'val').
        components: Dictionary of component spectra.
    """
    dataset = pd.read_csv(f"dataset/{DATASET_DIR}/cell_mixtures_dataset_labels_{phase}.csv")
    for partition in range(dataset['partition'].max()+1):
        print(f"partition: {partition}")
        mixture_spectra = []
        mixtures_df_part = dataset[dataset['partition'] == partition]
        for index, row in mixtures_df_part.iterrows():
            concentrations = row.drop(["mixture_id", "partition", "mixture_size"]).to_numpy()
            spectrums = [components[k][:1335+10] for k in ['dna', 'proteins', 'cytochrome_c', 'phospholipids','quartz', 'pbs', 'hydrogel']]
            mixture_spectrum = generate_mixture_spectrum(concentrations, spectrums, snr=np.random.uniform(15, 30))
            mixture_row_dict = { "partition": partition, "mixture_id": row['mixture_id'], "intensity": [ float(f"{v:.4f}") for v in mixture_spectrum.tolist()]}
            mixture_spectra.append(mixture_row_dict)

        (
            pd.DataFrame(mixture_spectra)
            .to_parquet(f"dataset/{DATASET_DIR}/spectra_{phase}/cell_mixtures_dataset_part_{partition}.parquet", index=False)
        )

def generate_dataset(mixtures_df, components):
    """
    Splits mixture labels into train/validation sets and generates associated spectra.

    Args:
        mixtures_df (pd.DataFrame): DataFrame containing mixture metadata.
        components (dict): Dictionary of component spectra.
    """
    mixtures_df = mixtures_df[['mixture_id', 'partition', 'dna', 'proteins', 'cytochrome_c', 'phospholipids', 'quartz', 'pbs', 'hydrogel', 'mixture_size']]
    X_train, X_validation, y_train, y_validation  = train_test_split(mixtures_df['mixture_id'], mixtures_df['mixture_id'].to_numpy(), test_size=0.1, random_state=42)
    mixtures_df[mixtures_df['mixture_id'].isin(y_train)].to_csv(f"dataset/{DATASET_DIR}/cell_mixtures_dataset_labels_train.csv", index=False)
    mixtures_df[mixtures_df['mixture_id'].isin(y_validation)].to_csv(f"dataset/{DATASET_DIR}/cell_mixtures_dataset_labels_val.csv", index=False)
    generate_spectra_mixtures('train', components)
    generate_spectra_mixtures('val', components)

# Normalization

def calculate_min_max_for_phase(phase, total_min_v, total_max_v):
    """
    Calculates global min and max intensity values for a dataset phase.

    Args:
        phase: Dataset phase ('train' or 'val').
        total_min_v: Current global minimum.
        total_max_v: Current global maximum.

    Returns:
        tuple: Updated (min, max) values.
    """
    for filename in os.listdir(f"dataset/{DATASET_DIR}/spectra_{phase}"):
        part_df = pd.read_parquet(f"dataset/{DATASET_DIR}/spectra_{phase}/{filename}")
        min_v = np.array([ v.tolist() for v in part_df['intensity'].tolist()]).min()
        max_v = np.array([ v.tolist() for v in part_df['intensity'].tolist()]).max()
        total_min_v = min_v if min_v < total_min_v else total_min_v
        total_max_v = max_v if max_v > total_max_v else total_max_v
    return total_min_v, total_max_v

def update_spectra_for_phase(phase, total_min_v, total_max_v):
    """
    Applies min-max normalization to all spectra in a dataset phase.

    Args:
        phase: Dataset phase ('train' or 'val').
        total_min_v: Global minimum for normalization.
        total_max_v: Global maximum for normalization.
    """
    for filename in os.listdir(f"dataset/{DATASET_DIR}/spectra_{phase}"):
        part_df = pd.read_parquet(f"dataset/{DATASET_DIR}/spectra_{phase}/{filename}")
        part_df['intensity'] = part_df['intensity'].apply(lambda x: (x-total_min_v)/(total_max_v-total_min_v))
        part_df.to_parquet(f"dataset/{DATASET_DIR}/spectra_{phase}/{filename}", index=False)

def normalize_dataset():
    """
    Normalizes the entire dataset by calculating global min/max values
    and applying min-max normalization to all spectra.
    """
    # Calculate min/max values
    total_min_v = 1
    total_max_v = 0
    total_min_v, total_max_v = calculate_min_max_for_phase('val', total_min_v, total_max_v)
    total_min_v, total_max_v = calculate_min_max_for_phase('train', total_min_v, total_max_v)

    # Normalize dataset
    update_spectra_for_phase('val', total_min_v, total_max_v)
    update_spectra_for_phase('train', total_min_v, total_max_v)


def build_dataset():
    """
    End-to-end pipeline to create, split, and normalize a synthetic spectral dataset.
    """
    components = load_components()
    mixtures_df = generate_abudnances_df(components)
    generate_dataset(mixtures_df, components)
    normalize_dataset()

if __name__ == "__main__":
    build_dataset()
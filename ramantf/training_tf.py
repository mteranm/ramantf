import os
import sys
import time
import json
import numpy as np
import pandas as pd

from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import Dataset, DataLoader

from einops import rearrange
from einops.layers.torch import Rearrange

import models
from models import *

from util import *

## Configuration

BATCH_SIZE = 64
NUM_WORKERS = 0
models.DROPOUT_PROB = 0.3
SPECTRA_SIZE = 1335
TARGET_INDEXES = {"dna": 2, "prot": 3, "cyto": 4, "phos": 5}

DATASET_DIR = "breast_cancer_cells_mixtures"

class RamanMixtureDataset(Dataset):
    def __init__(self, phase, transform=None):
        self.spectra_dir = f"spectra_{phase}"
        self.dataset_labels = pd.read_csv(
            f"dataset/{DATASET_DIR}/cell_mixtures_dataset_labels_{phase}.csv"
        )
        self.dataset_labels = (
            self.dataset_labels.sort_values("partition")
            if phase == "train"
            else self.dataset_labels.sort_values("partition")
        )
        self.partition = 0
        self.spectra_df = pd.read_parquet(
            f"dataset/{DATASET_DIR}/{self.spectra_dir}/cell_mixtures_dataset_part_{self.partition}.parquet"
        )
        self.transform = transform
        self.dataset_size = len(self.dataset_labels)

    def __len__(self):
        return self.dataset_size

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        partition = self.dataset_labels.iloc[idx, 1]
        if partition != self.partition:
            self.partition = partition
            self.spectra_df = pd.read_parquet(
                f"dataset/{DATASET_DIR}/{self.spectra_dir}/cell_mixtures_dataset_part_{self.partition}.parquet"
            )

        mixture_id = self.dataset_labels.iloc[idx, 0]
        spectrum_row = self.spectra_df[self.spectra_df["mixture_id"] == mixture_id]
        spectrum = np.array(
            [
                spectrum_row["intensity"].iloc[0]
            ][:SPECTRA_SIZE]
        )
        specturm_pert = np.array(
            [
                random_noise(
                    spectrum_row["intensity"].iloc[0], snr=np.random.uniform(16, 19)
                )
            ][:SPECTRA_SIZE]
        )

        abundances = np.array(
            [
                self.dataset_labels.iloc[idx, TARGET_INDEXES["dna"]],
                self.dataset_labels.iloc[idx, TARGET_INDEXES["prot"]],
                self.dataset_labels.iloc[idx, TARGET_INDEXES["cyto"]],
                self.dataset_labels.iloc[idx, TARGET_INDEXES["phos"]],
            ]
        ).astype(float)
        sample = {
            "inputs": spectrum,
            "inputs_pert": specturm_pert,
            "abundances": abundances,
        }
        if self.transform:
            sample = self.transform(sample)

        return sample


## Training run
runtime = datetime.fromtimestamp(int(time.time())).strftime("%Y%m%d_%H%M")
model_dir = f"breast_cancer_cells_quantification_tf_{runtime}"
os.mkdir(f"models/{model_dir}")
best_model_params_path = f"models/{model_dir}/brest_cancer_tf_quantification_model"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)

# Load dataset
transformed_datasets = {
    phase: RamanMixtureDataset(phase=phase) for phase in ["train", "val"]
}
dataloaders = {
    phase: DataLoader(
        transformed_datasets[phase],
        batch_size=BATCH_SIZE if phase == "train" else 2 * BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
    for phase in ["train", "val"]
}
dataset_sizes = {phase: len(transformed_datasets[phase]) for phase in ["train", "val"]}
print(dataset_sizes)

# Instantiate the model and optimizer
model = RamanTF(
    seq_len=SPECTRA_SIZE,
    channels=1,
    patch_size=15,
    num_classes=4,
    dim=128,
    depth=4,
    heads=8,
    mlp_dim=512,
).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-5)
exp_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)

# Cross-entropy loss function
criterion = torch.nn.MSELoss()

print(model)

# Training
model, epochs_loss, best_loss, best_epoch = train(
    best_model_params_path,
    model,
    model_dir,
    device,
    dataloaders,
    dataset_sizes,
    criterion,
    optimizer,
    exp_lr_scheduler,
    num_epochs=20,
)

## Results

results = []
for phase in epochs_loss.keys():
    phase_results = pd.json_normalize(epochs_loss[phase])
    phase_results["phase"] = phase
    results.append(phase_results)
results_df = pd.concat(results)
results_df.to_csv(f"models/{model_dir}/results.csv", index=False)

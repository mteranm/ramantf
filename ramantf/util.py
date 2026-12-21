"""
Training util functions
"""

import time
import torch
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

def interpolate_spectra(y, spectra_size):
    """
    Resamples a 1D spectrum to a target length using linear interpolation.

    Args:
        y: Original 1D spectrum.
        spectra_size: Desired output size of the resampled spectrum.

    Returns:
        np.ndarray: Interpolated spectrum of length `spectra_size`.
    """
    x = np.array(list(range(len(y))))
    x_new = np.linspace(x.min(), x.max(), spectra_size)
    interp_func = interp1d(x, y)
    return interp_func(x_new)

def random_noise(arr, snr=20):
    """
    Applies additive white Gaussian noise to a spectrum.

    Args:
        arr: Input spectrum.
        snr: Signal-to-noise ratio in dB. Defaults to 20.

    Returns:
        np.ndarray: Noisy spectrum.
    """
    NOISE_FACTOR = 1 / (10 ** (snr / 10))
    return arr + np.random.normal(0, NOISE_FACTOR, len(arr))

def train(
    best_model_params_path,
    model,
    model_dir,
    device,
    dataloaders,
    dataset_sizes,
    criterion,
    optimizer,
    scheduler,
    num_epochs=25,
):
    """
    Trains a PyTorch model with consistency regularization.

    Args:
        best_model_params_path: Path to save the best-performing model parameters.
        model: The neural network model to train.
        model_dir: Directory name for storing results and models.
        device: Device to train on (CPU or GPU).
        dataloaders: Dictionary with 'train' and 'val' DataLoaders.
        dataset_sizes: Dictionary with dataset sizes for each phase.
        criterion: Loss function.
        optimizer: Optimizer.
        scheduler: Learning rate scheduler.
        num_epochs: Number of training epochs. Defaults to 25.

    Returns:
        tuple:
            model (torch.nn.Module): Trained model loaded with best weights.
            epochs_loss (dict): Loss values recorded for each epoch and phase.
            best_loss (float): Best validation loss achieved.
            best_epoch (int): Epoch number where best model was found.
    """
    since = time.time()
    torch.save(model.state_dict(), best_model_params_path)
    best_loss = 1000000
    best_epoch = 0
    epochs_loss = {"train": [], "val": []}
    for epoch in range(num_epochs):
        print(f"Epoch {epoch}/{num_epochs - 1}", flush=True)
        print("-" * 10)
        # Each epoch has a training and validation phase
        for phase in ["train", "val"]:
            since_epoch = time.time()
            if phase == "train":
                model.train()  # Set model to training mode
            else:
                model.eval()  # Set model to evaluate mode
            running_loss = 0.0
            running_target_loss = 0.0
            running_cons_loss = 0.0
            running_dna_loss = 0.0
            running_dna_target_loss = 0.0
            running_dna_cons_loss = 0.0
            running_prot_loss = 0.0
            running_prot_target_loss = 0.0
            running_prot_cons_loss = 0.0
            running_cyto_loss = 0.0
            running_cyto_target_loss = 0.0
            running_cyto_cons_loss = 0.0
            running_phos_loss = 0.0
            running_phos_target_loss = 0.0
            running_phos_cons_loss = 0.0
            max_batch = len(dataloaders[phase])
            # Iterate over data.
            for i_batch, sample_batched in enumerate(dataloaders[phase]):
                if i_batch % 500 == 0:
                    print(f"Batch {i_batch}/{max_batch} ...")
                inputs = sample_batched["inputs"].to(device).float()
                inputs_pert = sample_batched["inputs_pert"].to(device).float()
                abundances = sample_batched["abundances"].to(device).float()
                # zero the parameter gradients
                optimizer.zero_grad()
                # forward
                # track history if only in train
                with torch.set_grad_enabled(phase == "train"):
                    out = model(inputs)
                    if isinstance(out, tuple):
                        outputs, _ = out
                    else:
                        outputs = out

                    out_pert = model(inputs_pert)
                    if isinstance(out_pert, tuple):
                        outputs_pert, _ = out_pert
                    else:
                        outputs_pert = out_pert
                    loss_target = criterion(outputs, abundances)
                    loss_pert = criterion(outputs_pert, outputs)
                    alpha_pert = 0.2
                    loss = loss_target + alpha_pert * loss_pert
                    loss_dna_target = criterion(outputs[:, 0], abundances[:, 0])
                    loss_dna_pert = criterion(outputs_pert[:, 0], outputs[:, 0])
                    loss_dna = loss_dna_target + alpha_pert * loss_dna_pert
                    loss_prot_target = criterion(outputs[:, 1], abundances[:, 1])
                    loss_prot_pert = criterion(outputs_pert[:, 1], outputs[:, 1])
                    loss_prot = loss_prot_target + alpha_pert * loss_prot_pert
                    loss_cyto_target = criterion(outputs[:, 2], abundances[:, 2])
                    loss_cyto_pert = criterion(outputs_pert[:, 2], outputs[:, 2])
                    loss_cyto = loss_cyto_target + alpha_pert * loss_cyto_pert
                    loss_phos_target = criterion(outputs[:, 3], abundances[:, 3])
                    loss_phos_pert = criterion(outputs_pert[:, 3], outputs[:, 3])
                    loss_phos = loss_phos_target + alpha_pert * loss_phos_pert
                    # backward + optimize only if in training phase
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                # statistics
                running_loss += loss.item() * inputs.size(0)
                running_target_loss += loss_target.item() * inputs.size(0)
                running_cons_loss += loss_pert.item() * inputs.size(0)
                running_dna_loss += loss_dna.item() * inputs.size(0)
                running_dna_target_loss += loss_dna_target.item() * inputs.size(0)
                running_dna_cons_loss += loss_dna_pert.item() * inputs.size(0)
                running_prot_loss += loss_prot.item() * inputs.size(0)
                running_prot_target_loss += loss_prot_target.item() * inputs.size(0)
                running_prot_cons_loss += loss_prot_pert.item() * inputs.size(0)
                running_cyto_loss += loss_cyto.item() * inputs.size(0)
                running_cyto_target_loss += loss_cyto_target.item() * inputs.size(0)
                running_cyto_cons_loss += loss_cyto_pert.item() * inputs.size(0)
                running_phos_loss += loss_phos.item() * inputs.size(0)
                running_phos_target_loss += loss_phos_target.item() * inputs.size(0)
                running_phos_cons_loss += loss_phos_pert.item() * inputs.size(0)
            if phase == "train":
                scheduler.step()
            epoch_loss = np.sqrt(running_loss / dataset_sizes[phase])
            epoch_target_loss = np.sqrt(running_target_loss / dataset_sizes[phase])
            epoch_cons_loss = np.sqrt(running_cons_loss / dataset_sizes[phase])
            epoch_dna_loss = np.sqrt(running_dna_loss / dataset_sizes[phase])
            epoch_dna_target_loss = np.sqrt(
                running_dna_target_loss / dataset_sizes[phase]
            )
            epoch_dna_cons_loss = np.sqrt(running_dna_cons_loss / dataset_sizes[phase])
            epoch_prot_loss = np.sqrt(running_prot_loss / dataset_sizes[phase])
            epoch_prot_target_loss = np.sqrt(
                running_prot_target_loss / dataset_sizes[phase]
            )
            epoch_prot_cons_loss = np.sqrt(
                running_prot_cons_loss / dataset_sizes[phase]
            )
            epoch_cyto_loss = np.sqrt(running_cyto_loss / dataset_sizes[phase])
            epoch_cyto_target_loss = np.sqrt(
                running_cyto_target_loss / dataset_sizes[phase]
            )
            epoch_cyto_cons_loss = np.sqrt(
                running_cyto_cons_loss / dataset_sizes[phase]
            )
            epoch_phos_loss = np.sqrt(running_phos_loss / dataset_sizes[phase])
            epoch_phos_target_loss = np.sqrt(
                running_phos_target_loss / dataset_sizes[phase]
            )
            epoch_phos_cons_loss = np.sqrt(
                running_phos_cons_loss / dataset_sizes[phase]
            )

            epochs_loss[phase].append(
                {
                    "epoch": epoch,
                    "loss": epoch_loss,
                    "target_loss": epoch_target_loss,
                    "consistency_loss": epoch_cons_loss,
                    "loss_dna": epoch_dna_loss,
                    "target_dna_loss": epoch_dna_target_loss,
                    "consistency_dna_loss": epoch_dna_cons_loss,
                    "loss_prot": epoch_prot_loss,
                    "target_prot_loss": epoch_prot_target_loss,
                    "consistency_prot_loss": epoch_prot_cons_loss,
                    "loss_cyto": epoch_cyto_loss,
                    "target_cyto_loss": epoch_cyto_target_loss,
                    "consistency_cyto_loss": epoch_cyto_cons_loss,
                    "loss_phos": epoch_phos_loss,
                    "target_phos_loss": epoch_phos_target_loss,
                    "consistency_phos_loss": epoch_phos_cons_loss,
                }
            )
            time_elapsed = time.time() - since
            time_elapsed_epoch = time.time() - since_epoch
            print(
                f"{phase} Loss: {epoch_loss:.4f}, Target loss: {epoch_target_loss:.4f}, Consist loss: {epoch_cons_loss:.4f} ({time_elapsed_epoch // 60:.0f}m {time_elapsed_epoch % 60:.0f}s)({time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s)"
            )
            # deep copy the model
            if phase == "val" and epoch_loss < best_loss:
                best_loss = epoch_loss
                best_epoch = epoch
                torch.save(model.state_dict(), best_model_params_path)
            phase_results = pd.json_normalize(
                [
                    {
                        "epoch": epoch,
                        "loss": epoch_loss,
                        "target_loss": epoch_target_loss,
                        "consistency_loss": epoch_cons_loss,
                        "loss_dna": epoch_dna_loss,
                        "target_dna_loss": epoch_dna_target_loss,
                        "consistency_dna_loss": epoch_dna_cons_loss,
                        "loss_prot": epoch_prot_loss,
                        "target_prot_loss": epoch_prot_target_loss,
                        "consistency_prot_loss": epoch_prot_cons_loss,
                        "loss_cyto": epoch_cyto_loss,
                        "target_cyto_loss": epoch_cyto_target_loss,
                        "consistency_cyto_loss": epoch_cyto_cons_loss,
                        "loss_phos": epoch_phos_loss,
                        "target_phos_loss": epoch_phos_target_loss,
                        "consistency_phos_loss": epoch_phos_cons_loss,
                    }
                ]
            )
            phase_results["phase"] = phase
            phase_results.to_csv(
                f"models/{model_dir}/results.csv",
                mode="a",
                index=False,
                header=True if epoch == 0 and phase == "train" else False,
            )

    time_elapsed = time.time() - since
    print(f"Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
    print(f"Best val loss: {best_loss:4f}")
    print(f"Best epoch: {best_epoch}")
    print(model_dir)
    # load best model weights
    model.load_state_dict(torch.load(best_model_params_path))
    return model, epochs_loss, best_loss, best_epoch
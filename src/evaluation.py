import os
import torch
import numpy as np
from sklearn.metrics import roc_curve, auc
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import json
import matplotlib.pyplot as plt


def calculate_eer(distances, labels):
    scores = -np.array(distances)
    y_true = np.array(labels)
    
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)
    
    try:
        eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
        optimal_threshold = -float(interp1d(fpr, thresholds)(eer))
    except Exception:
        fnr = 1.0 - tpr
        eer_index = np.argmin(np.absolute(fnr - fpr))
        eer = (fpr[eer_index] + fnr[eer_index]) / 2.0
        optimal_threshold = -thresholds[eer_index]
    
    return {
        "EER": float(eer),
        "AUC": float(roc_auc),
        "Threshold": float(optimal_threshold)
    }


def to_device(inputs, device):
    return {k: v.to(device) for k, v in inputs.items()}

def pair_loss(model, batch, criterion, device):
    inputs_1, inputs_2, labels = batch
    distances = model(to_device(inputs_1, device), to_device(inputs_2, device))
    return criterion(distances, labels.to(device))


def evaluate_siamese_network(model, dataloader, device):
    model.eval()
    all_distances, all_labels = [], []

    with torch.no_grad():
        for inputs_1, inputs_2, labels in dataloader:
            distances = model(to_device(inputs_1, device), to_device(inputs_2, device))
            all_distances.extend(distances.cpu().numpy())
            all_labels.extend(labels.numpy())

    return calculate_eer(all_distances, all_labels), all_distances, all_labels


def train_model(model, train_loader, criterion, optimizer, epochs, device, annealing=True, compute_loss=pair_loss):
    epoch_losses = []

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(epochs):
        train_loader.dataset.set_epoch(epoch)
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            loss = compute_loss(model, batch, criterion, device)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        epoch_losses.append(avg_loss)

        if annealing:
            scheduler.step()

    return epoch_losses


def save_model(model, metrics, hyperparameters, save_directory):   
    os.makedirs(save_directory, exist_ok=True)
    
    weights_path = os.path.join(save_directory, "model_weights.pth")
    torch.save(model.state_dict(), weights_path)
    
    summary = {
        "hyperparameters": hyperparameters,
        "results": metrics
    }
    
    summary_path = os.path.join(save_directory, "experiment_summary.json")
    with open(summary_path, "w") as json_file:
        json.dump(summary, json_file, indent=4)
        
    print(f"Experiment saved to: {save_directory}")
    return save_directory


def print_results(metrics):
    eer = metrics["EER"]
    optimal_threshold = metrics["Threshold"]

    print(f'EER = {eer*100:.2f}%')
    print(f'Threshold = {optimal_threshold:.3f}')

def plot_results(distances, labels, metrics, save_path):
    distances = np.array(distances)
    labels = np.array(labels)
    
    eer = metrics["EER"]
    optimal_threshold = metrics["Threshold"]
    
    fpr, tpr, roc_thresholds = roc_curve(labels, -distances)
    frr = 1.0 - tpr
    
    actual_thresholds = -roc_thresholds 
    actual_thresholds = actual_thresholds[1:]
    fpr = fpr[1:]
    frr = frr[1:]

    _, ax = plt.subplots(figsize=(7, 5))

    ax.plot(actual_thresholds, fpr, label='FAR', color='red', linewidth=2)
    ax.plot(actual_thresholds, frr, label='FRR', color='blue', linewidth=2)
    
    ax.plot(optimal_threshold, eer, 'ko', markersize=8, label=f'EER: {eer:.2%}')
    ax.axvline(optimal_threshold, color='black', linestyle='--', alpha=0.5)
    ax.axhline(eer, color='black', linestyle='--', alpha=0.5)

    ax.set_title('FAR / FRR vs. Threshold')
    ax.set_xlabel('Threshold')
    ax.set_ylabel('Error Rate')
    ax.set_xlim([max(0, np.min(actual_thresholds)), np.max(actual_thresholds)])
    ax.set_ylim([0, max(max(fpr), max(frr)) + 0.1])
    ax.legend()
    ax.grid(True, alpha=0.3)
   
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.close()

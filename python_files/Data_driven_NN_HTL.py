# Author: Youba Abed
import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Optimizer
import copy
import optuna  # hyperparameter optimization for the MLP-based methods and their competitors
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from python_files.utils import *

# ============================================================================ #
#  Metric columns (SAME as the Bayesian HTL method): 4 metrics x train/val/test
#  + val_loss (relative MSE on the validation fold, i.e. CustomLoss).
# ============================================================================ #
METRIC_COLUMNS = [
    "MAE_train", "RMSE_train", "MAPE_train", "R2_train",
    "MAE_val",   "RMSE_val",   "MAPE_val",   "R2_val",
    "MAE_test",  "RMSE_test",  "MAPE_test",  "R2_test",
    "val_loss",
]


def _to_np(a):
    """Tensor or array -> flat numpy float array."""
    if torch.is_tensor(a):
        return a.detach().cpu().numpy().ravel().astype(float)
    return np.asarray(a, dtype=float).ravel()


def nn_metrics(y_true, y_pred):
    """Four regression metrics (MAE, RMSE, MAPE, R2) for a split."""
    yt, yp = _to_np(y_true), _to_np(y_pred)
    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err) / np.abs(yt)) * 100.0)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}


# ============================================================================ #
#  TransferNN — now carries the StandardScaler statistics and produces a
#  PHYSICALLY-CONSTRAINED output.
#
#  * Hidden layers use tanh (smooth, good for autograd) instead of ReLU.
#  * No activation on the final layer: it outputs raw "logits".
#  * The scaler mean/scale of the y0 feature (input column 4, the inlet
#    nitrogen N0/N_eq) are stored as buffers so the de-normalized y0 can be
#    recovered inside forward.
#  * Output: y_pred = y0 * exp(-softplus(logits)), so softplus(logits) > 0
#    forces exp(-.) in (0, 1) and therefore 0 < y_pred < y0 — the outlet
#    nitrogen is positive and below the inlet nitrogen, by construction.
# ============================================================================ #
class TransferNN(nn.Module):
    """
    Args:
        input_dim: number of input features.
        hidden_layers_config: list of hidden-layer widths.
        output_dim: output width (1).
        scaler_mean, scaler_scale: StandardScaler.mean_/scale_ of the feature
            matrix this network is fed (as tensors). Only the y0 slice (index 4)
            is kept, to de-normalize y0 inside forward.
        dtype: tensor dtype (default float64).
    """
    def __init__(self, input_dim, hidden_layers_config, output_dim,
                 scaler_mean, scaler_scale, dtype=torch.float64):
        super(TransferNN, self).__init__()
        layers = []
        prev_units = input_dim

        # y0 is feature index 4 (inlet nitrogen); keep its scaler stats as buffers
        # so they move with the module (.to(device)) and are saved in the state_dict.
        self.register_buffer('scaler_mean_y0', scaler_mean[4:5].clone().detach())
        self.register_buffer('scaler_scale_y0', scaler_scale[4:5].clone().detach())

        for units in hidden_layers_config:
            layer = nn.Linear(prev_units, units, dtype=dtype)
            layers.append(layer)
            layers.append(nn.Tanh())        # smooth activation for autograd
            prev_units = units

        # Final linear layer, NO activation (raw logits).
        final_layer = nn.Linear(prev_units, output_dim, dtype=dtype)
        layers.append(final_layer)

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        x = x.to(next(self.parameters()).dtype)
        logits = self.model(x)

        # De-normalize y0 from the (standardized) input column 4.
        y_0 = x[:, 4:5] * self.scaler_scale_y0 + self.scaler_mean_y0

        # softplus(logits) > 0  ->  exp(-softplus) in (0, 1)  ->  0 < y_pred < y0.
        y_pred = y_0 * torch.exp(-torch.nn.functional.softplus(logits))
        return y_pred


# ============================================================================ #
#  Layer-freezing helpers (unchanged).
# ============================================================================ #
def freeze_last_n_layers(net, n_layers):
    """Freeze the last n Linear layers."""
    linear_layers = [m for m in net.modules() if isinstance(m, nn.Linear)]
    for i in range(len(linear_layers) - n_layers, len(linear_layers)):
        if i >= 0:
            for param in linear_layers[i].parameters():
                param.requires_grad = False
    return net


def freeze_first_n_layers(net, n_layers):
    """Freeze the first n Linear layers."""
    linear_layers = [m for m in net.modules() if isinstance(m, nn.Linear)]
    for i in range(min(n_layers, len(linear_layers))):
        for param in linear_layers[i].parameters():
            param.requires_grad = False
    return net


def freeze_first_n_layers_keep_tire(net, n_layers, tire_feature_idx=7):
    """Freeze the first n layers but keep the Tire input weights (col 7) trainable."""
    linear_layers = [m for m in net.modules() if isinstance(m, nn.Linear)]
    for i in range(min(n_layers, len(linear_layers))):
        layer = linear_layers[i]
        if i == 0:
            layer.weight.requires_grad = True

            def selective_grad_hook(grad):
                grad_masked = torch.zeros_like(grad)
                grad_masked[:, tire_feature_idx] = grad[:, tire_feature_idx]
                return grad_masked

            layer.weight.register_hook(selective_grad_hook)
            layer.bias.requires_grad = False
        else:
            for param in layer.parameters():
                param.requires_grad = False
    return net


# ============================================================================ #
#  Training routines (unchanged logic).
# ============================================================================ #
def train_NN(model, data_loader, X_val, y_val, optimizer, scheduler, criterion, epochs=500):
    """Train with early stopping on the validation loss."""
    patience = 30
    best_val_loss = float('1e100')
    epochs_no_improve = 0
    model.train()
    for epoch in range(epochs):
        for target_data, target_labels in data_loader:
            optimizer.zero_grad()
            target_output = model(target_data)
            loss_target = criterion(target_output, target_labels)
            loss_target.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()
        model.train()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_model_wts = copy.deepcopy(model.state_dict())
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f'Early stopping at epoch {epoch + 1}')
                break
    model.load_state_dict(best_model_wts)
    return model


def train_phase_DHTLM(source_net, target_net, source_loader, target_loader,
                      optimizer_source, optimizer_target, scheduler_source, scheduler_target, criterion,
                      gamma, N_2, X_val_target, y_val_target, epochs=1000):
    """Two-phase DHTLM training (joint + L2 coupling, then frozen fine-tune)."""
    patience = 30
    best_val_loss = float('1e100')
    epochs_no_improve = 0
    source_net.train()
    target_net.train()

    for epoch in range(epochs):
        for (source_data, source_labels), (target_data, target_labels) in zip(source_loader, target_loader):
            optimizer_source.zero_grad()
            optimizer_target.zero_grad()

            loss_source = criterion(source_net(source_data), source_labels)
            loss_target = criterion(target_net(target_data), target_labels)

            source_params = list(source_net.parameters())
            target_params = list(target_net.parameters())
            l2_reg = sum(
                torch.norm(source_params[-(2 * i)] - target_params[-(2 * i)], p=2) ** 2
                + torch.norm(source_params[-(2 * i) + 1] - target_params[-(2 * i) + 1], p=2) ** 2
                for i in range(1, N_2 + 1)
            )

            total_loss = loss_source + loss_target + (gamma / 2) * l2_reg
            total_loss.backward()
            optimizer_source.step()
            optimizer_target.step()
        scheduler_source.step()
        scheduler_target.step()

        # Phase 2: frozen fine-tune of the target
        target_net.train()
        for param in source_net.parameters():
            param.requires_grad = False
        target_params = list(target_net.parameters())
        for i, param in enumerate(target_params):
            if i >= len(target_params) - (2 * N_2):
                param.requires_grad = False
        for target_data, target_labels in target_loader:
            optimizer_source.zero_grad()
            optimizer_target.zero_grad()
            loss_target_phase2 = criterion(target_net(target_data), target_labels)
            loss_target_phase2.backward()
            optimizer_target.step()
        for param in source_net.parameters():
            param.requires_grad = True
        for param in target_net.parameters():
            param.requires_grad = True

        target_net.eval()
        with torch.no_grad():
            val_loss = criterion(target_net(X_val_target), y_val_target).item()
        target_net.train()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            source_model_wts = copy.deepcopy(source_net.state_dict())
            best_model_wts = copy.deepcopy(target_net.state_dict())
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f'Early stopping at epoch {epoch + 1}')
                break

    source_net.load_state_dict(source_model_wts)
    target_net.load_state_dict(best_model_wts)
    return source_net, target_net


def initialize_target_from_source(source_net, target_net):
    """Copy source weights into target; the first layer gets one extra input column."""
    with torch.no_grad():
        for i, (source_layer, target_layer) in enumerate(zip(source_net.model, target_net.model)):
            if isinstance(source_layer, nn.Linear) and isinstance(target_layer, nn.Linear):
                if i == 0:
                    target_layer.weight[:, :-1].copy_(source_layer.weight)
                    nn.init.kaiming_normal_(target_layer.weight[:, -1:])
                    target_layer.bias.copy_(source_layer.bias)
                else:
                    target_layer.weight.copy_(source_layer.weight)
                    target_layer.bias.copy_(source_layer.bias)
    return target_net


# ============================================================================ #
#  Unified objective — now:
#    * passes the scaler stats to every TransferNN (source + target),
#    * fits a fresh StandardScaler per target fold,
#    * reports the full Bayesian-HTL metric set (4 metrics x train/val/test + val_loss).
#
#  New args vs the old version:
#    scaler_mean_source, scaler_scale_source : tensors (source StandardScaler
#       stats), used by every source network (source_net_init and DHTLM source).
# ============================================================================ #
def objective_unified(trial, method, X_train_source, y_train_source, X_val_source, y_val_source,
                      X_test_source, y_test_source, X_train_target, y_train_target, X_test_target,
                      y_test_target, criterion, train_dir, base_index, train_size, index_name, device,
                      scaler_mean_source, scaler_scale_source):
    """
    method in {'DHTLM','DHTLFT','MLP','MLP_init','FTLL','FTLL_tire'}.
    Selection metric (returned, minimized by Optuna) = mean validation relative MSE.
    """
    # ---- architecture hyperparameters ----
    n_layers = trial.suggest_int('n_layers', 1, 3)
    unit_options = [16, 32, 64, 128, 256]
    hidden_layers_config = [trial.suggest_categorical(f'hidden_layer_{i}_units', unit_options)
                            for i in range(n_layers)]

    # ---- method-specific hyperparameters ----
    if method == 'DHTLM':
        gamma_TL = trial.suggest_categorical('gamma_TL', [1, 10, 100, 1000, 10000, 100000])
        lamda_source = trial.suggest_categorical('lamda_source', [0.99, 0.999])
        lamda_target = trial.suggest_categorical('lamda_target', [0.99, 0.999])
        lr_source = trial.suggest_categorical('lr_source', [1e-2, 1e-3, 1e-4])
        lr_target = trial.suggest_categorical('lr_target', [1e-2, 1e-3, 1e-4])
        N_2 = trial.suggest_int('N_2', 1, n_layers)
    elif method in ['DHTLFT', 'MLP_init', 'FTLL', 'FTLL_tire']:
        lamda_target = trial.suggest_categorical('lamda_target', [0.99, 0.999])
        lr_target = trial.suggest_categorical('lr_target', [1e-2, 1e-3, 1e-4])
        if method == 'DHTLFT':
            N_2 = trial.suggest_int('N_2', 1, n_layers)
        elif method in ['FTLL', 'FTLL_tire']:
            N_1 = trial.suggest_int('N_1', 1, n_layers)
    elif method == 'MLP':
        lamda_target = trial.suggest_categorical('lamda_target', [0.99, 0.999])
        lr_target = trial.suggest_categorical('lr_target', [1e-2, 1e-3, 1e-4])

    torch.manual_seed(0)

    # ---- train the source network (all methods except MLP) ----
    source_net_init = None
    if method != 'MLP':
        source_net_init = TransferNN(
            input_dim=X_train_source.shape[1], hidden_layers_config=hidden_layers_config,
            output_dim=1, scaler_mean=scaler_mean_source, scaler_scale=scaler_scale_source,
            dtype=torch.float64).to(device)
        source_loader_init = DataLoader(TensorDataset(X_train_source, y_train_source),
                                        batch_size=64, shuffle=False)
        optimizer_source_init = optim.Adam(source_net_init.parameters(), lr=0.01)
        scheduler_source_init = optim.lr_scheduler.ExponentialLR(optimizer_source_init, gamma=0.999)
        source_net_init = train_NN(source_net_init, source_loader_init, X_val_source, y_val_source,
                                   optimizer_source_init, scheduler_source_init, criterion, epochs=500)
        source_net_init.eval()
        with torch.no_grad():
            print(f"Source init Train MAE = {MAE(source_net_init(X_train_source), y_train_source).item():.6f}, "
                  f"Val MAE = {MAE(source_net_init(X_val_source), y_val_source).item():.6f}, "
                  f"Test MAE = {MAE(source_net_init(X_test_source), y_test_source).item():.6f}")

    # ---- cross-validation on the target ----
    fold_size = size_fold(train_size)
    k_folds = int(len(X_train_target) / fold_size)
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=0)

    # per-fold accumulators for every metric
    acc = {c: [] for c in METRIC_COLUMNS}
    fold_models = []   # state_dicts of each fold (saved if this is the best trial)
    frame_results = pd.DataFrame(columns=[index_name, "train_size"] + METRIC_COLUMNS)

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_train_target)):
        X_tr, y_tr = X_train_target[train_idx], y_train_target[train_idx]
        X_va, y_va = X_train_target[val_idx], y_train_target[val_idx]

        # fresh target scaler for this fold
        target_scaler = StandardScaler()
        X_tr_norm = target_scaler.fit_transform(X_tr)
        X_va_norm = target_scaler.transform(X_va)
        scaler_mean_target = torch.tensor(target_scaler.mean_, dtype=torch.float64).to(device)
        scaler_scale_target = torch.tensor(target_scaler.scale_, dtype=torch.float64).to(device)

        X_tr_norm = torch.tensor(X_tr_norm, dtype=torch.float64).to(device)
        X_va_norm = torch.tensor(X_va_norm, dtype=torch.float64).to(device)
        y_tr_t = torch.tensor(y_tr, dtype=torch.float64).reshape(-1, 1).to(device)
        y_va_t = torch.tensor(y_va, dtype=torch.float64).reshape(-1, 1).to(device)

        # DHTLM: a per-fold source network (source scaler)
        if method == 'DHTLM':
            source_net = TransferNN(
                input_dim=X_train_source.shape[1], hidden_layers_config=hidden_layers_config,
                output_dim=1, scaler_mean=scaler_mean_source, scaler_scale=scaler_scale_source,
                dtype=torch.float64).to(device)
            source_net.load_state_dict(copy.deepcopy(source_net_init.state_dict()))

        # target network (target scaler)
        target_net = TransferNN(
            input_dim=X_tr_norm.shape[1], hidden_layers_config=hidden_layers_config,
            output_dim=1, scaler_mean=scaler_mean_target, scaler_scale=scaler_scale_target,
            dtype=torch.float64).to(device)

        if method != 'MLP':
            target_net = initialize_target_from_source(source_net_init, target_net)
        if method == 'DHTLFT':
            target_net = freeze_last_n_layers(target_net, N_2)
        elif method == 'FTLL':
            target_net = freeze_first_n_layers(target_net, N_1)
        elif method == 'FTLL_tire':
            target_net = freeze_first_n_layers_keep_tire(target_net, N_1, tire_feature_idx=7)

        target_loader = DataLoader(TensorDataset(X_tr_norm, y_tr_t), batch_size=2, shuffle=False)

        if method == 'DHTLM':
            source_dataset_train = TensorDataset(X_train_source, y_train_source)
            num_batches_target = len(target_loader)
            batch_size_source = len(source_dataset_train) // num_batches_target
            if len(source_dataset_train) % num_batches_target != 0:
                batch_size_source += 1
            source_loader = DataLoader(source_dataset_train, batch_size=batch_size_source, shuffle=False)
            optimizer_source = optim.Adam(source_net.parameters(), lr=lr_source)
            optimizer_target = optim.Adam(target_net.parameters(), lr=lr_target)
            scheduler_source = optim.lr_scheduler.ExponentialLR(optimizer_source, gamma=lamda_source)
            scheduler_target = optim.lr_scheduler.ExponentialLR(optimizer_target, gamma=lamda_target)
            source_net, target_net = train_phase_DHTLM(
                source_net, target_net, source_loader, target_loader, optimizer_source, optimizer_target,
                scheduler_source, scheduler_target, criterion, gamma_TL, N_2, X_va_norm, y_va_t, epochs=500)
        else:
            optimizer_target = optim.Adam(target_net.parameters(), lr=lr_target)
            scheduler_target = optim.lr_scheduler.ExponentialLR(optimizer_target, gamma=lamda_target)
            target_net = train_NN(target_net, target_loader, X_va_norm, y_va_t,
                                  optimizer_target, scheduler_target, criterion, epochs=500)

        # ---- evaluation: train / val / test metrics for this fold ----
        target_net.eval()
        with torch.no_grad():
            X_te_norm = torch.tensor(target_scaler.transform(X_test_target), dtype=torch.float64).to(device)
            y_te_t = torch.tensor(y_test_target, dtype=torch.float64).reshape(-1, 1).to(device)

            pred_tr = target_net(X_tr_norm)
            pred_va = target_net(X_va_norm)
            pred_te = target_net(X_te_norm)

            m_tr = nn_metrics(y_tr_t, pred_tr)
            m_va = nn_metrics(y_va_t, pred_va)
            m_te = nn_metrics(y_te_t, pred_te)
            val_loss_fold = criterion(pred_va, y_va_t).item()   # relative MSE (selection metric)

        for k in ("MAE", "RMSE", "MAPE", "R2"):
            acc[f"{k}_train"].append(m_tr[k])
            acc[f"{k}_val"].append(m_va[k])
            acc[f"{k}_test"].append(m_te[k])
        acc["val_loss"].append(val_loss_fold)

        # keep this fold's weights (target, + source for DHTLM)
        fold_models.append({
            "fold": fold_idx,
            "target": copy.deepcopy(target_net.state_dict()),
            "source": copy.deepcopy(source_net.state_dict()) if method == "DHTLM" else None,
        })

    # ---- average metrics across folds ----
    row = {c: float(np.mean(acc[c])) for c in METRIC_COLUMNS}
    mean_cv_loss = row["val_loss"]   # Optuna minimizes the mean validation relative MSE

    print(f"Trial {trial.number}: CV val_loss = {mean_cv_loss:.6f}, Test MAE = {row['MAE_test']:.6f}")

    # Best trial so far? (persists over the WHOLE Optuna study, not per trial)
    try:
        current_best = trial.study.best_value
    except ValueError:
        current_best = float("inf")          # no trial finished yet

    if mean_cv_loss < current_best:
        # 1) metrics of the best trial
        frame_results.loc[0] = [base_index, train_size] + [row[c] for c in METRIC_COLUMNS]
        frame_results.to_csv(os.path.join(train_dir, "frame_results.csv"), index=False, header=True)

        # 2) A SINGLE .pth for the WHOLE combination (base, train_size):
        #    all folds inside; target only (DHTLFT, ...), source + target (DHTLM).
        models_dir = os.path.join(train_dir, "models")
        os.makedirs(models_dir, exist_ok=True)

        # target.pth: ALL target folds in a single file
        target_payload = {f"fold{fm['fold']}": fm["target"] for fm in fold_models}
        torch.save(target_payload, os.path.join(models_dir, "target.pth"))

        # source.pth: ALL source folds (DHTLM only)
        if any(fm["source"] is not None for fm in fold_models):
            source_payload = {f"fold{fm['fold']}": fm["source"] for fm in fold_models}
            torch.save(source_payload, os.path.join(models_dir, "source.pth"))

        # 3) json: hyperparameters + metrics of the best trial
        best_info = {
            "trial_number": trial.number,
            "method": method,
            index_name: base_index,
            "train_size": train_size,
            "hyperparameters": trial.params,
            "metrics": {c: row[c] for c in METRIC_COLUMNS},
        }
        with open(os.path.join(train_dir, "best_params.json"), "w") as fjson:
            json.dump(best_info, fjson, indent=2, default=str)

    return mean_cv_loss


def run_optimization_unified(method, X_train_source, y_train_source, X_val_source, y_val_source,
                             X_test_source, y_test_source, X_train_target, y_train_target, X_test_target,
                             y_test_target, criterion, train_dir, base_index, train_size, index_name, device,
                             scaler_mean_source, scaler_scale_source):
    """
    Unified Optuna driver for all methods. The source is trained INSIDE the
    objective (no separate saved source params). Pass the source scaler stats
    (scaler_mean_source, scaler_scale_source) so the networks can de-normalize y0.
    """
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=0))

    def objective_with_data(trial):
        return objective_unified(trial, method, X_train_source, y_train_source, X_val_source, y_val_source,
                                 X_test_source, y_test_source, X_train_target, y_train_target, X_test_target,
                                 y_test_target, criterion, train_dir, base_index, train_size, index_name, device,
                                 scaler_mean_source, scaler_scale_source)

    def early_stopping_callback(study, trial):
        if study.best_trial.number < trial.number - 200:
            study.stop()

    study.optimize(objective_with_data, n_trials=500, callbacks=[early_stopping_callback])
    print("Best hyperparameters:")
    for key, value in study.best_params.items():
        print(f"{key}: {value}")
    print("Best cross-validation loss:", study.best_value)
    return study












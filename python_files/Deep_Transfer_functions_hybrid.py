"""
Deep_Transfer_functions_hybrid.py
---------------------------------
Author: Youba Abed

STANDALONE file for the paper:
  - Hybrid ODEs for the 4 cases (hybrid_init / hybrid_freez / hybrid_no_freez / hybrid_random)
  - HTL-PINNs (physics residual = source hybrid ODE, Case 1)
No Optuna: the notebooks loop over (train size, folds, hyperparameters).

Everything is contained here, EXCEPT the pure data-driven MLP (`TransferNN`) and its
stack (fit_NN / fit_DHTML / fine_tune ...), to be imported from Data_driven_NN_HTL.py
if needed for the data-driven part. The PINN networks (TransferNN_pinn*) are included here.

Key points:
  * DenominatorNN / ReturnNN: SELECTABLE hidden activation ("tanh" or "relu"), passed as argument.
    (Paper: ReLU. tanh available for the hybrid-ODE notebook.)
  * GeneralizedPINN_hybrid: a SINGLE model class, with:
        - `tau` as an ARGUMENT  -> dz/ds = t_end * dydt / (y + tau).
          Paper (Table S3): Case1,Case2 = 1e-12; Case3,Case4 = 1e-2.
        - `nn_activation` propagates the activation to the internal NNs.
    It replaces GeneralizedPINN (y+1e-12) AND GeneralizedPINN_case3 (y+1e-2),
    which only differed by that constant.

Regularization (freez / no_freez):
  * l2             -> train_model(..., lambda_reg, params_source_normalized, indices_to_regularize)
  * gaussian prior -> train_model_cov_new(..., params_mean_source, params_cov_source,
                                           indices_to_regularize, g_cov)   (Cholesky, stable)

Model saving:
  * For the BEST (CV) combination of each method, the K fold models are grouped into
    a SINGLE .pth: <train_dir>/models/best_folds.pth
        { "fold_0": {"state_dict":..., "param_scale":...}, "fold_1": {...}, ... }
    The model saved for a fold is exactly the one that produced that fold's metrics
    (no "best epoch" reload), so it matches the row in frame_results.csv.
"""

import os, sys, time, math, copy, itertools
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import kennard_stone as ks
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold
from torch.utils.data import Dataset, DataLoader, TensorDataset
# NB: no optuna import here. The hybrid ODEs use a MANUAL GRID.
# Optuna is only used for the PINNs, and that import is done on the PINNs-notebook side.
from torch.optim import Optimizer
from torchdiffeq import odeint, odeint_adjoint

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ===========================================================================
# Activation selectionnable
# ===========================================================================
def make_activation(name):
    """Module d'activation cachee : 'tanh' ou 'relu'."""
    key = (name or "relu").lower()
    if key == "tanh":
        return nn.Tanh()
    if key == "relu":
        return nn.ReLU()
    raise ValueError(f"activation inconnue: {name!r} (attendu 'tanh' ou 'relu')")


# ===========================================================================
# Internal NNs of the hybrid ODE: 1 hidden layer (8 neurons), selectable activation
# ===========================================================================
class DenominatorNN(nn.Module):
    """Replaces 1/denominator; output > 0 via Softplus."""
    def __init__(self, input_dim, hidden_dim=8, activation="relu"):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim, dtype=torch.float64)
        self.activation = make_activation(activation)
        self.layer2 = nn.Linear(hidden_dim, 1, dtype=torch.float64)
        self.softplus = nn.Softplus()

    def forward(self, x_normalized):
        x = self.activation(self.layer1(x_normalized))
        x = self.softplus(self.layer2(x))
        return x


class ReturnNN(nn.Module):
    """Replaces (1 - return_term); output in (0,1) via Sigmoid."""
    def __init__(self, input_dim, hidden_dim=8, activation="relu"):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim, dtype=torch.float64)
        self.activation = make_activation(activation)
        self.layer2 = nn.Linear(hidden_dim, 1, dtype=torch.float64)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x_normalized):
        x = self.activation(self.layer1(x_normalized))
        x = self.sigmoid(self.layer2(x))
        return x


# ===========================================================================
# Modele ODE hybride unifie : tau en argument + activation propagee
# (replaces GeneralizedPINN and GeneralizedPINN_case3)
# ===========================================================================
class GeneralizedPINN_hybrid(nn.Module):
    def __init__(self, param_min, param_max,
                 scaler_mean_denom, scaler_scale_denom,
                 denom_feature_indices,
                 ode_func,
                 denom_input_dim, denom_hidden_dim,
                 tau=1e-12,                      # Case1/2 = 1e-12 ; Case3/4 = 1e-2
                 nn_activation="relu",           # "tanh" ou "relu"
                 params_init=None, use_adjoint=False,
                 use_nn_return=False,
                 scaler_mean_return=None, scaler_scale_return=None,
                 return_feature_indices=None,
                 return_input_dim=None, return_hidden_dim=None):
        super().__init__()
        self.param_min = param_min
        self.param_max = param_max
        self.use_adjoint = use_adjoint
        self.scaler_mean_denom = scaler_mean_denom
        self.scaler_scale_denom = scaler_scale_denom
        self.denom_feature_indices = denom_feature_indices
        self.ode_func = ode_func
        self.tau = tau
        self.nn_activation = nn_activation
        self.use_nn_return = use_nn_return

        if use_nn_return:
            assert scaler_mean_return is not None, "scaler_mean_return requis si use_nn_return=True"
            assert scaler_scale_return is not None, "scaler_scale_return requis si use_nn_return=True"
            assert return_feature_indices is not None, "return_feature_indices requis si use_nn_return=True"
            assert return_input_dim is not None, "return_input_dim requis si use_nn_return=True"
            assert return_hidden_dim is not None, "return_hidden_dim requis si use_nn_return=True"
            self.scaler_mean_return = scaler_mean_return
            self.scaler_scale_return = scaler_scale_return
            self.return_feature_indices = return_feature_indices

        self.success_count = 0
        self.fail_nan_count = 0
        self.fail_exception_count = 0
        self.using_fallback_solver = False

        # NOTE (public version): the default values of the "source" kinetic
        # parameters are CONFIDENTIAL (IFPEN project) and are not distributed here.
        # In the full pipeline, `params_init` comes from the "source" MCMC fit
        # (source MCMC fit -> param_estim_MCMC_source_*.csv; separate Bayesian HTL paper). That CSV and the compiled
        # LSODE solver (Fortran) will be provided later (see the README).
        # We therefore explicitly reject a call without `params_init`.
        if params_init is None:
            raise ValueError(
                "params_init is required: the default 'source' kinetic parameters "
                "are confidential and are not included in this public version. "
                "Provide a params_init vector (e.g. from the source MCMC CSV, coming soon). "
                "See the README (section 'Data and solver coming soon')."
            )
        else:
            params_init = params_init.to(device).double()

        self.param_scale = torch.maximum(
            torch.abs(params_init),
            torch.ones_like(params_init) * 0.1
        ).detach()

        init_normalized = params_init / self.param_scale
        self.params_normalized = nn.Parameter(init_normalized)

        self.nn_denominator = DenominatorNN(
            input_dim=denom_input_dim, hidden_dim=denom_hidden_dim,
            activation=nn_activation).double().to(device)

        if use_nn_return:
            self.nn_return = ReturnNN(
                input_dim=return_input_dim, hidden_dim=return_hidden_dim,
                activation=nn_activation).double().to(device)
        else:
            self.nn_return = None

    @property
    def params(self):
        return self.params_normalized * self.param_scale

    def forward(self, X):
        batch_size = X.shape[0]
        y0 = X[:, 4]
        z0 = torch.log(y0)
        t_end = 1.0 / X[:, 2]

        self.success_count = 0
        self.fail_nan_count = 0
        self.fail_exception_count = 0
        self.using_fallback_solver = False

        t_span = torch.tensor([0.0, 1.0], dtype=torch.float64, device=X.device)

        def batched_ode(s, z):
            y = torch.exp(z)
            if self.use_nn_return:
                dydt = self.ode_func(
                    s * t_end, y, X, self.params,
                    self.nn_denominator, self.nn_return,
                    self.scaler_mean_denom, self.scaler_scale_denom,
                    self.scaler_mean_return, self.scaler_scale_return,
                    self.denom_feature_indices, self.return_feature_indices
                )
            else:
                dydt = self.ode_func(
                    s * t_end, y, X, self.params, self.nn_denominator,
                    self.scaler_mean_denom, self.scaler_scale_denom,
                    self.denom_feature_indices
                )
            dzds = t_end * (dydt / (y + self.tau))      # tau en argument
            return dzds

        try:
            solution = odeint(batched_ode, z0, t_span,
                              method='implicit_adams', rtol=1e-4, atol=1e-4)
            z_final = solution[-1]
            y_final = torch.exp(z_final)
            bad_mask = torch.isnan(y_final) | torch.isinf(y_final)
            n_bad = bad_mask.sum().item()
            self.success_count = batch_size - n_bad
            self.fail_nan_count = n_bad
            self.fail_exception_count = 0
        except Exception as e:
            print(f"ODE solver exception: {e}")
            y_final = torch.full((batch_size,), float('nan'), dtype=torch.float64, device=X.device)
            bad_mask = torch.ones(batch_size, dtype=torch.bool, device=X.device)
            n_bad = batch_size
            self.success_count = 0
            self.fail_nan_count = 0
            self.fail_exception_count = batch_size

        fail_rate = (self.fail_nan_count + self.fail_exception_count) / batch_size
        self.using_fallback_solver = (fail_rate > 0.20)

        if bad_mask.any():
            if self.training:
                y_final = torch.where(bad_mask, torch.tensor(float('nan'), device=X.device), y_final)
            else:
                y_final = torch.where(bad_mask, y0, y_final)

        return y_final.unsqueeze(-1)

    def get_success_rate(self):
        total = self.success_count + self.fail_nan_count + self.fail_exception_count
        if total == 0:
            return 0.0
        return (self.success_count / total) * 100

    def clip_params(self):
        with torch.no_grad():
            real_params = self.params_normalized.data * self.param_scale
            clipped = torch.clamp(real_params, self.param_min, self.param_max)
            self.params_normalized.data = clipped / self.param_scale


# ===========================================================================
# Fonctions ODE (dndt) par cas  -- verbatim
# ===========================================================================
def dndt_generalized_case1(t, y, X, params, nn_denom, scaler_mean, scaler_scale, denom_feature_indices):
    Rg = 1.987
    PPH2_ref = 32.5
    T_ref = 375
    TMP_ref = 370.0

    return_term_exp = torch.exp((-params[5] / Rg) * (1 / (X[:, 0] + 273.15) - 1 / (T_ref + 273.15)))
    return_term_rest = (X[:, 1] / PPH2_ref)**params[4] * y**params[9] * ((X[:, 6]) / (TMP_ref))**params[10]
    return_term = params[8] * return_term_exp * return_term_rest
    return_term = torch.clamp(1 - return_term, min=1e-10, max=1)

    term1_numerator = -params[0] * torch.exp((-params[1] / Rg) * (1 / (X[:, 0] + 273.15) - 1 / (T_ref + 273.15))) * y**params[3] * (X[:, 1] / PPH2_ref)**params[2]

    NN_features = X[:, denom_feature_indices]
    NN_features_normalized = (NN_features - scaler_mean) / scaler_scale
    term_NN = nn_denom(NN_features_normalized).squeeze(-1)

    deriv = term1_numerator * return_term / term_NN
    deriv = torch.where(deriv > 0, torch.zeros_like(deriv), deriv)
    return deriv


def dndt_generalized_case2(t, y, X, params, nn_denom, nn_return,
                            scaler_mean_denom, scaler_scale_denom,
                            scaler_mean_return, scaler_scale_return,
                            denom_feature_indices, return_feature_indices):
    Rg = 1.987
    PPH2_ref = 32.5
    T_ref = 375
    TMP_ref = 370.0

    term1_numerator = -params[0] * torch.exp((-params[1] / Rg) * (1 / (X[:, 0] + 273.15) - 1 / (T_ref + 273.15))) * y**params[3] * (X[:, 1] / PPH2_ref)**params[2]

    denom_features = X[:, denom_feature_indices]
    denom_normalized = (denom_features - scaler_mean_denom) / scaler_scale_denom
    term_denom = nn_denom(denom_normalized).squeeze(-1)

    y0 = X[:, 4]
    y_normalized = (y / y0).unsqueeze(-1)
    return_features = X[:, return_feature_indices]
    return_normalized = (return_features - scaler_mean_return) / scaler_scale_return
    return_input = torch.cat([return_normalized, y_normalized], dim=-1)
    term_return = nn_return(return_input).squeeze(-1)

    deriv = term1_numerator * term_return * term_denom         # multiplicatif (case 2)
    deriv = torch.where(deriv > 0, torch.zeros_like(deriv), deriv)
    return deriv


def dndt_generalized_case3(t, y, X, params, nn_denom, nn_return,
                            scaler_mean_denom, scaler_scale_denom,
                            scaler_mean_return, scaler_scale_return,
                            denom_feature_indices, return_feature_indices):
    Rg = 1.987
    PPH2_ref = 32.5
    T_ref = 375
    TMP_ref = 370.0

    term1_numerator = -params[0] * torch.exp((-params[1] / Rg) * (1 / (X[:, 0] + 273.15) - 1 / (T_ref + 273.15))) * y**params[3] * (X[:, 1] / PPH2_ref)**params[2]

    denom_features = X[:, denom_feature_indices]
    denom_normalized = (denom_features - scaler_mean_denom) / scaler_scale_denom
    term_denom = nn_denom(denom_normalized).squeeze(-1)

    y0 = X[:, 4]
    y_normalized = (y / y0).unsqueeze(-1)
    return_features = X[:, return_feature_indices]
    return_normalized = (return_features - scaler_mean_return) / scaler_scale_return
    return_input = torch.cat([return_normalized, y_normalized], dim=-1)
    term_return = nn_return(return_input).squeeze(-1)

    deriv = term1_numerator * term_return / term_denom          # denominateur (case 3)
    deriv = torch.where(deriv > 0, torch.zeros_like(deriv), deriv)
    return deriv


def dndt_generalized_case4(t, y, X, params, nn_denom,
                            scaler_mean_denom, scaler_scale_denom,
                            denom_feature_indices):
    Rg = 1.987
    PPH2_ref = 32.5
    T_ref = 375
    TMP_ref = 370.0

    term1_numerator = -params[0] * torch.exp((-params[1] / Rg) * (1 / (X[:, 0] + 273.15) - 1 / (T_ref + 273.15))) * y**params[3] * (X[:, 1] / PPH2_ref)**params[2]

    y0 = X[:, 4]
    y_normalized = (y / y0).unsqueeze(-1)
    denom_features = X[:, denom_feature_indices]
    denom_normalized = (denom_features - scaler_mean_denom) / scaler_scale_denom
    return_input = torch.cat([denom_normalized, y_normalized], dim=-1)
    term_denom = nn_denom(return_input).squeeze(-1)

    deriv = term1_numerator * term_denom                        # denom+return combines (case 4)
    deriv = torch.where(deriv > 0, torch.zeros_like(deriv), deriv)
    return deriv


# ===========================================================================
# Utilities: noise, loss, fold size
# ===========================================================================
def add_subtract_random(val, percentage, seed=0):
    np.random.seed(seed)
    random_vector = np.random.uniform(-1, 1, size=len(val))
    modified_values = val + random_vector * percentage * val
    modified_values = np.clip(modified_values, 5, 500)
    print("noise added")
    return modified_values


class CustomLoss(nn.Module):
    def __init__(self):
        super(CustomLoss, self).__init__()

    def forward(self, y_pred, y_true):
        loss = torch.sum((y_pred - y_true) ** 2 / y_true)
        return loss


def size_fold(train):
    if train <= 20:
        fold_size = 1
    elif train > 20 and train <= 30:
        fold_size = 2
    else:
        fold_size = 5
    return fold_size


# ===========================================================================
# Transfert NN (denom / return) source -> target  -- verbatim
# ===========================================================================
def initialize_target_from_source_hybrid(source_nn, target_nn):
    """Denom: copies the first n_source columns of layer1 (shared features),
    leaves the extra columns at their random init; copies layer2."""
    with torch.no_grad():
        n_source = source_nn.layer1.weight.shape[1]
        target_nn.layer1.weight[:, :n_source].copy_(source_nn.layer1.weight)
        target_nn.layer1.bias.copy_(source_nn.layer1.bias)
        target_nn.layer2.weight.copy_(source_nn.layer2.weight)
        target_nn.layer2.bias.copy_(source_nn.layer2.bias)
    return target_nn


def initialize_target_from_source_return(source_nn, target_nn):
    """Return : copie complete (meme nb de features source/target)."""
    with torch.no_grad():
        target_nn.layer1.weight.copy_(source_nn.layer1.weight)
        target_nn.layer1.bias.copy_(source_nn.layer1.bias)
        target_nn.layer2.weight.copy_(source_nn.layer2.weight)
        target_nn.layer2.bias.copy_(source_nn.layer2.bias)
    return target_nn




# ===========================================================================
# Layer freezing
# ===========================================================================
def freeze_output_layer(nn_model):
    """Freeze the denom's last layer (layer2): used by hybrid_freez."""
    for param in nn_model.layer2.parameters():
        param.requires_grad = False
    return nn_model


def freeze_last_n_layers(net, n_layers):
    linear_layers = [module for module in net.modules() if isinstance(module, nn.Linear)]
    for i in range(len(linear_layers) - n_layers, len(linear_layers)):
        if i >= 0:
            for param in linear_layers[i].parameters():
                param.requires_grad = False
    return net


def freeze_first_n_layers(net, n_layers):
    linear_layers = [module for module in net.modules() if isinstance(module, nn.Linear)]
    for i in range(min(n_layers, len(linear_layers))):
        for param in linear_layers[i].parameters():
            param.requires_grad = False
    return net


# ===========================================================================
# ENTRAINEMENT 1 : l2 simple (ou sans reg)  -- verbatim (train_model)
# reg_loss = lambda_reg * || theta_norm[idx] - theta_S_norm[idx] ||^2
# ===========================================================================
def train_model(model, optimizer, scheduler,
                X_train, y_train, X_val, y_val,
                num_epochs=500, patience=30,
                save_path=None, max_grad_norm=1.0,
                lambda_reg=0.0,
                params_source_normalized=None,
                indices_to_regularize=None,
                train_loader=None):
    mae_criterion = nn.L1Loss()
    best_val_loss = float('inf')
    epochs_no_improve = 0
    success = True

    use_reg = (lambda_reg > 0 and params_source_normalized is not None
               and indices_to_regularize is not None)

    all_trainable = [p for p in model.parameters() if p.requires_grad]

    for epoch in range(num_epochs):
        start_time = time.time()
        model.train()
        grad_norm = 0.0

        try:
            if train_loader is not None:
                epoch_loss_total = 0.0
                epoch_mse = 0.0
                epoch_reg = 0.0
                n_batches = 0

                for X_batch, y_batch in train_loader:
                    optimizer.zero_grad()
                    y_pred = model(X_batch)
                    mask = torch.isfinite(y_pred).flatten()

                    if mask.any():
                        y_pred_safe = y_pred.flatten()[mask]
                        y_true_safe = y_batch.flatten()[mask]
                        mse_loss = torch.mean((y_true_safe - y_pred_safe) ** 2 / (y_true_safe))

                        if use_reg:
                            reg_loss = lambda_reg * torch.sum(
                                (model.params_normalized[indices_to_regularize] -
                                 params_source_normalized[indices_to_regularize]) ** 2)
                            total_loss = mse_loss + reg_loss
                        else:
                            total_loss = mse_loss

                        total_loss.backward()
                        grad_norm = torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=max_grad_norm)
                        if not torch.isnan(grad_norm):
                            optimizer.step()
                            model.clip_params()
                            epoch_loss_total += total_loss.item()
                            epoch_mse += mse_loss.item()
                            if use_reg:
                                epoch_reg += reg_loss.item()
                            n_batches += 1

                if n_batches == 0:
                    print(f"\nAll batches NaN at epoch {epoch + 1} - stopping training")
                    if save_path is not None:
                        torch.save({'state_dict': model.state_dict(),
                                    'param_scale': model.param_scale}, save_path)
                    success = False
                    break

                total_loss_display = epoch_loss_total / n_batches
                mse_loss_display = epoch_mse / n_batches
                reg_loss_display = epoch_reg / n_batches if use_reg else 0.0

            else:
                optimizer.zero_grad()
                y_pred = model(X_train)
                mask = torch.isfinite(y_pred).flatten()

                if mask.any():
                    y_pred_safe = y_pred.flatten()[mask]
                    y_true_safe = y_train.flatten()[mask]
                    mse_loss = torch.mean((y_true_safe - y_pred_safe) ** 2 / (y_true_safe))

                    if use_reg:
                        reg_loss = lambda_reg * torch.sum(
                            (model.params_normalized[indices_to_regularize] -
                             params_source_normalized[indices_to_regularize]) ** 2)
                        total_loss = mse_loss + reg_loss
                        reg_loss_display = reg_loss.item()
                    else:
                        total_loss = mse_loss
                        reg_loss_display = 0.0

                    total_loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=max_grad_norm)
                    if not torch.isnan(grad_norm):
                        optimizer.step()
                        model.clip_params()
                        total_loss_display = total_loss.item()
                        mse_loss_display = mse_loss.item()
                    else:
                        print(f"Gradient NaN at epoch {epoch+1} - stopping training")
                        if save_path is not None:
                            torch.save({'state_dict': model.state_dict(),
                                        'param_scale': model.param_scale}, save_path)
                        success = False
                        break
                else:
                    print(f"100% NaN at epoch {epoch+1} - stopping training")
                    if save_path is not None:
                        torch.save({'state_dict': model.state_dict(),
                                    'param_scale': model.param_scale}, save_path)
                    success = False
                    break

            scheduler.step()

            model.eval()
            with torch.no_grad():
                y_pred_train = model(X_train)
                mae_train = mae_criterion(y_pred_train, y_train).item()
                train_success_rate = model.get_success_rate()
                train_success_count = model.success_count
                train_fail_nan = model.fail_nan_count
                train_fail_exc = model.fail_exception_count

                y_pred_val = model(X_val)
                crit_val = torch.mean((y_val - y_pred_val) ** 2 / y_val)
                val_success_rate = model.get_success_rate()
                val_success_count = model.success_count

            epoch_time = time.time() - start_time
            current_lr = optimizer.param_groups[0]['lr']

            print('-' * 100)
            print(f"Epoch [{epoch + 1}/{num_epochs}], Time: {epoch_time:.2f}s, LR: {current_lr:.6f}")
            if use_reg:
                print(f"Loss: Total={total_loss_display:.4f}, MSE={mse_loss_display:.4f}, Reg={reg_loss_display:.4f}")
            else:
                print(f"Loss: MSE={mse_loss_display:.4f}")
            print(f"MAE: Train={mae_train:.8f} ({len(X_train)} samples), Val={crit_val:.8f} ({len(X_val)} samples)")
            print(f"Success Rate: Train={train_success_rate:.1f}%, Val={val_success_rate:.1f}%")
            print(f"  Train: Success={train_success_count}/{len(X_train)}, NaN={train_fail_nan}, Exception={train_fail_exc}")
            print(f"  Val:   Success={val_success_count}/{len(X_val)}")

            if epoch % 10 == 0 or epoch == 0:
                print(f"  Gradient norm: {grad_norm:.4f}")

            if crit_val < best_val_loss:
                best_val_loss = crit_val
                epochs_no_improve = 0
                if save_path is not None:
                    torch.save({'state_dict': model.state_dict(),
                                'param_scale': model.param_scale}, save_path)
                    print(">>> Best!")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f'\nEarly stopping at epoch {epoch + 1}')
                    break

        except Exception as e:
            print(f"\n!!! Exception at epoch {epoch + 1}: {e}")
            import traceback
            traceback.print_exc()
            success = False
            break

    print("\n" + "=" * 100)
    print("TRAINING COMPLETED!")
    print(f"Success: {success}")
    if save_path is not None:
        checkpoint = torch.load(save_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
        model.param_scale = checkpoint['param_scale']
    print(f"Best Validation Loss: {best_val_loss:.6f}")
    print("=" * 100)
    return success, best_val_loss


# ===========================================================================
# ENTRAINEMENT 2 : prior gaussien (covariance source), via Cholesky  -- verbatim
# reg_loss = 0.5 * || L^{-1} (theta - mu_S) ||^2  with L L^T = g * Sigma_S + jitter
# ===========================================================================
def train_model_cov_new(model, optimizer, scheduler,
                X_train, y_train, X_val, y_val,
                num_epochs=500, patience=30,
                save_path=None, max_grad_norm=1.0,
                params_mean_source=None,
                params_cov_source=None,
                indices_to_regularize=None,
                g_cov=1.0,
                train_loader=None):
    mae_criterion = nn.L1Loss()
    best_val_loss = float('inf')
    epochs_no_improve = 0
    success = True

    use_reg = (params_mean_source is not None
               and params_cov_source is not None
               and indices_to_regularize is not None)

    if use_reg:
        idx = indices_to_regularize
        cov_sub = params_cov_source[np.ix_(idx, idx)]
        jitter = torch.eye(len(idx)) * 1e-6
        L = torch.linalg.cholesky(g_cov * cov_sub + jitter)

    all_trainable = [p for p in model.parameters() if p.requires_grad]

    def compute_reg_loss(model):
        delta = (model.params[idx] - params_mean_source[idx]).unsqueeze(1)
        y = torch.linalg.solve_triangular(L, delta, upper=False)
        return 0.5 * torch.sum(y ** 2)

    for epoch in range(num_epochs):
        start_time = time.time()
        model.train()
        grad_norm = 0.0

        try:
            if train_loader is not None:
                epoch_loss_total = 0.0
                epoch_mse = 0.0
                epoch_reg = 0.0
                n_batches = 0

                for X_batch, y_batch in train_loader:
                    optimizer.zero_grad()
                    y_pred = model(X_batch)
                    mask = torch.isfinite(y_pred).flatten()

                    if mask.any():
                        y_pred_safe = y_pred.flatten()[mask]
                        y_true_safe = y_batch.flatten()[mask]
                        mse_loss = torch.sum((y_true_safe - y_pred_safe) ** 2 / y_true_safe)

                        if use_reg:
                            reg_loss = compute_reg_loss(model)
                            total_loss = mse_loss + reg_loss
                        else:
                            total_loss = mse_loss

                        total_loss.backward()
                        grad_norm = torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=max_grad_norm)
                        if not torch.isnan(grad_norm):
                            optimizer.step()
                            model.clip_params()
                            epoch_loss_total += total_loss.item()
                            epoch_mse += mse_loss.item()
                            if use_reg:
                                epoch_reg += reg_loss.item()
                            n_batches += 1

                if n_batches == 0:
                    print(f"\nAll batches NaN at epoch {epoch + 1} - stopping training")
                    if save_path is not None:
                        torch.save({'state_dict': model.state_dict(),
                                    'param_scale': model.param_scale}, save_path)
                    success = False
                    break

                total_loss_display = epoch_loss_total / n_batches
                mse_loss_display = epoch_mse / n_batches
                reg_loss_display = epoch_reg / n_batches if use_reg else 0.0

            else:
                optimizer.zero_grad()
                y_pred = model(X_train)
                mask = torch.isfinite(y_pred).flatten()

                if mask.any():
                    y_pred_safe = y_pred.flatten()[mask]
                    y_true_safe = y_train.flatten()[mask]
                    mse_loss = torch.sum((y_true_safe - y_pred_safe) ** 2 / y_true_safe)

                    if use_reg:
                        reg_loss = compute_reg_loss(model)
                        total_loss = mse_loss + reg_loss
                        reg_loss_display = reg_loss.item()
                    else:
                        total_loss = mse_loss
                        reg_loss_display = 0.0

                    total_loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=max_grad_norm)
                    if not torch.isnan(grad_norm):
                        optimizer.step()
                        model.clip_params()
                        total_loss_display = total_loss.item()
                        mse_loss_display = mse_loss.item()
                    else:
                        print(f"Gradient NaN at epoch {epoch+1} - stopping training")
                        if save_path is not None:
                            torch.save({'state_dict': model.state_dict(),
                                        'param_scale': model.param_scale}, save_path)
                        success = False
                        break
                else:
                    print(f"100% NaN at epoch {epoch+1} - stopping training")
                    if save_path is not None:
                        torch.save({'state_dict': model.state_dict(),
                                    'param_scale': model.param_scale}, save_path)
                    success = False
                    break

            scheduler.step()

            model.eval()
            with torch.no_grad():
                y_pred_train = model(X_train)
                mae_train = mae_criterion(y_pred_train, y_train).item()
                train_success_rate = model.get_success_rate()
                train_success_count = model.success_count
                train_fail_nan = model.fail_nan_count
                train_fail_exc = model.fail_exception_count

                y_pred_val = model(X_val)
                crit_val = torch.sum((y_val - y_pred_val) ** 2 / y_val)
                val_success_rate = model.get_success_rate()
                val_success_count = model.success_count

            epoch_time = time.time() - start_time
            current_lr = optimizer.param_groups[0]['lr']

            print('-' * 100)
            print(f"Epoch [{epoch + 1}/{num_epochs}], Time: {epoch_time:.2f}s, LR: {current_lr:.6f}")
            if use_reg:
                print(f"Loss: Total={total_loss_display:.4f}, MSE={mse_loss_display:.4f}, LogPrior={reg_loss_display:.4f}")
            else:
                print(f"Loss: MSE={mse_loss_display:.4f}")
            print(f"MAE: Train={mae_train:.4f} ({len(X_train)} samples), Val={crit_val:.4f} ({len(X_val)} samples)")
            print(f"Success Rate: Train={train_success_rate:.1f}%, Val={val_success_rate:.1f}%")
            print(f"  Train: Success={train_success_count}/{len(X_train)}, NaN={train_fail_nan}, Exception={train_fail_exc}")
            print(f"  Val:   Success={val_success_count}/{len(X_val)}")

            if epoch % 10 == 0 or epoch == 0:
                print(f"  Gradient norm: {grad_norm:.4f}")

            if crit_val < best_val_loss:
                best_val_loss = crit_val
                epochs_no_improve = 0
                if save_path is not None:
                    torch.save({'state_dict': model.state_dict(),
                                'param_scale': model.param_scale}, save_path)
                    print(">>> Best!")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f'\nEarly stopping at epoch {epoch + 1}')
                    break

        except Exception as e:
            print(f"\n!!! Exception at epoch {epoch + 1}: {e}")
            import traceback
            traceback.print_exc()
            success = False
            break

    print("\n" + "=" * 100)
    print("TRAINING COMPLETED!")
    print(f"Success: {success}")
    if save_path is not None:
        checkpoint = torch.load(save_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
        model.param_scale = checkpoint['param_scale']
    print(f"Best Validation Loss: {best_val_loss:.6f}")
    print("=" * 100)
    return success, best_val_loss


# ===========================================================================
# ======================  PARTIE HTL-PINNs  =================================
# physics residual = frozen source hybrid ODE (Case 1); trained network = TransferNN_pinn
# ===========================================================================
def compute_residual(model, X_colloc_norm, X_colloc, ode_func, params_frozen,
                     nn_denom_frozen, mean_colloc, sigma_colloc,
                     denom_index, use_return=False, nn_return_frozen=None, return_index=None):
    """Residual of the frozen ODE at the collocation points, for ANY case (1-4).
    `denom_index` / `return_index` come from case_cfg (no more hardcoded [3,4,5,7], no more `nte`).
    The ode_func are called POSITIONALLY: this handles both Case 1 (scaler_mean) and
    Case 4 (scaler_mean_denom), whose argument names differ."""
    y_pred = model(X_colloc_norm)
    y_pred_der_tot = torch.autograd.grad(
        y_pred, X_colloc_norm, torch.ones_like(y_pred), create_graph=True)[0]
    dy_dt = y_pred_der_tot[:, 2].reshape(-1, 1) / sigma_colloc[2]

    if use_return and nn_return_frozen is not None:
        # cas 2 / 3 : dndt(t, y, X, params, nn_denom, nn_return, m_d, s_d, m_r, s_r, idx_d, idx_r)
        dndt_pred = ode_func(
            None, y_pred.squeeze(-1), X_colloc, params_frozen, nn_denom_frozen, nn_return_frozen,
            mean_colloc[denom_index], sigma_colloc[denom_index],
            mean_colloc[return_index], sigma_colloc[return_index],
            denom_index, return_index)
    else:
        # cas 1 / 4 : dndt(t, y, X, params, nn_denom, m_d, s_d, idx_d)
        dndt_pred = ode_func(
            None, y_pred.squeeze(-1), X_colloc, params_frozen, nn_denom_frozen,
            mean_colloc[denom_index], sigma_colloc[denom_index], denom_index)

    residual = dy_dt - dndt_pred.reshape(-1, 1)
    return residual


def loss_fn_pinn(model, X_colloc_norm, X_colloc, X_data, y_data,
            ode_func, params_frozen, nn_denom_frozen, mean_colloc,
            sigma_colloc, lamda_1, lamda_2, criterion, denom_index, use_return=False,
            nn_return_frozen=None, return_index=None):
    # 1. donnees
    y_pred_data = model(X_data)
    mse_data = criterion(y_pred_data, y_data)

    # 2. residu physique (ODE) -- pilote par denom_index / return_index (tous cas)
    residual = compute_residual(model, X_colloc_norm, X_colloc, ode_func,
                                params_frozen, nn_denom_frozen,
                                mean_colloc, sigma_colloc, denom_index,
                                use_return=use_return, nn_return_frozen=nn_return_frozen,
                                return_index=return_index)
    mse_ode = torch.mean(residual**2)

    # 3. boundary sur donnees
    X_data_denorm = X_data * sigma_colloc + mean_colloc
    X_boundary_data = X_data_denorm.clone().detach()
    X_boundary_data[:, 2] = 0.0
    X_boundary_data_norm = (X_boundary_data - mean_colloc) / sigma_colloc
    y_pred_boundary_data = model(X_boundary_data_norm)
    N_eq_boundary_data = X_boundary_data[:, 4].reshape(-1, 1)
    mse_boundary_data = criterion(y_pred_boundary_data, N_eq_boundary_data)

    # 4. boundary sur collocation
    X_boundary_colloc = X_colloc.clone()
    X_boundary_colloc[:, 2] = 0.0
    X_boundary_colloc_norm = (X_boundary_colloc - mean_colloc) / sigma_colloc
    y_pred_boundary_colloc = model(X_boundary_colloc_norm)
    N_eq_boundary_colloc = X_boundary_colloc[:, 4].reshape(-1, 1)
    mse_boundary_colloc = criterion(y_pred_boundary_colloc, N_eq_boundary_colloc)

    mse_boundary = (mse_boundary_data + mse_boundary_colloc) / 2.0

    loss = mse_data + lamda_1 * mse_ode + lamda_2 * mse_boundary
    return loss, mse_data, mse_ode, mse_boundary


# NB: the trained PINN network is `TransferNN` (Tanh + output y0*exp(-softplus(logits))),
# which already exists in Data_driven_NN_HTL.py. We do NOT redefine it here to avoid
# duplicating the class. The PINNs notebook does:  from Data_driven_NN_HTL import TransferNN
# (that import also pulls optuna + python_files.utils, which is why it is kept on the
#  PINNs-notebook side rather than at the top of this module, which the hybrid-ODE notebook also imports).
# The PINN functions below take `model` as an argument: the class name does not appear in them.


def train_NN_pinn(model, data_loader, X_val, y_val, X_colloc_norm, X_colloc,
                     optimizer, scheduler, ode_func, params_frozen, nn_denom_frozen,
                     scaler_mean_global, scaler_scale_global, criterion,
                     lamda_1, lamda_2, denom_index, use_return=False, nn_return_frozen=None,
                     return_index=None, epochs=500):
    patience = 30
    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_wts = copy.deepcopy(model.state_dict())
    model.train()

    for epoch in range(epochs):
        for X_data_batch, y_data_batch in data_loader:
            optimizer.zero_grad()
            X_colloc_norm = X_colloc_norm.clone().detach().requires_grad_(True)
            loss, _, _, _ = loss_fn_pinn(
                model, X_colloc_norm, X_colloc, X_data_batch, y_data_batch,
                ode_func, params_frozen, nn_denom_frozen,
                scaler_mean_global, scaler_scale_global,
                lamda_1, lamda_2, criterion, denom_index, use_return, nn_return_frozen, return_index)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            outputs_val = model(X_val)
            val_loss = criterion(outputs_val, y_val).item()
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




def train_NN(model, data_loader, X_val, y_val,
             optimizer, scheduler, criterion, epochs=500):
    """Entrainement simple d'un reseau (ex. TransferNN_pinn sans physique)."""
    patience = 30
    best_val_loss = float('1e100')
    epochs_no_improve = 0
    model.train()
    best_model_wts = copy.deepcopy(model.state_dict())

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
            outputs_val = model(X_val)
            val_loss = criterion(outputs_val, y_val).item()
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




# ===========================================================================
# NB: this module contains ONLY the primitives (models, ODE, losses,
# transfer/freeze, train_model / train_model_cov_new, and the HTL-PINNs part).
# Orchestration (choice of base/train/fold/lambda, data loading,
# saving of .pth / .csv) is done IN the notebooks, "create" style:
# load -> build -> train -> save. No Optuna, no grid.
# ===========================================================================


# ===========================================================================
# ====  HELPERS "CREATE-STYLE" (1 config, sans grille/Optuna)  ==============
# ===========================================================================
# Construction par cas + pre-entrainement source (init MCMC) + entrainement
# target hybrid_freez. The notebooks only load the data and call
# pretrain_source_hybrid(...) then train_target_hybrid_freez(...).

RETURN_IDX = [0, 1, 6]   # features du NN de retour (cas 2 et 3) : Temperature, ppH2, TMP

# specs of the 4 cases (known structure; fixed architecture 1 layer x 8)
CASE_SPECS = {
    1: dict(ode_func=dndt_generalized_case1, denom_src=[3, 4, 5],       denom_tgt=[3, 4, 5, 7],
            use_ret=False, y_in_denom=False, idx_shared=[0, 1, 2, 3, 4, 5, 8, 9, 10], tau=1e-12),
    2: dict(ode_func=dndt_generalized_case2, denom_src=[3, 4, 5],       denom_tgt=[3, 4, 5, 7],
            use_ret=True,  y_in_denom=False, idx_shared=[0, 1, 2, 3],                 tau=1e-12),
    3: dict(ode_func=dndt_generalized_case3, denom_src=[3, 4, 5],       denom_tgt=[3, 4, 5, 7],
            use_ret=True,  y_in_denom=False, idx_shared=[0, 1, 2, 3],                 tau=1e-2),
    4: dict(ode_func=dndt_generalized_case4, denom_src=[0, 1, 3, 4, 5, 6], denom_tgt=[0, 1, 3, 4, 5, 6, 7],
            use_ret=False, y_in_denom=True,  idx_shared=[0, 1, 2, 3],                 tau=1e-2),
}


def make_case_cfg(case, nn_activation, hidden, param_min, param_max):
    """Config of a case (Case 1-4): ODE structure + architecture + bounds."""
    c = dict(CASE_SPECS[case])
    c.update(case=case, return_idx=RETURN_IDX, nn_activation=nn_activation, hidden=hidden,
             param_min=param_min, param_max=param_max)
    return c


def build_hybrid_model(cfg, X_np, params_init, device, which="target"):
    """Builds a GeneralizedPINN_hybrid for the source ('source') or the target ('target').
    The scalers (denominator / return) are fit on X_np at the case indices."""
    denom_idx = cfg["denom_tgt"] if which == "target" else cfg["denom_src"]
    hidden = cfg["hidden"]; use_ret = cfg["use_ret"]; y_in = cfg.get("y_in_denom", False)

    sdd = StandardScaler().fit(X_np[:, denom_idx])
    md = torch.tensor(sdd.mean_,  dtype=torch.float64, device=device)
    sd = torch.tensor(sdd.scale_, dtype=torch.float64, device=device)
    denom_in = len(denom_idx) + (1 if y_in else 0)   # case4: +y in the denom
    kw = dict(scaler_mean_denom=md, scaler_scale_denom=sd, denom_feature_indices=denom_idx,
              ode_func=cfg["ode_func"], denom_input_dim=denom_in, denom_hidden_dim=hidden,
              tau=cfg["tau"], nn_activation=cfg["nn_activation"],
              params_init=params_init.clone() if params_init is not None else None)
    if use_ret:
        ret_idx = cfg["return_idx"]
        sdr = StandardScaler().fit(X_np[:, ret_idx])
        mr = torch.tensor(sdr.mean_,  dtype=torch.float64, device=device)
        sr = torch.tensor(sdr.scale_, dtype=torch.float64, device=device)
        kw.update(use_nn_return=True, scaler_mean_return=mr, scaler_scale_return=sr,
                  return_feature_indices=ret_idx, return_input_dim=len(ret_idx) + 1,
                  return_hidden_dim=hidden)
    return GeneralizedPINN_hybrid(cfg["param_min"], cfg["param_max"], **kw).to(device)


def transfer_source_to_target(cfg, model_source, model_target):
    """Transfert source -> target : NN denominateur (+ NN retour si cas 2/3) + theta partages."""
    model_target.nn_denominator = initialize_target_from_source_hybrid(
        model_source.nn_denominator, model_target.nn_denominator)
    if cfg["use_ret"] and getattr(model_source, "nn_return", None) is not None:
        model_target.nn_return = initialize_target_from_source_return(
            model_source.nn_return, model_target.nn_return)
    with torch.no_grad():
        for i in cfg["idx_shared"]:
            model_target.params_normalized[i].copy_(model_source.params_normalized[i])
    return model_target


def pretrain_source_hybrid(cfg, Xs_np, ys_np, Xv_np, yv_np, params_init, device,
                           epochs=500, patience=30, batch_size=8, save_path=None):
    """Pre-trains the hybrid source of a case, starting from the MCMC init (params_init)."""
    model = build_hybrid_model(cfg, Xs_np, params_init, device, which="source")
    Xs = torch.tensor(Xs_np, dtype=torch.float64, device=device)
    ys = torch.tensor(ys_np, dtype=torch.float64, device=device).reshape(-1, 1)
    Xv = torch.tensor(Xv_np, dtype=torch.float64, device=device)
    yv = torch.tensor(yv_np, dtype=torch.float64, device=device).reshape(-1, 1)
    groups = [{"params": model.nn_denominator.parameters(), "lr": 0.01}]
    if cfg["use_ret"]:
        groups.append({"params": model.nn_return.parameters(), "lr": 0.01})
    groups.append({"params": [model.params_normalized], "lr": 0.001})
    opt = torch.optim.Adam(groups)
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.999)
    train_model(model=model, optimizer=opt, scheduler=sch,
                X_train=Xs, y_train=ys, X_val=Xv, y_val=yv,
                num_epochs=epochs, patience=patience,
                train_loader=DataLoader(TensorDataset(Xs, ys), batch_size=batch_size, shuffle=False),
                save_path=save_path)
    if save_path is not None:
        ck = torch.load(save_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"]); model.param_scale = ck["param_scale"]
    model.eval()
    return model


def train_target_hybrid_freez(cfg, model_source, Xtr_np, ytr_np, Xva_np, yva_np, lambda_reg, device,
                              epochs=500, patience=30, batch_size=2, save_path=None):
    """Trains the hybrid target (hybrid_freez method): init+transfer from the source,
    freeze of the denominator NN output layer, L2 regularization toward the source."""
    params_source_fixed = model_source.params.detach().clone()
    params_source_normalized = model_source.params_normalized.detach().clone()

    model = build_hybrid_model(cfg, Xtr_np, params_source_fixed, device, which="target")
    model = transfer_source_to_target(cfg, model_source, model)
    model.params_normalized.requires_grad = True
    model.nn_denominator = freeze_output_layer(model.nn_denominator)   # FREEZ

    groups = [{"params": [p for p in model.nn_denominator.parameters() if p.requires_grad], "lr": 0.01}]
    if cfg["use_ret"]:
        groups.append({"params": model.nn_return.parameters(), "lr": 0.01})
    groups.append({"params": [model.params_normalized], "lr": 0.001})
    opt = torch.optim.Adam(groups)
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.999)

    Xtr = torch.tensor(Xtr_np, dtype=torch.float64, device=device)
    ytr = torch.tensor(ytr_np, dtype=torch.float64, device=device).reshape(-1, 1)
    Xva = torch.tensor(Xva_np, dtype=torch.float64, device=device)
    yva = torch.tensor(yva_np, dtype=torch.float64, device=device).reshape(-1, 1)
    train_model(model=model, optimizer=opt, scheduler=sch,
                X_train=Xtr, y_train=ytr, X_val=Xva, y_val=yva,
                num_epochs=epochs, patience=patience,
                lambda_reg=lambda_reg,
                params_source_normalized=params_source_normalized,
                indices_to_regularize=cfg["idx_shared"],
                train_loader=DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=False),
                save_path=save_path)
    if save_path is not None:
        ck = torch.load(save_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"]); model.param_scale = ck["param_scale"]
    model.eval()
    return model



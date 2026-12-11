# Combining Physics-Informed Machine Learning and Heterogeneous Transfer Learning

> **Physics-Informed Machine Learning (PIML) + Heterogeneous Transfer Learning (HTL)** applied to a
> strongly non-linear chemical-engineering regression problem: predicting the outlet nitrogen content
> of hydrotreating (HDN) reactions, transferring knowledge from a **source** domain (fossil VGO feeds)
> to a **target** domain that has an additional feature and an additional kinetic parameter
> (tire-pyrolysis / NTE feeds). PhD research code (IFPEN).

---

## ⚠️ Status: temporary preview (partial public version)

This repository is a **preview** shared publicly (temporary link, e.g. via LinkedIn).
It contains the **full code of all the methods**, but **not yet the data nor the solver**.
Several building blocks are therefore intentionally incomplete for now:

- 🔒 **Proprietary ODE solver not included.** The physics core (solving the HDN kinetics ODEs)
  relies on a proprietary **IFPEN LSODE solver**. It is not distributed.
  **An ongoing work aims to provide a similar openly shareable compiled LSODE solver (Fortran)**
  (e.g. under `LSODE_fortran/`) so the pipeline can run end to end.
- 🔒 **Datasets not included.** The folders `Simulated_datasets/`, `Real_datasets/`, `Results_*`,
  `CSV_files_results/`, `Final_results_csv_files/` are present but **empty** (only the structure is kept).
  **An ongoing work aims to provide an openly shareable dataset built from the literature**
  (replacing the confidential IFPEN data), so the notebooks can be run and reproduced by anyone.
- 🔒 **Confidential "source" kinetic parameters.** The MCMC output CSV files
  (`param_estim_MCMC_source_*.csv`) contain **confidential kinetic parameters** and are **not**
  distributed. **Any example MCMC CSV is therefore not valid as-is** and will have to be regenerated
  with the solver and example data once those are available. Consequently, in this public version the
  default values of these parameters have been removed from the code, and the affected functions raise
  an explicit error if no parameters are supplied (see *Data and solver coming soon*).

> **In short:** the code is complete and readable, but a full run (real data + plots) will only be
> possible once the **compiled LSODE solver** and **example datasets** are published.

## 📄 Reference papers

**This work** — the PIML + HTL methods in this repository — is described in:

> *Chemical Engineering Journal* (2026). DOI: [10.1016/j.cej.2026.183501](https://doi.org/10.1016/j.cej.2026.183501)

The **Bayesian HTL (MCMC)** method, the kinetic model, and the **source kinetic parameters**
used here (and the compiled LSODE solver, coming soon) are described in a **separate paper**:

> https://hal.science/hal-05349994v3

Please cite the relevant paper if you reuse this work.

---

## 🧪 What this project does

From operating conditions (temperature, H₂ partial pressure, LHSV) and feed properties (weighted average
simulated distillation, nitrogen, sulfur, resins… plus `Tire` for the target), the model predicts
the outlet nitrogen `N_simul`. The **target** domain has an **extra feature** and an **extra kinetic
parameter** `p` — hence the *heterogeneous* nature of the transfer.

Three method families are compared, each with its notebook and its Python module. The
**Bayesian HTL (MCMC)** method belongs to a *separate* paper and repository (see *Reference
paper*); in this repository it only provides the **source kinetic parameters** used to
initialize the methods below (via the confidential `param_estim_MCMC_source_*.csv`, coming soon).

| Notebook | Module (`python_files/`) | Approach |
|---|---|---|
| `Data_driven_HTL.ipynb` | `Data_driven_NN_HTL.py` | **Pure MLP transfer** (`TransferNN`): `DHTLM, DHTLFT, MLP, MLP_init, FTLL, FTLL_tire`, tuned with Optuna (`objective_unified` / `run_optimization_unified`). |
| `Hybrid_ODE_HTL.ipynb` | `Deep_Transfer_functions_hybrid.py` | **Hybrid ODEs** (torchdiffeq): physics ODE whose terms are partly replaced by neural nets (`DenominatorNN`, `ReturnNN`), 4 cases (`dndt_generalized_case1..4`). Variants `hybrid_init / freez / no_freez / random`; regularization toward the source parameters (L2 or Gaussian prior). |
| `HTL_PINNs.ipynb` | `Deep_Transfer_functions_hybrid.py` | **PINNs** whose physics residual is the frozen hybrid ODE produced by `Hybrid_ODE_HTL` (same `CASE/BASE/TRAIN/FOLD`) — run that notebook **first**. |

`Data_sets_simulation.ipynb` (+ `Simulation_functions.py`) generates the simulated source/target datasets
(Kennard–Stone sampling via `ks_optimized.py`). `Plot_functions.py` holds plot/analysis helpers
(the parity/density plots are part of the full version, coming soon).

### Shared conventions
- The kinetic model has **11 shared parameters** in the fixed order `k0, Ea, m, n, alpha, b, A0, C0, u, l, v`
  (+ `p` for the target). Only the parameter **names and order** are shown; both the fitted parameter
  **values** and their **bounds/intervals** are confidential and are **not provided** in this public version.
- Experiments loop over **base index** (replicate), **train size**, and **K-fold** CV; outputs go to
  `.../train_size=N/fold=K/` with a `frame_results.csv`.
- Metrics: MAE, RMSE, MAPE, R²; model selection via `val_loss = sum((y - y_pred)^2 / y)`.
- Splits use Kennard–Stone; on real data, rows are grouped by feed (`charge_id`) and whole feeds are held out.

---

## ⚠️ About the PINNs notebook (`HTL_PINNs.ipynb`)

In this public version, `HTL_PINNs.ipynb` is intentionally a **"single-example" version**:

- a **single** fixed combination (`CASE=1, BASE=9, TRAIN=25, FOLD=0`), **fixed architecture, no Optuna**;
- it illustrates the full logic *source PINN (data + physics) → frozen hybrid ODE → target PINN
  (source init + freeze) → save*.

The **full version** (loop over all `CASE/BASE/TRAIN/FOLD` combinations, CV selection, parity/density plots
and aggregated tables) will be added **once the compiled LSODE solver and example data are available** — it
will then be enough to wrap the current example in the experiment loop already used by the other methods.

---

## 🗂️ Repository structure

```
Combining_PIML_HTL/
├── README.md
├── Data_driven_HTL.ipynb          # MLP transfer (Optuna)
├── Hybrid_ODE_HTL.ipynb           # Hybrid ODEs (torchdiffeq)
├── HTL_PINNs.ipynb                # PINNs (single example, see above)
├── Data_sets_simulation.ipynb     # Simulated-dataset generation (Kennard–Stone)
├── python_files/
│   ├── utils.py                   # Solver interface (proprietary), params_transform, splits, losses
│   ├── ks_optimized.py            # Optimized Kennard–Stone
│   ├── Data_driven_NN_HTL.py      # Transfer MLP (TransferNN)
│   ├── Deep_Transfer_functions_hybrid.py  # Hybrid ODEs + PINNs
│   ├── Simulation_functions.py    # Data simulation
│   └── Plot_functions.py          # Plot/analysis helpers (parity/density plots added in the full version)
├── Plots_save/                    # Saved figures (kept out of this preview; see the paper)
└── <data/result folders>          # present but empty (provided later)
```

> The notebooks must be run with the **repository root as the current working directory**: they do
> `sys.path.append(os.getcwd())` and import `from python_files.<module> import ...`, and all data/result
> paths are relative to the root.

---

## 🔧 Dependencies

There is no `requirements` file (research environment). Main packages:

```
numpy pandas scipy scikit-learn torch torchdiffeq optuna kennard_stone pathos dill matplotlib seaborn
```

Plus the **proprietary IFPEN LSODE solver**, **not provided** — *to be replaced soon
by a compiled LSODE solver (Fortran).*

---

## ▶️ Running (once data + solver are available)

Recommended order:

1. `Data_sets_simulation.ipynb` — generates the simulated source/target datasets.
2. `Hybrid_ODE_HTL.ipynb` — trains the hybrid ODEs (initialized from the source MCMC parameters, which come from the separate Bayesian HTL paper — see *Reference paper*).
3. `HTL_PINNs.ipynb` — trains the PINNs from the frozen hybrid ODEs (same combination).

`Data_driven_HTL.ipynb` (MLP) is independent and can be run on its own.

---

## 🧩 Data and solver coming soon

**An ongoing work aims to provide an openly shareable dataset built from the literature
(to replace the proprietary/confidential IFPEN data) together with a compiled solver,
so that the whole pipeline can be run and reproduced by anyone.** Once ready, this
repository's link will be updated.

To be published soon:

- [ ] **Open dataset based on the literature** (source/target) replacing the confidential IFPEN data — *work in progress*.
- [ ] **A similar compiled LSODE solver (Fortran)** (`LSODE_fortran/`) replacing the proprietary IFPEN solver — *work in progress*.
- [ ] **Full version of the PINNs notebook** (loop over all combinations + plots).
- [ ] Regenerated result CSVs (the current confidential MCMC CSVs are **not** valid).

---

## 🔒 Confidentiality

This repository stems from PhD work carried out at IFPEN and Université Lumière Lyon 2. The **solver**, the **data** and the **fitted
kinetic parameters** are proprietary/confidential and are not distributed here. The code is shared for
methodological illustration only.

## ✉️ Contact

For any question about the method or about access to the solver/data once available, see the reference
paper above (HAL link) or contact the author.

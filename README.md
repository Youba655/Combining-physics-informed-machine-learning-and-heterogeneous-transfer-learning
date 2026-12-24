# Combining Physics-Informed Machine Learning and Heterogeneous Transfer Learning

This repository holds the research code for a heterogeneous transfer learning study on a
strongly non-linear regression problem in chemical engineering: predicting the outlet nitrogen
content of hydrodenitrogenation (HDN) reactions. Knowledge is transferred from a source domain
(fossil vacuum gas oil feeds) to a target domain of co-processed feeds (blended with tire
pyrolysis oil), which carries one additional feature and one additional kinetic parameter. The
work was carried out during a PhD at IFPEN and Université Lumière Lyon 2.

## Scope of this public version

The repository provides the complete code of all the methods. The methods integrate the kinetic
ODEs with torchdiffeq, so they do not use the Fortran LSODE solver. What they need from the
previous study is the source-domain MCMC calibration and the simulated data sets, both read
directly from the companion repository into memory as described in the next section. The simulated
and the experimental data used in the paper are the intellectual property of IFPEN and are not
distributed; this version uses new, literature-based simulated data instead.

These notebooks are the code used to reproduce the results reported in the paper. The public
version runs a single representative configuration of the main study out of the box. Running the
complete set of combinations (all dataset replicates, training sizes and cross-validation folds,
together with the additional scenarios of the paper) is being carried out progressively, and the
repository will be updated as those runs are completed.

## Reading the calibration and data from the companion repository

The methods are initialised from the source-domain calibration of the previous study, a
Metropolis-within-Gibbs MCMC chain estimated on the source domain, and they run on simulated data
sets. Both are produced and maintained in the companion repository of the previous paper:

> Heterogeneous Transfer Learning for Non-Linear Regression Tasks with Application
> https://github.com/Youba655/Heterogeneous-transfer-learning-for-non-linear-regression-tasks

The notebooks read these files straight from that repository into memory through the small helper
`python_files/fetch_from_htl_bayes.py`, and nothing is written to disk: the data lives in memory, not in a local
folder. At the top of each notebook:

```python
from python_files import fetch_from_htl_bayes as htl
source = htl.load_source()        # simulated source data set
target = htl.load_target(9)       # simulated target replicate 9
bounds = htl.load_bounds()        # literature-based parameter bounds
chain  = htl.load_source_mcmc()   # source-domain MCMC chain
```

The hybrid ODE and PINN stages use `load_source_mcmc` to initialise the source parameters (the mean
of the last 1000 MCMC iterations, a burn-in that is independent of the chain length) and `load_bounds`
to set the parameter bounds. All that is required is an internet connection and a public companion
repository; running `python python_files/fetch_from_htl_bayes.py` simply checks that every file is reachable.
Since nothing is saved, no data is duplicated in this repository.

## Reference papers

The physics-informed machine learning and heterogeneous transfer learning methods in this
repository are described in:

> Chemical Engineering Journal (2026). DOI: [10.1016/j.cej.2026.183501](https://doi.org/10.1016/j.cej.2026.183501)

The Bayesian heterogeneous transfer learning (MCMC) method, the kinetic model and the source
calibration are described in the companion paper:

> https://hal.science/hal-05349994v3

Please cite the relevant paper when reusing this work.

## What the code computes

From operating conditions (temperature, hydrogen partial pressure, liquid hourly space velocity)
and feed properties (weighted average simulated distillation, nitrogen, sulfur, resins, and the
tire content for the target), the model predicts the outlet nitrogen `N_simul`. The target
domain adds one feature and one kinetic parameter `p`, which is what makes the transfer
heterogeneous.

Three families of methods are compared, each with its notebook and its Python module. The
Bayesian HTL (MCMC) calibration itself belongs to the companion paper and repository; here it
provides the source parameters that initialise the methods below.

| Notebook | Module (`python_files/`) | Approach |
|---|---|---|
| `Data_driven_HTL.ipynb` | `Data_driven_NN_HTL.py` | Pure MLP transfer (`TransferNN`): methods `DHTLM, DHTLFT, MLP, MLP_init, FTLL, FTLL_tire`, tuned with Optuna through `objective_unified` and `run_optimization_unified`. |
| `Hybrid_ODE_HTL.ipynb` | `Deep_Transfer_functions_hybrid.py` | Hybrid ODEs (torchdiffeq): the physics ODE with some of its terms replaced by neural networks (`DenominatorNN`, `ReturnNN`), in four cases (`dndt_generalized_case1..4`). Variants `hybrid_init`, `freez`, `no_freez`, `random`, with regularisation toward the source parameters (L2 or Gaussian prior). |
| `HTL_PINNs.ipynb` | `Deep_Transfer_functions_hybrid.py` | PINNs whose physics residual is the frozen hybrid ODE produced by `Hybrid_ODE_HTL` for the same `CASE/BASE/TRAIN/FOLD`. Run that notebook first. |

The simulated source and target data sets are generated in the companion repository and read in
memory from there (see above); this repository does not regenerate them. `Plot_functions.py` holds
the plotting and analysis helpers.

### Shared conventions

The kinetic model has eleven shared parameters in the fixed order
`k0, Ea, m, n, alpha, b, A0, C0, u, l, v`, plus `p` for the target. The values and bounds fitted
on the experimental data used in the paper are IFPEN intellectual property and are not provided
here. The hybrid ODE and PINN methods constrain the eleven shared parameters with the
literature-anchored bounds imported from
the source calibration published in the companion repository (`params.csv`). In those methods `p`
is not an explicit ODE parameter: the tire effect is carried by the denominator network.

Experiments loop over the base index (dataset replicate), the training size and the K-fold
cross-validation; outputs are written under `.../train_size=N/fold=K/` with a `frame_results.csv`.
The metrics are MAE, RMSE, MAPE and R squared, and model selection uses the validation loss
`val_loss = sum((y - y_pred)^2 / y)`. Splits use Kennard-Stone sampling. This public version keeps
the simulated setup only; the real industrial data used in the paper is IFPEN intellectual property
and is not distributed.

## The PINNs notebook

In this version `HTL_PINNs.ipynb` is a single-example notebook. It runs one fixed combination
(`CASE=1, BASE=9, TRAIN=25, FOLD=0`) with a fixed architecture and no Optuna search, and it
illustrates the full logic: a source PINN trained on data and physics, the frozen hybrid ODE,
then a target PINN initialised from the source and partially frozen, and finally the saved model.
Extending it to the complete experiment (a loop over all `CASE/BASE/TRAIN/FOLD` combinations with
cross-validation selection and the parity and density plots) amounts to wrapping this example in
the experiment loop already used by the other methods.

## Repository structure

```
Combining_PIML_HTL/
├── README.md
├── Data_driven_HTL.ipynb          # MLP transfer (Optuna)
├── Hybrid_ODE_HTL.ipynb           # Hybrid ODEs (torchdiffeq)
├── HTL_PINNs.ipynb                # PINNs (single example, see above)
├── python_files/
│   ├── fetch_from_htl_bayes.py     # Reads the source calibration and the simulated data in memory
│   ├── utils.py                   # Solver interface, params_transform, splits, losses
│   ├── ks_optimized.py            # Optimised Kennard-Stone
│   ├── Data_driven_NN_HTL.py      # Transfer MLP (TransferNN)
│   ├── Deep_Transfer_functions_hybrid.py  # Hybrid ODEs and PINNs
│   └── Plot_functions.py          # Plotting and analysis helpers
└── <data and result folders>      # created locally when the notebooks run
```

The notebooks are run with the repository root as the current working directory: they call
`sys.path.append(os.getcwd())`, import `from python_files.<module> import ...`, and resolve every
data and result path relative to the root.

## Dependencies

There is no `requirements` file, as this is a research environment. The main packages are:

```
numpy pandas scipy scikit-learn torch torchdiffeq optuna kennard_stone pathos dill matplotlib seaborn
```

The methods integrate the ODEs with torchdiffeq and do not require the Fortran LSODE solver. The
only external input is the source-domain calibration and the simulated data, which the notebooks
read in memory from the companion repository through `python_files/fetch_from_htl_bayes.py`, as described above.

## Running

The notebooks read the calibration and the simulated data in memory at run time, so no download
step is needed; an internet connection and a public companion repository are enough. Optionally,
`python python_files/fetch_from_htl_bayes.py` checks that every file is reachable.

Run the notebooks in this order:

1. `Hybrid_ODE_HTL.ipynb` trains the hybrid ODEs, initialised from the source MCMC parameters
   that come from the companion Bayesian HTL repository.
2. `HTL_PINNs.ipynb` trains the PINNs from the frozen hybrid ODEs for the same combination.

`Data_driven_HTL.ipynb` (the MLP transfer) is independent and can be run on its own. The simulated
data sets themselves are generated in the companion repository, not here.

## Confidentiality

This repository stems from PhD work carried out at IFPEN and Université Lumière Lyon 2. Both the
simulated and the experimental data used in the paper are the intellectual property of IFPEN and
are not distributed here. This version uses new simulated data instead, generated from the open,
literature-anchored kinetic model and solver published in the companion repository, together with
the literature-based parameters and the source calibration. The code is shared for methodological
illustration and for reproduction on this open, simulated setup.

## Contact

For any question about the method, contact Youba Abed (abedyouba17@gmail.com).

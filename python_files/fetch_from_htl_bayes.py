#!/usr/bin/env python3
# Author: Youba Abed
"""In-memory access to the source calibration and simulated data (companion repo).

The methods in this repository integrate the kinetic ODEs with torchdiffeq, so
they do not need the Fortran LSODE solver. What they need from the previous study
is the source-domain calibration and the simulated data sets, both produced and
maintained in the companion repository of the previous paper:

    Heterogeneous Transfer Learning for Non-Linear Regression Tasks with Application
    https://github.com/Youba655/Heterogeneous-transfer-learning-for-non-linear-regression-tasks

Nothing is written to disk. The notebooks read every file straight from the
companion repository into memory with pandas, so the data lives in memory and
not in a local folder. The companion repository must be public, because
raw.githubusercontent.com serves public repositories only, without a token.

Use in a notebook
-----------------
    from python_files import fetch_from_htl_bayes as htl
    source = htl.load_source()        # simulated source data set (DataFrame)
    target = htl.load_target(9)       # simulated target replicate 9
    bounds = htl.load_bounds()        # literature-based parameter bounds
    chain  = htl.load_source_mcmc()   # source-domain MCMC chain

Command line
------------
    python python_files/fetch_from_htl_bayes.py    # check that the files are reachable
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request

# --- companion repository (single source of truth) -------------------------
REPO = "Youba655/Heterogeneous-transfer-learning-for-non-linear-regression-tasks"
BRANCH = "main"
BASE_URL = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}"

# Repository-relative paths in the companion repository.
MCMC_SOURCE = (
    "Results_simulated_data/HBTL/Main_study/source_params_estim/"
    "init_0/param_estim_MCMC_source_20000it.csv"
)
PARAM_BOUNDS = (
    "Results_simulated_data/HBTL/Main_study/source_params_estim/init_1/params.csv"
)
SOURCE_DATASET = "Simulated_datasets/Main_study/source_10000.csv"


def target_dataset(i: int) -> str:
    """Repository-relative path of the simulated target replicate ``i``."""
    return f"Simulated_datasets/Main_study/Target_data_sets/target_base{i}.csv"


def url_for(rel: str) -> str:
    """Raw URL of a companion-repository file from its repository-relative path."""
    return f"{BASE_URL}/{rel}"


def read_csv(rel: str, **kwargs):
    """Read a companion-repository CSV straight into a DataFrame (no local copy)."""
    import pandas as pd

    return pd.read_csv(url_for(rel), **kwargs)


def load_source(**kwargs):
    """Simulated source data set of the main study, in memory."""
    return read_csv(SOURCE_DATASET, **kwargs)


def load_target(i: int, **kwargs):
    """Simulated target replicate ``i`` (0..19) of the main study, in memory."""
    return read_csv(target_dataset(i), **kwargs)


def load_bounds(**kwargs):
    """Initial parameter vector with its literature-based bounds (``params.csv``)."""
    kwargs.setdefault("index_col", 0)
    return read_csv(PARAM_BOUNDS, **kwargs)


def load_source_mcmc(**kwargs):
    """Source-domain MCMC chain of the main study, in memory."""
    return read_csv(MCMC_SOURCE, **kwargs)


def _reachable(rel: str) -> bool:
    try:
        with urllib.request.urlopen(url_for(rel)) as resp:  # noqa: S310 (trusted URL)
            return getattr(resp, "status", 200) == 200
    except urllib.error.HTTPError as exc:
        return exc.code == 200
    except Exception:
        return False


def main() -> int:
    files = [MCMC_SOURCE, PARAM_BOUNDS, SOURCE_DATASET] + [
        target_dataset(i) for i in range(20)
    ]
    print(f"Checking files in the companion repository:\n  {REPO} ({BRANCH})\n")
    ok = True
    for rel in files:
        reachable = _reachable(rel)
        ok = ok and reachable
        print(f"  [{'ok  ' if reachable else 'FAIL'}] {rel}")
    print()
    if ok:
        print("All files reachable. The notebooks read them directly into memory.")
        return 0
    print(
        "Some files are not reachable. Is the companion repository public and the "
        "branch/path correct?"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())

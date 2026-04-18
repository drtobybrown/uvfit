# uvfit development environment

All development, debugging, and `pytest` runs live in the existing conda env
named **`uvfit`** (`conda activate uvfit`). Python 3.9+.

## First-time setup

```bash
conda activate uvfit

# core (usually pre-installed)
# numpy>=1.24  scipy>=1.10  astropy  xarray  pyuvdata  python-casacore

# dev + runtime deps that must be present
pip install pytest pytest-benchmark pytest-cov emcee kinms

# editable installs of the two sandbox packages
pip install -e /Users/thbrown/sandbox/uvfit
pip install -e /Users/thbrown/sandbox/ms2uvfit

# optional benchmarks
conda install -c conda-forge galario   # 2D parity tier
pip install xradio                     # xradio ingest path
```

## Reproducing the recorded stack

The exact state used while implementing the UV-stack validation plan is
captured in [`environment.yml`](../environment.yml) (conda export) and the
lock of pip-only packages in [`pip-freeze.txt`](pip-freeze.txt). Either
import the YAML into a fresh mamba env, or follow the `pip install` lines
above into the existing `uvfit` env.

## uvkin alignment

Analysis runs of the KILOGAS pipeline expect the **same** env name:

```bash
conda activate uvfit
pip install -e /Users/thbrown/kilogas/analysis/uvkin
```

`uvkin/environment.yml` is kept in sync with this file — it is a
convenience for CI, not a separate runtime.

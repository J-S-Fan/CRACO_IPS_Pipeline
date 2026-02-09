# CRACO IPS Pipeline

Detect and characterise **Interplanetary Scintillation (IPS)** in [CRACO](https://www.atnf.csiro.au/projects/askap/craco.html) radio interferometry data.

## Overview

The pipeline takes a UVFITS visibility file and produces:

- RFI-flagged channel lists
- Dirty image cubes
- Bandpass-filtered variability maps highlighting IPS sources
- Source catalogues (via PyBDSF)
- Per-source lightcurves and power spectral densities

## Repository Structure

```
├── CRACO_IPS_Funcs.py      # Modular library (classes for each pipeline stage)
├── run_craco_ips.py         # Command-line pipeline runner
├── craco4ips_nb.ipynb       # Interactive Jupyter notebook walkthrough
├── req_code/                # Vendored CRACO/craft support modules
├── requirements.txt         # Python dependencies
└── README.md
```

## Quick Start

### 1. Clone and install dependencies

```bash
git clone https://github.com/<your-username>/CRACO_IPS_Pipeline.git
cd CRACO_IPS_Pipeline
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the pipeline (command line)

```bash
# Minimal — auto-detects calibration file
python run_craco_ips.py --uvfits path/to/data.uvfits

# With all options
python run_craco_ips.py --uvfits path/to/data.uvfits \
    --cal path/to/cal.npy \
    --output results/ \
    --tstart 0 --tend 2000 \
    --hp 0.15 --lp 4.0

# Load parameters from a YAML config file
python run_craco_ips.py config.yaml
```

Run `python run_craco_ips.py --help` for all options.

### 3. Interactive notebook

Open `craco4ips_nb.ipynb` in Jupyter and step through each stage manually.

## Pipeline Stages

| Stage | Description |
|-------|-------------|
| 1 | **Load UVFITS** — read visibilities and extract metadata |
| 2 | **IPS Filter Band** — compute bandpass cutoffs from solar elongation |
| 3 | **RFI Flagging** — per-channel outlier detection (IQRM) |
| 4 | **Imaging** — generate dirty image cube (DM=0 dedispersion + FFT) |
| 5 | **Variability Mapping** — Butterworth bandpass filtered per-pixel standard deviation |
| 6 | **Source Finding** — PyBDSF island detection |
| 7 | **Timeseries Analysis** — lightcurves, filtered timeseries, PSD |

## Optional: PyBDSF

Source finding requires [PyBDSF](https://pybdsf.readthedocs.io/), which needs a Fortran compiler to build. If unavailable, the pipeline skips source finding gracefully.

```bash
pip install bdsf
```

## Data

UVFITS observation files and calibration arrays are not included in this repository due to their size. Place them in a local directory and pass the paths as arguments.

## Requirements

- Python >= 3.9
- See [requirements.txt](requirements.txt) for packages

## Author

Joshua Searle Fan

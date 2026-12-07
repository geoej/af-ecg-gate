# ClearRhythm — explainable AF detection from the ECG

Working name for the atrial-fibrillation project at GATE. Preliminary plan (local): `AF_Project_Preliminary_Plan.pdf`. Code: GitHub repo `af-ecg-gate`.

## What is here

| Folder | Contents |
|---|---|
| `feasibility/` | Feature code (`af_features.py`) and the CinC 2017 / AFDB test |
| `literature/` | Europe PMC search scripts and saved abstracts |
| `study_guide/` | ClearRhythm study guide (Markdown, HTML, Word, PDF) |
| `meeting_2026-12-11/` | Pack for the first project meeting |
| `data/` | Public PhysioNet files (not in git; see below) |

## Setup

```bash
# Python 3.11+ recommended. Or reuse the existing feasibility venv:
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name=clearrhythm --display-name="ClearRhythm (feasibility venv)"
```

## Data

Download from PhysioNet (open access). Example:

```bash
mkdir -p data
# CinC 2017 training set: from https://physionet.org/content/challenge-2017/1.0.0/
# AFDB:
python -c "import wfdb; wfdb.dl_database('afdb', 'data/afdb')"
```

Keep `data/REFERENCE-v3.csv` (CinC labels) next to `data/training2017/`.

## Reproducing the literature counts

```bash
cd literature
python -u epmc_counts.py
```

Or open `meeting_2026-12-11/notebooks/2b_literature_search.ipynb` and *Run All*.

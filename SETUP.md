# JobPulse — Setup & Run Guide

This guide explains how to install the project dependencies and run the JobPulse Streamlit dashboard locally.

## 1. Requirements

- Python **3.11** is the recommended version (the repository Dev Container is configured for Python 3.11).
- Git.
- Internet access for cloning the repository and installing Python packages.

The repository's processed dashboard datasets are already included in data/processed/. You do not need to download the original Kaggle datasets just to run the dashboard.

## 2. Clone the repository

```bash
git clone https://github.com/1124-ah/Job-Market-Intelligence.git
cd Job-Market-Intelligence
```

## 3. Create and activate a virtual environment

### Windows — PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use Command Prompt instead:

```bat
.venv\Scripts\activate.bat
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 4. Install dependencies

Upgrade pip and install the packages listed in requirements.txt:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 5. Check the processed data files

Make sure this directory exists:

```text
data/processed/
```

The dashboard reads these files:

- dashboard_jobs.csv
- job_skills.csv
- skill_stats.csv
- skill_idf.csv
- job_pool.csv
- role_profiles.csv
- coursera_clean.csv

The repository also includes supporting processed files such as tech_dictionary.csv, skill_vocabulary.csv, and essential_skills_clean.csv.

**Important:** Keep the directory and filenames unchanged unless you also update the paths in app.py.

## 6. Run the dashboard

From the repository root, with the virtual environment activated:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal. By default, Streamlit uses:

```text
http://localhost:8501
```

To stop the app, press Ctrl + C in the terminal.

## 7. Run the analysis notebooks (optional)

The notebooks document the data workflow. They are not required to launch the dashboard when the processed CSV files are already present.

Run them in this order:

1. 01_data_cleaning.ipynb
2. 02_eda.ipynb
3. 03_skills_extraction.ipynb
4. 04_market_analysis.ipynb
5. 05_modeling.ipynb

To work with notebooks, install Jupyter in the same environment if it is not already available:

```bash
python -m pip install jupyter
jupyter notebook
```

The original source datasets are not included in full in this repository. Reproducing the complete preprocessing workflow may require obtaining the source datasets separately and complying with their licenses and terms.

## 8. Common issues

### Missing Python package

Make sure the virtual environment is activated, then run:

```bash
python -m pip install -r requirements.txt
```

### CSV file not found

Confirm that you are running the command from the repository root and that the required CSV files exist under data/processed/.

### Streamlit command not found

Activate the virtual environment and reinstall the requirements. You can also run Streamlit as a Python module:

```bash
python -m streamlit run app.py
```

### Port 8501 is already in use

Run the app on another port:

```bash
streamlit run app.py --server.port 8502
```

Then open http://localhost:8502.

## 9. Tech stack

The dashboard's direct Python dependencies are listed in requirements.txt:

- Streamlit
- Pandas
- NumPy
- Altair
- Plotly

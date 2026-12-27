# Sign Language to Speech

A machine learning project that classifies sign language inputs using a Nearest Centroid model (achieving 98.33% accuracy) with a Streamlit interface for interactive usage.

## Project Structure
- `src/` — Core training, feature extraction, and classification logic
- `app.py` — Streamlit GUI application
- `requirements.txt` — Python dependencies
- `run_app.sh` — Launcher script for the app
- `.gitignore` — Excludes local datasets (kaggle_dataset/), model weights (models/), virtual environments (.venv/), and credentials (kaggle.json)

## Setup & Usage
```bash
git clone git@github.com:fatimazahraasahli-lang/sign-language-to-speech.git
cd sign-language-to-speech
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run_app.sh
```

## Notes
- Raw datasets and trained artifacts are kept out of version control for security and repository size.
- Model evaluation reference: Nearest Centroid — 98.33% accuracy.

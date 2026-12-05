# Credit Risk API

## Motivation & Goal
This project was built to sharpen my end-to-end Machine Learning and MLOps skills. The goal is to develop a production-ready **credit-risk-api** service capable of estimating credit risk.

## Tech Stack & Tools
- **Data & ML:** pandas, scikit-learn
- **Containerization & Orchestration:** Podman / Docker, Kubernetes
- **Automation:** GitHub Actions (CI/CD)
- **Package Management:** uv

## Project Structure

    credit-risk-api/
    ├── src/credit_risk/
    │   ├── data.py          # Load and clean data
    │   ├── features.py      # Feature engineering
    │   ├── train.py         # Model pipeline, CV, and artifact saving
    │   └── api/
    │       ├── main.py      # API endpoints
    │       └── schemas.py   # Request/Response schemas
    ├── tests/
    ├── notebooks/
    │   └── 01_eda.ipynb
    ├── models/
    ├── reports/
    ├── Containerfile
    ├── k8s/
    ├── .github/workflows/
    ├── PROGRESS.md
    └── README.md

## Local Setup

### 1. Clone the repository
    git clone https://github.com/SabigBenmumin/credit-risk-api.git
    cd credit-risk-api

### 2. Install `uv` (Windows)
If you don't have `uv` installed yet, run the following command in PowerShell:

    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

### 3. Set up the virtual environment
Sync the dependencies defined in `pyproject.toml` (this will automatically set up the required Python version and virtual environment):

    uv sync

*(Optional)* If you need to explicitly pin a specific Python version locally (adjust the version to match your environment):

    uv python pin 3.12

## Usage

### Train the model
    uv run python src/credit_risk/train.py

### Run the API locally
    uv run uvicorn credit_risk.api.main:app --reload

### Run with Podman / Docker
    podman build -t credit-risk-api -f Containerfile .
    podman run -p 8000:8000 credit-risk-api
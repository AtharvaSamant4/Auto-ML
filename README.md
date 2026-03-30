# AutoML Engine

A full-stack AutoML system that automates the machine learning pipeline — from raw CSV upload to trained, ensemble model — with a modern web UI and real-time training progress.

## Features

- **Automatic task detection** — classifies as regression or classification based on target column
- **Hyperparameter optimization** — Optuna TPE search across multiple model families
- **Ensemble learning** — Caruana-style ensemble weight optimization via SLSQP
- **Experiment tracking** — MLflow integration with SQLite backend
- **Real-time job monitoring** — async training with live status polling
- **Smart data routing** — Polars for large files (>50 MB), Pandas for smaller ones
- **REST API** — FastAPI backend, easy to integrate or extend

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| ML | Scikit-learn, Optuna, MLflow |
| Data | Pandas, Polars, NumPy |
| Frontend | Next.js 16, React 19, TypeScript |
| Styling | Tailwind CSS 4, Framer Motion |

## Project Structure

```
├── app/
│   ├── main.py                  # FastAPI entry point
│   ├── api/routes.py            # REST endpoints
│   ├── core/config.py           # Directory & path config
│   ├── models/schemas.py        # Pydantic request/response models
│   ├── services/
│   │   ├── automl.py            # Pipeline orchestration
│   │   ├── ray_trainer.py       # HPO + ensemble building
│   │   ├── job_manager.py       # Job state persistence
│   │   └── inference.py         # Prediction serving
│   └── utils/
│       ├── data.py              # Preprocessing, task detection
│       └── metrics.py           # Evaluation metrics
├── frontend/                    # Next.js app
│   └── src/app/
│       ├── page.tsx             # Upload & configure
│       ├── job/[job_id]/        # Training monitor
│       ├── results/[job_id]/    # Leaderboard & metrics
│       └── predict/             # Inference UI
├── e2e_test.py                  # End-to-end tests
├── ui.py                        # Streamlit alternative UI
└── requirements.txt
```

## Getting Started

### Prerequisites

- Python 3.10+
- Node.js 18+

### Backend

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the API server
uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

### Alternative UI (Streamlit)

```bash
streamlit run ui.py
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/upload` | Upload CSV, returns preview & column stats |
| `POST` | `/train` | Start async AutoML training job |
| `GET` | `/job/{job_id}` | Poll job status and leaderboard |
| `POST` | `/predict` | Run inference with a trained model |
| `GET` | `/model/{model_id}/schema` | Get model feature schema |
| `GET` | `/model/{model_id}/feature-importance` | Get feature importance scores |

## How It Works

1. **Upload** a CSV file — the system profiles columns and auto-detects the task type
2. **Select** the target column and start training
3. **AutoML pipeline** runs in the background:
   - Preprocesses features (imputation, scaling, one-hot encoding)
   - Searches hyperparameters with Optuna across multiple algorithms
   - Builds a weighted ensemble from top candidates
   - Logs metrics and artifacts to MLflow
4. **Monitor** real-time progress via the job status page
5. **Predict** on new data using the trained model registry

## Supported Models

**Classification:** Logistic Regression, Random Forest, Gradient Boosting

**Regression:** Ridge, Random Forest, Gradient Boosting

## Running Tests

```bash
# End-to-end test (requires backend running on port 8000)
python e2e_test.py
```

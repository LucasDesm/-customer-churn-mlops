from pathlib import Path

# Chemins
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "Data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# Données
TARGET = "Churn"
RANDOM_STATE = 42
TEST_SIZE = 0.2   # part du dataset total
VAL_SIZE = 0.2    # part du dataset total, il reste 60 % pour le train

# MLflow et Optuna
TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Telco_Customer_Churn_Optuna"
N_TRIALS = 30
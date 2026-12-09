"""Central configuration so every script, notebook and the app agree on the same settings."""

from pathlib import Path

# --- Paths (resolved relative to the repository root, so they work from any directory) ---
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
IMAGES_DIR = ROOT_DIR / "images"

DATA_CSV = DATA_DIR / "iris.csv"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# --- Experiment settings ---
RANDOM_STATE = 42   # makes the split and all random models reproducible
TEST_SIZE = 0.20    # 20 % of the data is held back and used only once, for final evaluation
CV_FOLDS = 5        # stratified k-fold cross-validation used for tuning and model selection

# --- Column names (these match scikit-learn's bundled copy of the Iris data) ---
FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]
TARGET = "species"

# --- One consistent colour per species, used in every chart and in the app ---
SPECIES_COLORS = {
    "setosa": "#2A9D8F",
    "versicolor": "#E9A23B",
    "virginica": "#7B5EA7",
}
ACCENT = "#264653"

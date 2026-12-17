"""Central configuration so every magic number lives in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"

SEED = 42
WEIGHT_CAP = 47_500.0          # weights pile up exactly at this value -> physical/system cap
OUTLIER_LOG_THRESHOLD = 0.35   # |log-residual| above this => outlier label (normal noise is well below this)
TE_SMOOTHING = 15.0            # pseudo-count for target-encoding shrinkage
TE_FOLDS = 5
KNN_CITIES = 3                 # neighbours used for the geographic fallback of unseen cities
CITY_DROPOUT = 0.12            # share of training rows whose city-encoding is hidden (cold-start training)

LGB_PARAMS = dict(
    objective="huber", alpha=0.15,   # Huber on log-rate-per-mile -> robust, ~median-seeking
    learning_rate=0.03, n_estimators=900, num_leaves=31, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    reg_lambda=5.0, random_state=SEED, verbose=-1, n_jobs=-1,
)

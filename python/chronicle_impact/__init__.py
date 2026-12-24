"""chronicle-impact: Counterfactual L3 LOB Market-Impact World Model."""

__version__ = "0.2.0"

from chronicle_impact.arrow_schema import TWIN_PATH_SCHEMA, validate_twin_path_table
from chronicle_impact.train import (
    TrainingSummary,
    load_qr_hawkes_checkpoint,
    train_qr_hawkes_ssm,
)

__all__ = [
    "TWIN_PATH_SCHEMA",
    "TrainingSummary",
    "__version__",
    "load_qr_hawkes_checkpoint",
    "train_qr_hawkes_ssm",
    "validate_twin_path_table",
]

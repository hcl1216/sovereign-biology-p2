"""
Global configuration.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = DATA_DIR / "models"
RESULTS_DIR = DATA_DIR / "results"
RAW_DIR = DATA_DIR / "raw"
NETWORKS_DIR = DATA_DIR / "networks"

# Ensembl API
ENSEMBL_REST = "https://rest.ensembl.org"
ENSEMBL_VEP_BATCH_SIZE = 200
ENSEMBL_RATE_LIMIT_PER_SEC = 15

# ESM-2 defaults
ESM_DEFAULT_MODEL = "esm2_t12_35M_UR50D"
ESM_MAX_SEQ_LEN = 1022  # ESM-2 max tokens minus BOS/EOS

# Variant effect computation
VARIANT_WINDOW = 10  # ±10 residues around variant site

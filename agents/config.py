from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Your dictionary file at the root of the repo
DICT_PATH = ROOT / "hybrid_dict_optimized (1).json"

CONFIDENCE_THRESHOLD = 50.0
MIN_LENGTH_RATIO = 0.3
MAX_LENGTH_RATIO = 3.0

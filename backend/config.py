"""Backend configuration — Hugging Face repo IDs, file names, language maps."""

# Hugging Face repositories
HF_MODEL_REPO = "lwagari/saiko-lstm-model"
HF_DATA_REPO  = "lwagari/saiko-data"

# Files hosted on Hugging Face
MODEL_FILE = "lstm_trilingual.pt"        # 326 MB inference weights
VOCAB_FILE = "vocab_trilingual.pkl"      # 1.24 MB vocabulary
DICT_FILE  = "hybrid_dict_optimized.json"  # 42,739 canonical entries

# Model hyperparameters (must match training)
INPUT_DIM  = 50004
OUTPUT_DIM = 50004
EMB_DIM    = 256
HID_DIM    = 256
N_LAYERS   = 2
DROPOUT    = 0.1
MAX_DECODE = 20

# Supported languages
LANGS     = ["om", "am", "en"]
LANG_NAME = {"om": "Afaan Oromoo", "am": "አማርኛ", "en": "English"}

# Special token IDs (must match training vocab)
PAD_ID = 0
SOS_ID = 1
EOS_ID = 2
UNK_ID = 3
TAG_OM = 4
TAG_AM = 5
TAG_EN = 6

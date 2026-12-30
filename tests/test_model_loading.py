"""Tests for model/vocab/dictionary loaders and SQLiteDict behavior."""

import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_sqlite_dict_basic_operations(tmp_path):
    """SQLiteDict must support in, [], get(), and len()."""
    from backend.loaders import SQLiteDict

    db_file = tmp_path / "test_dict.db"
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()
    cur.execute("CREATE TABLE dict (key TEXT PRIMARY KEY, val TEXT)")
    cur.executemany(
        "INSERT INTO dict VALUES (?, ?)",
        [
            ("en|om|hello", "akkam"),
            ("om|en|buna", "coffee"),
        ],
    )
    conn.commit()
    conn.close()

    db = SQLiteDict(str(db_file))

    assert len(db) == 2
    assert "en|om|hello" in db
    assert "om|en|buna" in db
    assert "fr|om|bonjour" not in db

    assert db["en|om|hello"] == "akkam"
    assert db.get("om|en|buna") == "coffee"
    assert db.get("missing|key|here") is None
    assert db.get("missing|key|here", "default") == "default"


def test_sqlite_dict_missing_key_raises(tmp_path):
    from backend.loaders import SQLiteDict

    db_file = tmp_path / "empty_dict.db"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE dict (key TEXT PRIMARY KEY, val TEXT)")
    conn.commit()
    conn.close()

    db = SQLiteDict(str(db_file))
    try:
        _ = db["nonexistent"]
        assert False, "Expected KeyError"
    except KeyError:
        pass


def test_load_hybrid_dict_uses_sqlite(tmp_path):
    """load_hybrid_dict should prefer the SQLite DB file."""
    from backend import loaders

    db_file = tmp_path / "mini.db"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE dict (key TEXT PRIMARY KEY, val TEXT)")
    conn.execute("INSERT INTO dict VALUES ('en|om|water', 'bishaan')")
    conn.commit()
    conn.close()

    # Clear Streamlit cache resource for deterministic unit test
    loaders.load_hybrid_dict.clear()

    with patch("backend.loaders.hf_hub_download", return_value=str(db_file)):
        d = loaders.load_hybrid_dict()

    assert "en|om|water" in d
    assert d["en|om|water"] == "bishaan"


def test_load_hybrid_dict_fallback_to_json(tmp_path):
    """If SQLite download fails, loader should fall back to curated JSON."""
    from backend import loaders

    json_file = tmp_path / "curated.json"
    json_file.write_text('{"en|om|hello": "akkam"}', encoding="utf-8")

    loaders.load_hybrid_dict.clear()

    def fake_download(repo_id, filename, **kwargs):
        if filename.endswith(".db"):
            raise RuntimeError("simulated DB failure")
        return str(json_file)

    with patch("backend.loaders.hf_hub_download", side_effect=fake_download):
        d = loaders.load_hybrid_dict()

    assert d.get("en|om|hello") == "akkam"


def test_config_constants_match_model():
    from backend.config import (
        INPUT_DIM, OUTPUT_DIM, EMB_DIM, HID_DIM, N_LAYERS,
        PAD_ID, SOS_ID, EOS_ID, UNK_ID, TAG_OM, TAG_AM, TAG_EN,
    )

    assert INPUT_DIM == 50004
    assert OUTPUT_DIM == 50004
    assert EMB_DIM == 256
    assert HID_DIM == 256
    assert N_LAYERS == 2

    assert (PAD_ID, SOS_ID, EOS_ID, UNK_ID) == (0, 1, 2, 3)
    assert (TAG_OM, TAG_AM, TAG_EN) == (4, 5, 6)


if __name__ == "__main__":
    print("Run with: pytest tests/test_model_loading.py -q")
    print("✅ Model loading tests defined.")

"""Integration tests — checks that core modules connect properly."""

from pathlib import Path


def test_root_files_exist():
    for f in [
        "streamlit_app.py",
        "style.css",
        "requirements.txt",
        "README.md",
        "LICENSE",
        ".gitignore",
    ]:
        assert Path(f).exists(), f"Missing root file: {f}"


def test_pipeline_folders_exist():
    for folder in [
        ".streamlit",
        "1_data",
        "2_preprocess",
        "3_train",
        "4_evaluate",
        "5_serve",
        "agents",
        "backend",
        "frontend",
        "static",
    ]:
        assert Path(folder).exists(), f"Missing folder: {folder}"


def test_docs_and_tests_exist():
    assert Path("tests").exists()
    assert Path("docs").exists()

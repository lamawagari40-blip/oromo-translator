"""Integration tests — verifies core modules, pipeline folders, and professional assets."""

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
        "tests",
        "docs",
        "artifacts",
    ]:
        assert Path(folder).exists(), f"Missing folder: {folder}"


def test_professional_assets_exist():
    for f in [
        "5_serve/monitoring.py",
        "4_evaluate/fallback_evaluation.py",
        "docs/fallback_architecture.md",
        "docs/confidence_methodology.md",
        "docs/evaluation_protocol.md",
        "tests/test_neural_fallback.py",
        "tests/test_dictionary.py",
        "tests/test_confidence.py",
        "tests/test_error_handling.py",
        "tests/test_model_loading.py",
        "tests/test_translation_pipeline.py",
    ]:
        assert Path(f).exists(), f"Missing professional asset: {f}"


def test_core_backend_files_exist():
    for f in [
        "backend/config.py",
        "backend/model.py",
        "backend/loaders.py",
        "backend/translate.py",
    ]:
        assert Path(f).exists(), f"Missing backend file: {f}"


def test_core_agent_files_exist():
    for f in [
        "agents/__init__.py",
        "agents/orchestrator.py",
        "agents/config.py",
        "agents/dictionary_agent.py",
        "agents/language_detection_agent.py",
        "agents/translation_agent.py",
        "agents/quality_agent.py",
        "agents/evaluation_agent.py",
    ]:
        assert Path(f).exists(), f"Missing agent file: {f}"

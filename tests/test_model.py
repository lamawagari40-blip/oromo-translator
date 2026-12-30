"""Basic tests for the custom PyTorch model."""

from backend.config import INPUT_DIM, OUTPUT_DIM, EMB_DIM, HID_DIM


def test_model_config_values():
    assert INPUT_DIM == 50004
    assert OUTPUT_DIM == 50004
    assert EMB_DIM == 256
    assert HID_DIM == 256


def test_model_imports():
    from backend import model
    assert model is not None

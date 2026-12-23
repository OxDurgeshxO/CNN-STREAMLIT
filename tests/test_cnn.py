import os
import runpy
import pytest
import numpy as np

def test_model_weights_exist():
    assert os.path.exists("model_weights.npz"), "Model weights file missing"
    weights = np.load("model_weights.npz")
    assert len(weights.files) > 0, "Model weights must contain arrays"

def test_sample_images_exist():
    assert os.path.exists("sample_images"), "sample_images directory missing"
    samples = os.listdir("sample_images")
    assert len(samples) > 0, "sample_images should not be empty"


@pytest.fixture(scope="module")
def invert():
    """The function the app itself uses. Streamlit lets app.py run as a plain script."""
    return runpy.run_path("app.py")["invert_if_light_background"]


def item_on_background(item, background):
    """A large item that fills most of the frame but leaves the corners empty."""
    img = np.full((28, 28), background, dtype="float32")
    img[1:27, 4:24] = item
    return img


@pytest.mark.parametrize("item, background, should_invert", [
    (0.95, 0.0, False),  # pale item on black: the whole-image average used to flip this
    (0.30, 0.0, False),  # dark item on black
    (0.05, 1.0, True),   # dark item on white
    (0.90, 1.0, True),   # pale item on white
    (0.05, 0.6, True),   # dark item on light grey: the whole-image average used to miss this
])
def test_background_check_uses_corners(invert, item, background, should_invert):
    img = item_on_background(item, background)
    expected = 1.0 - img if should_invert else img
    np.testing.assert_array_equal(invert(img), expected)


def test_one_bright_corner_does_not_invert(invert):
    img = item_on_background(0.5, 0.0)
    img[:3, :3] = 1.0
    np.testing.assert_array_equal(invert(img), img)

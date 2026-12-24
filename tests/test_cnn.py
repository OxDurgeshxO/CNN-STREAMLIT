import runpy

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

SAMPLES = {
    "T-shirt": "T-shirt/top", "Trouser": "Trouser", "Pullover": "Pullover", "Dress": "Dress",
    "Coat": "Coat", "Bag": "Bag", "Ankle_boot": "Ankle boot",
}


@pytest.fixture(scope="module")
def app():
    """The app's own functions and weights. Streamlit lets app.py run as a plain script."""
    return runpy.run_path("app.py")


@pytest.mark.parametrize("sample, expected", SAMPLES.items())
def test_model_names_each_sample(app, sample, expected):
    img = Image.open(f"sample_images/{sample}.png").convert("L").resize((28, 28), Image.Resampling.LANCZOS)
    img = app["invert_if_light_background"](np.array(img).astype("float32") / 255.0)
    probs = app["predict_fashion"](img, app["weights"])
    assert app["CLASS_NAMES"][int(np.argmax(probs))] == expected


def test_page_shows_the_answer_above_the_sample_buttons():
    page = AppTest.from_file("../app.py", default_timeout=60)  # relative to this file.run()
    assert not page.exception
    shown = [s.value for s in page.success]
    assert any("T-shirt/top" in v for v in shown), f"{shown} {[type(n).__name__ for n in page.main]} {[w.value for w in page.warning]} {[e.value for e in page.error]}"
    kinds = [type(node).__name__ for node in page.main]
    assert kinds.index("Success") < kinds.index("Button")


@pytest.fixture(scope="module")
def invert(app):
    return app["invert_if_light_background"]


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

# Its own file, and first by name: AppTest renders nothing after test_cnn.py has run app.py as a plain script.
from streamlit.testing.v1 import AppTest


def test_page_shows_the_answer_above_the_sample_buttons():
    page = AppTest.from_file("../app.py", default_timeout=60).run()  # path is relative to this file
    assert not page.exception
    shown = [s.value for s in page.success]
    assert any("T-shirt/top" in v for v in shown), repr(page._tree)[:4000]
    kinds = [type(node).__name__ for node in page.main]
    assert kinds.index("Success") < kinds.index("Button")

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def open_page(name):
    return AppTest.from_file(str(ROOT / "app_pages" / name), default_timeout=60).run()


@pytest.mark.parametrize("page", ["scan.py", "results.py", "method.py"])
def test_page_opens(page):
    assert not open_page(page).exception


def test_typed_link_shows_a_warning():
    app = open_page("scan.py")
    app.segmented_control[0].set_value("Type the content").run()
    app.text_input[0].set_value("http://paypal.com.account-verify.example/login.php")
    app.button[0].click().run()
    assert not app.exception
    assert app.error and app.metric[0].label == "Model risk score"

"""Checks on the static landing page that is published at the site root.

The landing page is what a launch post links to, so it has to answer the question
without JavaScript and without the calculator's load time.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANDING = ROOT / "app" / "landing.html"


def test_landing_page_states_the_headline_number():
    html = LANDING.read_text(encoding="utf-8")
    assert "<h1>How many eval examples do I need?</h1>" in html
    assert "1,251" in html
    assert "469" in html


def test_landing_page_links_to_the_calculator():
    html = LANDING.read_text(encoding="utf-8")
    assert 'href="./calculator/"' in html
    assert 'src="./calculator.png"' in html


def test_landing_page_has_no_em_dash():
    assert "\u2014" not in LANDING.read_text(encoding="utf-8")

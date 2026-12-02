"""Streamlit app smoke tests (headless AppTest; saved runs and fake agents, no API calls)."""
import pytest
from streamlit.testing.v1 import AppTest

APP = "../app/streamlit_app.py"   # relative to this test file


def _open(page, monkeypatch):
    monkeypatch.setenv("CLAIM_APP_START_PAGE", page)
    monkeypatch.setenv("CLAIM_APP_STEP_DELAY", "0")
    return AppTest.from_file(APP, default_timeout=180).run()


def _run_button(at):
    return [b for b in at.button if b.label == "Run the agents"][0]


@pytest.mark.parametrize("page, title", [("page_review", "Review a claim"), ("page_results", "Results")])
def test_pages_render(monkeypatch, page, title):
    at = _open(page, monkeypatch)
    assert not at.exception, [e.value for e in at.exception]
    assert title in at.title[0].value


def test_select_claim_shows_narrative_before_running(monkeypatch):
    at = _open("page_review", monkeypatch)
    at.selectbox[0].set_value("C0008").run()
    assert not at.exception
    assert any("C0008" in m.value or "Single Vehicle" in m.value or "cr-claim" in m.value for m in at.markdown)
    assert not at.get("graphviz_chart"), "agents should not run before the button is pressed"
    assert at.radio[0].value.startswith("Saved run")


def test_saved_run_replays_and_shows_result(monkeypatch):
    at = _open("page_review", monkeypatch)
    at.selectbox[0].set_value("C0431").run()
    _run_button(at).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.get("graphviz_chart")
    assert any("Approve: pay the claim" in m.value for m in at.markdown)
    at.selectbox[0].set_value("C0008").run()          # changing the claim clears the old result
    assert not any("Approve: pay the claim" in m.value for m in at.markdown)


def test_claim_without_saved_run_offers_only_live(monkeypatch):
    from src.eval.evaluate import labels
    from src.ui import trace_view as V
    saved = set(V.list_claims("Test claims, version 2 (current system)")) | \
        set(V.list_claims("Validation claims, version 2"))
    unsaved = sorted(set(labels("val")) - saved)[0]
    at = _open("page_review", monkeypatch)
    at.selectbox[0].set_value(unsaved).run()
    assert at.radio[0].options == ["Live with Gemini (about $0.05, 2-3 min)"]


def test_live_run_streams_steps_with_fake_agents(monkeypatch, tmp_path):
    """Exercise live mode end to end with scripted fake agents (no API calls)."""
    from src.harness import graph as G
    from tests.test_graph import AGREE, Script
    script = Script(AGREE)
    for name in G.AGENTS:
        monkeypatch.setitem(G.AGENTS, name, script.make(name))
    monkeypatch.setenv("CLAIM_APP_RUNS_DIR", str(tmp_path))   # never touch the user's real runs/ui
    at = _open("page_review", monkeypatch)
    at.radio[0].set_value("Live with Gemini (about $0.05, 2-3 min)").run()
    _run_button(at).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert [c[0] for c in script.calls].count("supervisor") == 1
    assert at.get("graphviz_chart")
    assert any("Approve: pay the claim" in m.value for m in at.markdown)
    assert (tmp_path / "C0431.json").exists()

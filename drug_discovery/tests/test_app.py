"""Headless UI test: loads a bundled snapshot and exercises every tab (no network)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")
SNAP = Path(__file__).resolve().parents[1] / "data" / "snapshots" / "EFO_0006890.json.gz"


@pytest.mark.skipif(not SNAP.exists(), reason="snapshot not bundled")
def test_app_loads_snapshot_and_renders_all_tabs(monkeypatch):
    monkeypatch.setenv("DD_OFFLINE", "1")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    snap_btn = next(b for b in at.button if "Snapshot" in b.label)
    snap_btn.click().run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 8
    assert any("fibrosis" in t.value.lower() for t in at.title)
    # AI analysis (rule-based, offline)
    next(b for b in at.button if b.label == "Generate analysis").click().run()
    assert not at.exception, at.exception
    assert any("Competing hypotheses" in m.value for m in at.markdown)
    # QSAR
    next(b for b in at.button if b.label == "Train & evaluate").click().run()
    assert not at.exception, at.exception
    # changing weights re-ranks without error
    at.slider(key="w_clinical_maturity").set_value(0.0).run()
    assert not at.exception, at.exception

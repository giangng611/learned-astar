import importlib
from pathlib import Path

import pytest


@pytest.mark.parametrize("case", ["benefit", "regression"])
def test_archived_demo_matches_live_search(monkeypatch, capsys, case):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    demo = importlib.import_module("presentation_demo")
    _, recorded = demo.run_case(case)
    _, live = demo.run_case(case, live=True)
    for method in recorded:
        assert recorded[method]["cost"] == live[method]["cost"]
        assert recorded[method]["stats"] == live[method]["stats"]
    assert "LIVE search" in capsys.readouterr().out

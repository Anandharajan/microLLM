import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import report  # noqa: E402


def test_report_matches_the_published_page(monkeypatch, capsys):
    folder = ROOT / "results" / "p1000-olmoe"
    monkeypatch.setattr(sys, "argv", ["report", str(folder)])
    report.main()
    out = capsys.readouterr().out
    assert "| f16 | 4 | 17 | 31.4 |" in out
    assert "| f16 | 0 | 17 | 6.5, spilled |" in out
    assert "| ollama-default | 21.0 |" in out  # without the warm-up request


def test_quality_table_is_updated_in_place(tmp_path):
    path = tmp_path / "quality.json"
    path.write_text(json.dumps({"metric": "x", "entries": [{"file": "a", "kv": "f16", "kld": 1}]}))
    report.save_quality(
        [{"file": "a", "kv": "f16", "kld": 2}, {"file": "a", "kv": "q8_0", "kld": 3}], path
    )
    data = json.loads(path.read_text())
    assert data["metric"] == "x" and [e["kld"] for e in data["entries"]] == [2, 3]

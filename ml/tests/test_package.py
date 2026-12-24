import json
import re
from pathlib import Path

import pytest

import fairshare_ml
from fairshare_ml import service
from fairshare_ml.contract import AnalyzeRequest, AnalyzeResponse

ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_pyproject():
    assert re.search(r'^version = "(.+)"$', (ROOT / "pyproject.toml").read_text(), re.M).group(1) == fairshare_ml.__version__


def test_requirements_match_pyproject():
    pyproject = (ROOT / "pyproject.toml").read_text()
    runtime = re.search(r"dependencies = \[(.*?)\]", pyproject, re.S).group(1)
    declared = {re.split(r"[<>=]", d.strip().strip('",'))[0].lower() for d in runtime.split("\n") if d.strip().strip('",')}
    listed = {re.split(r"[<>=]", l.strip())[0].lower() for l in (ROOT / "requirements.txt").read_text().splitlines() if l.strip() and not l.startswith("#")}
    assert declared == listed and "torch" not in declared and "scikit-learn" not in declared


def test_every_function_the_guide_names_exists():
    guide = (ROOT / "INTEGRATION.md").read_text()
    for name in set(re.findall(r"service\.(\w+)", guide)):
        assert hasattr(service, name), name


def test_the_shipped_samples_are_valid_and_complete():
    folders = sorted((ROOT / "samples").iterdir())
    assert len(folders) == 5
    for folder in folders:
        request = json.loads((folder / "request.json").read_text())
        AnalyzeRequest.model_validate(request)
        AnalyzeResponse.model_validate(json.loads((folder / "response.json").read_text()))
        assert request["repo_path"] == "repo" and (folder / "repo" / ".git").exists()


def test_the_model_card_file_is_current():
    from fairshare_ml.model_card import render_markdown
    assert (ROOT / "MODEL_CARD.md").read_text() == render_markdown(service.model_card()), "regenerate MODEL_CARD.md"


def test_the_runtime_path_needs_no_heavy_libraries():
    """Importing the service must not pull in torch, scikit-learn or networkx (the backend installs only the runtime set)."""
    import subprocess
    import sys
    code = "import sys; import fairshare_ml.service, fairshare_ml.contract; print(sorted(m for m in ('torch','sklearn','networkx','torch_geometric','transformers') if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    assert out == "[]", out

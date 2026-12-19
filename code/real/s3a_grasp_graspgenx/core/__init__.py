"""Shared pipeline steps. numpy in, numpy out. Imports neither sim/ nor real/."""
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
EXTERNAL = Path(__file__).resolve().parents[4] / "external"


def config(name: str) -> dict:
    return yaml.safe_load((REPO / "config" / name).read_text())

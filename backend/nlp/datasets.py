"""Loads the small labelled CSV datasets bundled in backend/data."""
import csv
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_labeled(filename: str):
    with open(DATA_DIR / filename, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["label"] for r in rows]

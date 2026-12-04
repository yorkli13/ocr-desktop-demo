"""Shared project paths and local desktop preferences."""
import json
import re
import sys
from pathlib import Path

from PyQt5.QtCore import QSettings

APP_DIR = Path(__file__).resolve().parent
PROJECT = APP_DIR.parent / "project"
sys.path.insert(0, str(PROJECT))
from weight_paths import default_weight, valid_weight
RUNS_DIR = APP_DIR / "training-runs"
EVALUATION_RUNS = APP_DIR / "evaluation-runs"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
ICDAR = PROJECT / "datasets" / "icdar2013"
DATA_ROOT = ICDAR / "training-data"
DATASETS = dict.fromkeys(("det", "rec"), DATA_ROOT)


def image_name_key(path):
    name = Path(path).name.casefold()
    return tuple(int(part) if index % 2 else part
                 for index, part in enumerate(re.split(r"(\d+)", name)))


def settings():
    return QSettings("OCR-Algorithm", "OCR-Workbench")


def read_record(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}

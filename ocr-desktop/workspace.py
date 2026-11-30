"""Shared project paths and local desktop preferences."""
import json
import os
from pathlib import Path

from PyQt5.QtCore import QSettings

APP_DIR = Path(__file__).resolve().parent
PROJECT = APP_DIR.parent / "project"
RUNS_DIR = APP_DIR / "training-runs"
EVALUATION_RUNS = APP_DIR / "evaluation-runs"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
DATA_ROOT = Path(os.environ.get("OCR_DATA_ROOT", "D:/lyk/01_深度学习/ocr/3/task_1"))
DATASETS = {
    "det": DATA_ROOT / "model_1/split_data/ocr_dataset",
    "rec": DATA_ROOT / "model_2/split_data/ocr_dataset",
}


def settings():
    return QSettings("OCR-Algorithm", "OCR-Workbench")


def default_weight(branch):
    return PROJECT / "models" / branch / "best.pth"


def valid_weight(path, branch):
    hyps = path.parent / "hyps"
    return (
        path.suffix.lower() == ".pth"
        and path.is_file()
        and (hyps / f"ocr_{branch}_config.yaml").is_file()
        and (branch != "det" or (hyps / "ocr_det_aug_params.yaml").is_file())
    )


def read_record(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}

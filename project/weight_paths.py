"""Resolve the same default model files for the CLI and the desktop."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
RUNS_DIR = PROJECT.parent / "ocr-desktop" / "training-runs"


def valid_weight(path, branch):
    hyps = path.parent / "hyps"
    return (
        (path.suffix == ".kenexs" or path.suffix.lower() == ".pth")
        and path.is_file()
        and (hyps / f"ocr_{branch}_config.yaml").is_file()
        and (branch != "det" or (hyps / "ocr_det_aug_params.yaml").is_file())
    )


def default_weight(branch):
    folder = PROJECT / "models" / branch
    public = (RUNS_DIR / "det-icdar2013-public-500" / "best.kenexs"
              if branch == "det" else folder / "public-pretrain.pth")
    if valid_weight(public, branch) and (branch == "det" or (folder / "best.kenexs").is_file()):
        return public
    checkpoint = folder / "best.pth"
    packaged = folder / "best.kenexs"
    return packaged if not valid_weight(checkpoint, branch) and valid_weight(packaged, branch) else checkpoint

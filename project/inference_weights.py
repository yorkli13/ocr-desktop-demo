"""Prepare the REC public initialization weights for standalone inference."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import tempfile


@contextmanager
def inference_rec_weight(weight):
    weight = Path(weight).resolve()
    if weight.name != "public-pretrain.pth":
        yield weight
        return

    import torch
    from utils.pth2kenexs import KenexsLoader

    template = weight.with_name("best.kenexs")
    if not template.is_file():
        raise FileNotFoundError(f"REC public weights require inference metadata from {template}")
    reference = KenexsLoader().load(str(template))
    checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
    metadata = {key: reference[key] for key in ("config", "model_config", "height", "width")
                if key in reference}
    del reference
    with tempfile.TemporaryDirectory(prefix="ocr-rec-") as directory:
        packaged = Path(directory) / "public.pth"
        shutil.copytree(weight.parent / "hyps", packaged.parent / "hyps")
        torch.save({**metadata, **checkpoint}, packaged)
        yield packaged

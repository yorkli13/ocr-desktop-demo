"""Train a PP-OCRv3 branch on a TrainPlatform-exported dataset."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Lib"))
sys.path.insert(0, str(ROOT / "project"))

REC_HEIGHTS = (24, 32, 40, 48)


def validate_dimensions(branch, height, width):
    if branch == "det" and (min(height, width) < 32 or height % 32 or width % 32):
        raise ValueError("DET 输入高度和宽度须为 32 的正整数倍。")
    if branch == "rec" and (height not in REC_HEIGHTS or width < 32 or width % 8):
        raise ValueError("REC 输入高度可选 24、32、40、48，宽度须为不小于 32 的 8 的倍数。")


class Progress:
    last = None

    def put(self, message):
        value = int(message.get("progress", 0))
        if value != self.last:
            self.last = value
            print(f"OCR_PROGRESS {value}", flush=True)


def train(args):
    if args.annotations:
        from training_dataset import prepare_dataset

        prepare_dataset(args.annotations, args.dataset, args.branch)
    image_root = args.dataset / "images"
    required = image_root / "crop_img" if args.branch == "rec" else image_root
    if not required.is_dir():
        raise FileNotFoundError(f"数据集缺少目录：{required}")
    split = args.dataset / f"{args.branch}_split"
    for name in ("train", "val"):
        labels = split / f"{name}.txt"
        if not labels.is_file() or not labels.read_text(encoding="utf-8-sig").strip():
            raise ValueError(f"缺少有效的标注清单：{labels}")
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("轮次和批量大小必须大于零。")

    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    os.environ["CUDA_VISIBLE_DEVICES"] = visible_devices.split(",")[0] if args.device == "gpu" else ""

    import torch
    import yaml
    from kenexs_dl.deepLearning_ocr.train import Trainer
    from utils.pth2kenexs import KenexsLoader

    class StoppableTrainer(Trainer):
        def stop_training(self):
            if (args.output / ".stop").is_file():
                raise RuntimeError("已停止训练")
            super().stop_training()

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model_dir = ROOT / "project" / "models" / args.branch
    config_name = f"ocr_{args.branch}_config.yaml"
    hyps = model_dir / "hyps"
    cfg = yaml.safe_load((hyps / config_name).read_text(encoding="utf-8"))
    height = args.height if args.height is not None else cfg["train"]["height"]
    width = args.width if args.width is not None else cfg["train"]["width"]
    validate_dimensions(args.branch, height, width)
    cfg["train"].update(height=height, width=width)
    cfg["train"].update(epoch=args.epochs, batch_size=args.batch_size, stop_train=False)
    cfg["train"]["loader"]["drop_last"] = False
    cfg["Global"]["pretrained_model"] = ""
    loader = KenexsLoader()
    initial = args.initial_weight or model_dir / "best.pth"
    if args.initial_weight is None and not initial.is_file():
        initial = model_dir / "best.kenexs"
    if initial.suffix == ".kenexs":
        checkpoint = loader.load(str(initial))
    else:
        checkpoint = torch.load(initial, map_location="cpu", weights_only=True)
    model_config = checkpoint.get("model_config")
    if model_config is None:
        from kenexs_dl.deepLearning_ocr.ocr_config import det_v3, rec_v3
        model_config = det_v3.config if args.branch == "det" else rec_v3.config
    with TemporaryDirectory(prefix="ocr-train-") as work:
        config = Path(work) / config_name
        config.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        trainer = StoppableTrainer(
            Progress(), str(config), str(args.augmentation or hyps / f"ocr_{args.branch}_aug_params.yaml"),
            deepcopy(model_config), str(image_root), f"ocr_{args.branch}", args.device,
            None, str(args.output), mode="train_eval", area_control_path=str(hyps),
        )
        trainer.model.load_state_dict(checkpoint["state_dict"], strict=True)
        del checkpoint
        try:
            trainer.train()
        finally:
            for name in ("best", "last"):
                if (args.output / f"{name}.kenexs.tmp").is_file():
                    loader.save_encrypted(str(args.output), name)
    if not any(all((args.output / f"{name}{suffix}").is_file() for name in ("best", "last"))
               for suffix in (".pth", ".kenexs")):
        raise RuntimeError("训练未生成完整的最佳权重和末轮权重，请检查日志。")
    print(f"训练完成：{args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=("det", "rec"))
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--height", type=int, help="Override the model input height.")
    parser.add_argument("--width", type=int, help="Override the model input width.")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--augmentation", type=Path)
    parser.add_argument("--initial-weight", type=Path)
    args = parser.parse_args()
    try:
        train(args)
    except Exception as error:
        if (args.output / ".stop").is_file() and str(error) == "已停止训练":
            print("训练已停止，已保存的检查点仍可使用。", flush=True)
            return 2
        print(f"训练失败：{error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import argparse
import json
import os
import sys
from pathlib import Path
from queue import SimpleQueue

from inference_weights import inference_rec_weight
from weight_paths import default_weight

ROOT = Path(__file__).resolve().parent
repository = ROOT.parent
lib = os.environ.get("OCR_LIB")
for location in ([Path(lib)] if lib else [
    repository / "Lib",
    repository.parent / "deeplearning" / "TrainPlatform" / "deeplearning" / "Lib",
]):
    if (location / "kenexs_dl").is_dir():
        sys.path.insert(0, str(location))
        break


def main():
    parser = argparse.ArgumentParser(description="Run OCR on a directory of images.")
    parser.add_argument("--images", type=Path, default=ROOT / "samples")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--det", type=Path, default=default_weight("det"))
    parser.add_argument("--rec", type=Path, default=default_weight("rec"))
    parser.add_argument("--cls", type=Path, help="Optional direction classifier checkpoint.")
    args = parser.parse_args()

    if not args.images.is_dir() or not any(
        path.is_file() and path.suffix.lower() in {".bmp", ".jpg", ".png"}
        for path in args.images.iterdir()
    ):
        parser.error(f"No BMP, JPG or PNG images found in {args.images}")
    for weight in filter(None, (args.det, args.rec, args.cls)):
        if not weight.is_file():
            parser.error(f"Checkpoint not found: {weight}")

    from kenexs_dl.deepLearning_ocr.infer_ocr import multiple_image_ocr

    messages = SimpleQueue()
    with inference_rec_weight(args.rec) as rec:
        multiple_image_ocr(
            messages, str(args.det.resolve()), str(rec),
            str(args.images.resolve()), str(ROOT), str(args.output.resolve()),
            cls_path=str(args.cls.resolve()) if args.cls else None,
            use_cls=args.cls is not None,
        )
    while not messages.empty():
        message = messages.get()
        if message == "done":
            result = (args.output / "infer_results.json").resolve()
            predictions = json.loads(result.read_text(encoding="utf-8"))
            print(f"Processed {len(predictions)} image(s). Results: {result}")
            return 0
        if isinstance(message, str) and message.startswith("error"):
            print(f"OCR failed: {message[5:]}", file=sys.stderr)
            return 1

    print("OCR did not report completion.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Score OCR predictions and evaluate REC on ground-truth text crops."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from rapidfuzz.distance import Levenshtein
from shapely.geometry import Polygon

from demo import ROOT, default_weight
from kenexs_dl.deepLearning_ocr.infer_ocr import (
    clockwise_sort_points, get_rotate_crop_img, load_model,
    rec_post_process, rec_pre_process,
)
from kenexs_dl.deepLearning_ocr.torchocr.metrics.eval_det_iou import DetectionIoUEvaluator


def normalize(text):
    return text.strip().casefold()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/svhn/test")
    parser.add_argument("--results", type=Path, default=ROOT / "results/svhn")
    parser.add_argument("--rec", type=Path, default=default_weight("rec"))
    args = parser.parse_args()
    dataset = args.dataset
    results_dir = args.results
    predictions = json.loads((results_dir / "infer_results.json").read_text(encoding="utf-8"))
    annotations = {
        path: json.loads(labels)
        for path, labels in (
            line.split("\t", 1)
            for line in (dataset / "test.txt").read_text(encoding="utf-8").splitlines()
        )
    }
    if {path.split("/")[-1] for path in annotations} != predictions.keys():
        raise ValueError("Prediction filenames do not match the annotated test set.")

    weight = args.rec.resolve()
    params = yaml.safe_load((weight.parent / "hyps/ocr_rec_config.yaml").read_text(encoding="utf-8"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    model, config, height, width = load_model(str(weight), device, params)
    evaluator = DetectionIoUEvaluator()
    detection = []
    end_to_end = []
    recognition = {}
    exact = 0
    edit_distance = 0.0
    word_count = 0

    with torch.inference_mode():
        for path, labels in annotations.items():
            words = [
                {**label, "ignore": label["transcription"] in ("#", "###")}
                for label in labels if Polygon(label["points"]).is_valid
            ]
            name = path.split("/")[-1]
            prediction = predictions[name]
            boxes = [
                {"points": box, "text": text}
                for box, text in zip(prediction.get("box", []), prediction.get("text", []), strict=True)
                if Polygon(box).is_valid
            ]
            score = evaluator.evaluate_image(words, boxes)
            matches = sum(
                normalize(words[pair["gt"]]["transcription"]) == normalize(boxes[pair["det"]]["text"])
                for pair in score["pairs"]
            )
            detection.append(score)
            end_to_end.append({**score, "detMatched": matches})

            image = cv2.imdecode(np.fromfile(dataset / path, dtype=np.uint8), cv2.IMREAD_COLOR)
            samples = [word for word in words if not word["ignore"]]
            crops = []
            for word in samples:
                points = np.asarray(word["points"], dtype=np.float32)
                quad = cv2.boxPoints(cv2.minAreaRect(points))
                crops.append(get_rotate_crop_img(image, clockwise_sort_points(quad)))
            if not crops:
                continue
            tensor = rec_pre_process(crops, height, width, config, device)
            texts = rec_post_process(model(tensor)["res"].cpu().numpy(), config)
            recognition[name] = [
                {"label": word["transcription"], "text": text, "score": confidence}
                for word, (text, confidence) in zip(samples, texts, strict=True)
            ]
            for item in recognition[name]:
                expected = normalize(item["label"])
                actual = normalize(item["text"])
                exact += expected == actual
                edit_distance += Levenshtein.normalized_distance(expected, actual)
                word_count += 1

    metrics = {
        "images": len(annotations),
        "iou_threshold_exclusive": evaluator.iou_constraint,
        "detection": evaluator.combine_results(detection),
        "recognition_ground_truth_crops": {
            "words": word_count,
            "exact_matches": exact,
            "accuracy": exact / word_count,
            "normalized_edit_similarity": 1 - edit_distance / word_count,
        },
        "end_to_end": evaluator.combine_results(end_to_end),
        "detection_matches": sum(item["detMatched"] for item in detection),
        "end_to_end_matches": sum(item["detMatched"] for item in end_to_end),
    }
    for filename, data in (("metrics.json", metrics), ("recognition.json", recognition)):
        (results_dir / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

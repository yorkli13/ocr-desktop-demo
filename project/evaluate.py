"""Score OCR predictions and evaluate REC on ground-truth text crops."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from rapidfuzz.distance import Levenshtein
from shapely.errors import ShapelyError
from shapely.geometry import Polygon

from annotation_geometry import validate_label_overlap
from demo import ROOT, default_weight
from inference_weights import inference_rec_weight
from kenexs_dl.deepLearning_ocr.infer_ocr import (
    clockwise_sort_points, get_rotate_crop_img, load_model,
    rec_post_process, rec_pre_process,
)
from kenexs_dl.deepLearning_ocr.torchocr.metrics.eval_det_iou import DetectionIoUEvaluator


def normalize(text):
    return text.strip().casefold()


def review_matches(evaluator, score, words, boxes):
    # TrainPlatform's evaluator computes pairs but omits them from its result.
    targets = [Polygon(word["points"]) for word in words]
    candidates = [Polygon(box["points"]) for box in boxes]
    ignored = [target for word, target in zip(words, targets) if word["ignore"]]
    available = {
        index for index, box in enumerate(candidates)
        if not any(box.area and box.intersection(target).area / box.area > evaluator.area_precision_constraint
                   for target in ignored)
    }
    eligible = available.copy()
    if len(eligible) != score["detCare"]:
        raise ValueError("Review boxes disagree with the detector evaluator.")
    if "pairs" in score:
        return score["pairs"], eligible
    pairs = []
    for gt, (word, target) in enumerate(zip(words, targets)):
        if word["ignore"]:
            continue
        for det in sorted(available):
            box = candidates[det]
            if target.intersection(box).area / target.union(box).area > evaluator.iou_constraint:
                available.remove(det)
                pairs.append({"gt": gt, "det": det})
                break
    if len(pairs) != score["detMatched"]:
        raise ValueError("Reconstructed detection pairs disagree with the detector evaluator.")
    return pairs, eligible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/icdar2013/test")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--image-map", type=Path)
    parser.add_argument("--results", type=Path, default=ROOT / "results/icdar2013")
    parser.add_argument("--rec", type=Path, default=default_weight("rec"))
    args = parser.parse_args()
    dataset = args.manifest.parent if args.manifest else args.dataset
    manifest = args.manifest or dataset / "test.txt"
    results_dir = args.results
    predictions = json.loads((results_dir / "infer_results.json").read_text(encoding="utf-8"))
    annotations = {}
    for number, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            path, raw_labels = line.split("\t", 1)
            labels = json.loads(raw_labels)
            if not path or path in annotations or not isinstance(labels, list):
                raise ValueError
        except ValueError as error:
            raise ValueError(f"{manifest.name} 第 {number} 行的评测标注格式无效或图片重复。") from error
        for index, label in enumerate(labels, 1):
            try:
                points = label["points"]
                text = label["transcription"]
                polygon = Polygon(points)
                if (not polygon.is_valid or polygon.area <= 0 or not isinstance(text, str)
                        or not text.strip()):
                    raise ValueError
            except (KeyError, TypeError, ValueError, IndexError, OverflowError, ShapelyError) as error:
                raise ValueError(f"{manifest.name} 第 {number} 行，图片 {path} 的第 {index} 个文字框无效。") from error
        annotations[path] = (number, labels)
    names = (json.loads(args.image_map.read_text(encoding="utf-8")) if args.image_map
             else {path: Path(path).name for path in annotations})
    if (not isinstance(names, dict) or names.keys() != annotations.keys()
            or any(not isinstance(name, str) or not name for name in names.values())):
        raise ValueError("图片名称映射必须为每张标注图片提供一个有效的预测文件名。")
    prediction_names = set(names.values())
    if len(prediction_names) != len(names):
        raise ValueError("多张标注图片对应同一个预测文件名。请使用唯一文件名，或通过 --image-map 提供一一对应的映射。")
    if not isinstance(predictions, dict) or prediction_names != predictions.keys():
        raise ValueError("预测文件名与评测标注不一致。")

    weight = args.rec.resolve()
    params = yaml.safe_load((weight.parent / "hyps/ocr_rec_config.yaml").read_text(encoding="utf-8"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    with inference_rec_weight(weight) as rec:
        model, config, height, width = load_model(str(rec), device, params)
    evaluator = DetectionIoUEvaluator()
    detection = []
    end_to_end = []
    recognition = {}
    review = {}
    review_context = {}
    exact = 0
    edit_distance = 0.0
    word_count = 0

    with torch.inference_mode():
        for path, (number, labels) in annotations.items():
            source = dataset / path
            try:
                image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
            except (OSError, cv2.error) as error:
                raise ValueError(f"{manifest.name} 第 {number} 行，无法读取评测图片 {path}。") from error
            if image is None:
                raise ValueError(f"{manifest.name} 第 {number} 行，无法读取评测图片 {path}。")
            validate_label_overlap(labels, image.shape, f"{manifest.name} 第 {number} 行，图片 {path}")
            words = [
                {**label, "ignore": label["transcription"] in ("#", "###")}
                for label in labels
            ]
            name = names[path]
            prediction = predictions[name]
            predicted_boxes = prediction.get("box", [])
            predicted_texts = prediction.get("text", [])
            if len(predicted_boxes) != len(predicted_texts):
                raise ValueError(f"{name}: mismatched box and text counts")
            boxes = [
                {"points": box, "text": text}
                for box, text in zip(predicted_boxes, predicted_texts)
                if Polygon(box).is_valid
            ]
            score = evaluator.evaluate_image(words, boxes)
            pairs, eligible = review_matches(evaluator, score, words, boxes)
            matches = 0
            issues = []
            for match in pairs:
                word, box = words[match["gt"]], boxes[match["det"]]
                if normalize(word["transcription"]) == normalize(box["text"]):
                    matches += 1
                else:
                    issues.append({"kind": "recognition", "label": word, "prediction": box})
            matched_gt = {pair["gt"] for pair in pairs}
            matched_det = {pair["det"] for pair in pairs}
            issues.extend({"kind": "miss", "label": word}
                          for index, word in enumerate(words) if not word["ignore"] and index not in matched_gt)
            issues.extend({"kind": "false_positive", "prediction": boxes[index]}
                          for index in sorted(eligible - matched_det))
            if issues:
                review[path] = issues
                review_context[path] = {
                    "label": [word["points"] for word in words],
                    "prediction": [box["points"] for box in boxes],
                }
            detection.append(score)
            end_to_end.append({**score, "detMatched": matches})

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
            if len(samples) != len(texts):
                raise ValueError(f"{name}: mismatched crop and text counts")
            recognition[name] = [
                {"label": word["transcription"], "text": text, "score": confidence}
                for word, (text, confidence) in zip(samples, texts)
            ]
            for item in recognition[name]:
                expected = normalize(item["label"])
                actual = normalize(item["text"])
                exact += expected == actual
                edit_distance += Levenshtein.normalized_distance(expected, actual)
                word_count += 1

    if not word_count:
        raise ValueError("No valid labeled words are available for recognition evaluation.")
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
    for filename, data in (("review.json", {"dataset": str(dataset.resolve()), "manifest": str(manifest.resolve()),
                                           "images": review, "context": review_context}),
                           ("recognition.json", recognition), ("metrics.json", metrics)):
        (results_dir / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

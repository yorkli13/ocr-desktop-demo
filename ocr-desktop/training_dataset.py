"""Build the training layouts consumed by TrainPlatform from an OCR manifest."""
import hashlib
import json
import random

from annotation_geometry import validate_label_overlap
from label_files import read_labels


def prepare_dataset(source, dataset, branch):
    import cv2
    import numpy as np
    from shapely.geometry import Polygon

    if branch == "rec":
        from kenexs_dl.deepLearning_ocr.infer_ocr import clockwise_sort_points, get_rotate_crop_img

    images = read_labels(source)
    groups = {}
    for path, labels in images.items():
        if not path.is_file():
            raise ValueError(f"标注引用的图片不存在：{path}")
        for label in labels:
            text = label["transcription"]
            polygon = Polygon(label["points"])
            if not polygon.is_valid or polygon.area <= 0:
                raise ValueError(f"标注含无效文字框：{path.name}")
            if not text.strip() or any(char in text for char in "\t\r\n"):
                raise ValueError(f"文字标注为空或包含制表符、换行：{path.name}")
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法读取训练图片：{path}")
        validate_label_overlap(labels, image.shape, f"{source.name}，图片 {path}")
        if branch == "rec":
            labels = [label for label in labels if label["transcription"] not in ("#", "###")]
            if not labels:
                continue
        fingerprint = (image.shape, hashlib.sha256(image).digest())
        groups.setdefault(fingerprint, []).append((path, labels))
    usable = list(groups.values())
    if len(usable) < 2:
        raise ValueError("训练和验证各需要至少一张内容不同的可用原图。")

    random.Random(42).shuffle(usable)
    val_size = max(1, round(len(usable) * 0.2))
    parts = {"train": usable[val_size:], "val": usable[:val_size]}
    if branch == "det":
        positive = [index for index, group in enumerate(usable) if any(
            row["transcription"] not in ("#", "###") for _, rows in group for row in rows
        )]
        if len(positive) < 2:
            raise ValueError("检测训练和验证各需要至少一组内容不同、含有效文字框的图片。")
        if positive[0] >= val_size or positive[-1] < val_size:
            remainder = [group for index, group in enumerate(usable) if index not in positive[:2]]
            parts = {"train": [usable[positive[0]], *remainder[val_size - 1:]],
                     "val": [usable[positive[1]], *remainder[:val_size - 1]]}
    if len(groups) < sum(map(len, groups.values())):
        print(f"同内容图片按组划分：{sum(map(len, groups.values()))} 张图片，共 {len(groups)} 组。", flush=True)

    image_root = dataset / "images"
    crop_root = image_root / "crop_img"
    split = dataset / f"{branch}_split"
    split.mkdir(parents=True)
    (crop_root if branch == "rec" else image_root).mkdir(parents=True)
    for name, split_groups in parts.items():
        entries = [entry for group in split_groups for entry in group]
        lines = []
        for image_index, (path, labels) in enumerate(entries):
            if branch == "det":
                det_labels = [{**label, "transcription": "###"} if label["transcription"] == "#"
                              else label for label in labels]
                lines.append(f"{path}\t{json.dumps(det_labels, ensure_ascii=False)}")
                continue
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"无法读取训练图片：{path}")
            for label_index, label in enumerate(labels):
                points = np.asarray(label["points"], dtype=np.float32)
                quad = clockwise_sort_points(cv2.boxPoints(cv2.minAreaRect(points)))
                if min(np.linalg.norm(quad[0] - quad[1]), np.linalg.norm(quad[1] - quad[2])) < 1:
                    raise ValueError(f"文字框太小，无法裁图：{path.name}")
                crop = get_rotate_crop_img(image, quad)
                file = f"{name}-{image_index}-{label_index}.png"
                ok, encoded = cv2.imencode(".png", crop)
                if not ok:
                    raise ValueError(f"无法保存文字裁图：{path.name}")
                encoded.tofile(crop_root / file)
                lines.append(f"{file}\t{label['transcription']}")
        (split / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{name}: {len(entries)} 张原图，{len(lines)} 条训练清单记录", flush=True)

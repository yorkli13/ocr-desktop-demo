"""Read and write OCR annotation manifests."""
import json
import math
import os
import tempfile
from pathlib import Path


def read_labels(source):
    images = {}
    for number, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            name, payload = line.split("\t", 1)
            rows = json.loads(payload)
            image = (source.parent / name).resolve()
            if not name or not isinstance(rows, list) or image in images:
                raise ValueError()
            for row in rows:
                points = row["points"]
                if not isinstance(row["transcription"], str) or len(points) < 3:
                    raise ValueError()
                if any(len(point) != 2 or any(type(v) not in (int, float) or not math.isfinite(v)
                                              for v in point) for point in points):
                    raise ValueError()
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            raise ValueError(f"{source.name} 第 {number} 行的 OCR 标注格式无效。") from error
        images[image] = rows
    return images


def write_labels(target, images):
    lines = []
    for image, annotations in images.items():
        try:
            name = Path(os.path.relpath(image, target.parent)).as_posix()
        except ValueError:
            name = image.as_posix()
        lines.append(name + "\t" + json.dumps(annotations, ensure_ascii=False))
    with tempfile.NamedTemporaryFile(dir=target.parent, mode="w", encoding="utf-8",
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write("\n".join(lines) + "\n")
            stream.close()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)

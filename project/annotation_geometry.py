"""Check that each OCR annotation covers part of its source image."""
from shapely.geometry import Polygon, box


def validate_label_overlap(labels, image_shape, location):
    height, width = image_shape[:2]
    image_area = box(0, 0, width, height)
    for index, label in enumerate(labels, 1):
        if Polygon(label["points"]).intersection(image_area).area <= 0:
            raise ValueError(f"{location} 的第 {index} 个文字框完全位于图像外。")

"""Run the pinned TorchVision detector in an isolated, time-limited process."""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

WEIGHTS_URL = "https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
WEIGHTS_SHA256 = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"


def select_birds(labels, scores, boxes, bird_label, width, height):
    detections = []
    count = 0
    for label, score, box in zip(labels, scores, boxes):
        if int(label) != bird_label or float(score) < 0.25:
            continue
        count += 1
        if len(detections) >= 10:
            continue
        x1, y1, x2, y2 = box
        normalized = [
            max(0.0, min(1.0, float(v) / size))
            for v, size in zip((x1, y1, x2, y2), (width, height, width, height))
        ]
        detections.append({"score": round(float(score), 3), "box": [round(v, 3) for v in normalized]})
    return {"bird_count": count, "detections": detections, "boxes_truncated": count > len(detections)}


def weights_path():
    import requests

    directory = Path(
        os.environ.get("BIRD_DETECTION_MODEL_DIR", str(Path(tempfile.gettempdir()) / "bird-detector"))
    )
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == WEIGHTS_SHA256:
        return target
    temporary = None
    try:
        with requests.get(WEIGHTS_URL, stream=True, timeout=(5, 20)) as response:
            response.raise_for_status()
            digest = hashlib.sha256()
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as output:
                temporary = Path(output.name)
                size = 0
                for chunk in response.iter_content(1024 * 1024):
                    size += len(chunk)
                    if size > 20 * 1024 * 1024:
                        raise ValueError("Model too large")
                    digest.update(chunk)
                    output.write(chunk)
        if digest.hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Model checksum mismatch")
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def main():
    import torch
    from PIL import Image
    from torchvision.models.detection import (
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large,
    )

    paths = json.load(sys.stdin)
    if not isinstance(paths, list) or not 1 <= len(paths) <= 8:
        raise ValueError("Invalid frames")
    torch.set_num_threads(2)
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(weights_path(), map_location="cpu", weights_only=True))
    model.eval()
    bird_label = weights.meta["categories"].index("bird")
    results = []
    with torch.inference_mode():
        for path in paths:
            with Image.open(path) as original:
                image = original.convert("RGB")
                prediction = model([weights.transforms()(image)])[0]
                results.append(
                    select_birds(
                        prediction["labels"].tolist(),
                        prediction["scores"].tolist(),
                        prediction["boxes"].tolist(),
                        bird_label,
                        image.width,
                        image.height,
                    )
                )
    json.dump(results, sys.stdout)


if __name__ == "__main__":
    main()

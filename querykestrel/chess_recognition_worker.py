"""Isolated process for the vendored chess-diagram recognizer."""

import json
import os
import sys
import types
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    source = root / "vendor" / "chess_diagram_to_fen"
    image_path = Path(sys.argv[1])
    models = Path(sys.argv[2])
    os.chdir(source)
    sys.path.insert(0, str(source))
    os.environ.setdefault("MPLCONFIGDIR", str(models / "matplotlib"))
    # Upstream imports SVG generation for training even when only inferring.
    cairo = types.ModuleType("cairosvg")

    def no_svg(*args, **kwargs):
        raise RuntimeError("SVG generation is not available in inference")

    cairo.svg2png = no_svg
    sys.modules["cairosvg"] = cairo
    import torch
    import torchvision.models as vision_models
    import torchvision.models.segmentation as segmentation_models
    from PIL import Image

    # Complete, strictly loaded chess checkpoints replace these backbone weights.
    for owner, name in (
        (vision_models, "regnet_x_800mf"),
        (vision_models, "convnext_tiny"),
        (segmentation_models, "lraspp_mobilenet_v3_large"),
    ):
        original = getattr(owner, name)

        def no_pretrained(*args, _original=original, _name=name, **kwargs):
            kwargs["weights"] = None
            if _name == "lraspp_mobilenet_v3_large":
                kwargs["weights_backbone"] = None
            return _original(*args, **kwargs)

        setattr(owner, name, no_pretrained)
    import chess_diagram_to_fen as recognizer

    torch.set_num_threads(2)
    loaded = recognizer._get_models("chess")
    for category, pattern in (
        ("existence", "best_model_existence_*.pth"),
        ("bbox", "best_model_quad_*.pth"),
        ("image_rotation", "best_model_image_rotation_*.pth"),
        ("fen", "best_model_position_*.pth"),
        ("orientation", "best_model_orientation_*.pth"),
    ):
        paths = list(models.glob(pattern))
        if len(paths) != 1:
            raise ValueError("Required chess model missing or ambiguous")
        getattr(loaded, category).set_model_path(str(paths[0]))
    with Image.open(image_path) as image:
        result = recognizer.get_fen(image, game="chess", auto_rotate_image=True, auto_rotate_board=True)
    print(
        json.dumps(
            {
                "placement": result.fen.split()[0] if result and result.fen else None,
                "board_flipped": result.board_is_flipped if result else None,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

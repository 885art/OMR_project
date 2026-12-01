"""Launch official YOLOv9 scripts with current-PyTorch compatibility."""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

import torch
from PIL import ImageFont


def patch_pillow_font_getsize() -> None:
    """Restore the legacy Pillow API used by the official YOLOv9 plots."""
    if hasattr(ImageFont.FreeTypeFont, "getsize"):
        return

    def getsize(font, text, *args, **kwargs):
        left, top, right, bottom = font.getbbox(text, *args, **kwargs)
        return right - left, bottom - top

    ImageFont.FreeTypeFont.getsize = getsize


NONFINITE_LOSS_DIR_ENV = "OMR_NONFINITE_LOSS_DIR"
NONFINITE_LOSS_MAX_DUMPS = 20


def install_nonfinite_loss_probe(output_dir: Path) -> None:
    """Save the first batch of each epoch whose training loss is not finite.

    YOLOv9 logs the running epoch mean, so one inf batch turns the whole epoch's
    box_loss into inf.  The running mean first becomes non-finite exactly at the
    offending batch; this probe dumps that batch's paths, post-augmentation
    targets, and uint8 images.  It only reads training state.
    """
    import json
    import math

    from utils.callbacks import Callbacks

    output_dir.mkdir(parents=True, exist_ok=True)
    original_run = Callbacks.run
    state = {"previous_finite": True, "dumps": 0}

    def run(self, hook, *args, **kwargs):
        if hook == "on_train_epoch_start":
            state["previous_finite"] = True  # mloss restarts from zero each epoch
        elif hook == "on_train_batch_end" and len(args) >= 6:
            _, ni, imgs, targets, paths, mloss = args[:6]
            values = [float(value) for value in mloss]
            finite = all(math.isfinite(value) for value in values)
            if (not finite and state["previous_finite"]
                    and state["dumps"] < NONFINITE_LOSS_MAX_DUMPS):
                stem = output_dir / f"nonfinite_batch_{int(ni):09d}"
                torch.save(
                    {"images_uint8": (imgs.detach() * 255).round().to(torch.uint8).cpu(),
                     "targets": targets.detach().cpu()},
                    stem.with_suffix(".pt"),
                )
                stem.with_suffix(".json").write_text(json.dumps({
                    "global_batch_index": int(ni),
                    "running_mean_losses_box_cls_dfl": values,
                    "paths": [str(path) for path in paths],
                    "targets_img_cls_xywhn": targets.detach().cpu().tolist(),
                }, indent=1), encoding="utf-8")
                state["dumps"] += 1
                print(f"NONFINITE LOSS PROBE: saved batch {ni} to {stem}", flush=True)
            state["previous_finite"] = finite
        return original_run(self, hook, *args, **kwargs)

    Callbacks.run = run


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yolov9-root", type=Path, required=True)
    parser.add_argument("--script", default="train_dual.py")
    args, forwarded = parser.parse_known_args()
    root = args.yolov9_root.expanduser().resolve()
    script = (root / args.script).resolve()
    if not script.is_file() or root not in script.parents:
        raise FileNotFoundError(script)

    config_dir = (
        Path(__file__).resolve().parents[1] / "outputs" / "yolov9_config"
    )
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLOV5_CONFIG_DIR"] = str(config_dir)
    sys.path.insert(0, str(root))

    original_load = torch.load

    def compatible_load(*load_args, **load_kwargs):
        load_kwargs.setdefault("weights_only", False)
        return original_load(*load_args, **load_kwargs)

    torch.load = compatible_load
    patch_pillow_font_getsize()
    probe_dir = os.environ.get(NONFINITE_LOSS_DIR_ENV)
    if probe_dir:
        install_nonfinite_loss_probe(Path(probe_dir).expanduser())
    sys.argv = [str(script), *forwarded]
    runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

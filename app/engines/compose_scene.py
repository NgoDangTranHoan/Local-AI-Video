from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def _read_character(path: Path) -> tuple[np.ndarray, np.ndarray]:
    source = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if source is None:
        raise RuntimeError(f"Cannot read character image: {path}")

    if source.ndim == 3 and source.shape[2] == 4 and np.min(source[:, :, 3]) < 250:
        return source[:, :, :3], source[:, :, 3]

    image = source[:, :, :3] if source.ndim == 3 else cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
    height, width = image.shape[:2]
    if width < 4 or height < 4:
        raise RuntimeError("Character image is too small to separate from its background.")

    # GrabCut is a local, weight-free cutout fallback. A transparent PNG gives
    # a cleaner result, while simple/high-contrast source backgrounds work best.
    margin_x = max(1, int(width * 0.015))
    margin_y = max(1, int(height * 0.015))
    mask = np.zeros((height, width), dtype=np.uint8)
    rectangle = (margin_x, margin_y, width - 2 * margin_x, height - 2 * margin_y)
    background_model = np.zeros((1, 65), dtype=np.float64)
    foreground_model = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(
        image,
        mask,
        rectangle,
        background_model,
        foreground_model,
        6,
        cv2.GC_INIT_WITH_RECT,
    )
    alpha = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.8)
    coverage = float(np.count_nonzero(alpha > 24)) / (width * height)
    if not 0.02 <= coverage <= 0.97:
        raise RuntimeError(
            "Automatic character cutout was uncertain. Upload the character as a PNG "
            "with a transparent background for a cleaner scene composite."
        )
    return image, alpha


def _fit_scene(scene: np.ndarray, width: int, height: int) -> np.ndarray:
    scene_h, scene_w = scene.shape[:2]
    scale = max(width / scene_w, height / scene_h)
    resized = cv2.resize(
        scene,
        (max(width, int(round(scene_w * scale))), max(height, int(round(scene_h * scale)))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )
    top = (resized.shape[0] - height) // 2
    left = (resized.shape[1] - width) // 2
    return resized[top : top + height, left : left + width]


def composite(
    character_path: Path,
    scene_path: Path,
    output_path: Path,
    width: int,
    height: int,
    character_scale: float = 0.60,
) -> None:
    if not 0.25 <= character_scale <= 1.00:
        raise ValueError("Character scale must be between 0.25 and 1.00.")
    character, alpha = _read_character(character_path)
    scene = cv2.imread(str(scene_path), cv2.IMREAD_COLOR)
    if scene is None:
        raise RuntimeError(f"Cannot read scene image: {scene_path}")
    canvas = _fit_scene(scene, width, height)

    ys, xs = np.where(alpha > 16)
    if len(xs) == 0 or len(ys) == 0:
        raise RuntimeError("No character pixels remained after background removal.")
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    character = character[y1:y2, x1:x2]
    alpha = alpha[y1:y2, x1:x2]

    subject_h, subject_w = character.shape[:2]
    scale = min((height * 0.82) / subject_h, (width * 0.72) / subject_w) * character_scale
    fitted_w = max(1, int(round(subject_w * scale)))
    fitted_h = max(1, int(round(subject_h * scale)))
    character = cv2.resize(character, (fitted_w, fitted_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    alpha = cv2.resize(alpha, (fitted_w, fitted_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)

    # Start near the lower center so prompts can describe movement away from
    # the initial position while keeping the full character visible.
    left = (width - fitted_w) // 2
    top = min(height - fitted_h, int(height * 0.94) - fitted_h)
    top = max(0, top)
    region = canvas[top : top + fitted_h, left : left + fitted_w].astype(np.float32)
    foreground = character.astype(np.float32)
    weight = (alpha.astype(np.float32) / 255.0)[:, :, None]
    canvas[top : top + fitted_h, left : left + fitted_w] = np.clip(
        foreground * weight + region * (1.0 - weight), 0, 255
    ).astype(np.uint8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas):
        raise RuntimeError(f"Cannot write scene composite: {output_path}")
    print(f"Scene conditioning image saved to {output_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Place a character cutout into a scene image.")
    parser.add_argument("--character", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--character_scale", type=float, default=0.60)
    args = parser.parse_args()
    composite(args.character, args.scene, args.output, args.width, args.height, args.character_scale)


if __name__ == "__main__":
    main()

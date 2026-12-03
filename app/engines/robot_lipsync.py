from __future__ import annotations

import argparse
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np


def find_screen(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Find a large, front-facing dark screen in a generated robot frame.

    LTX can turn the robot almost sideways or crop the top of its head. In
    those frames a dark connected component may be an ear or body part, so we
    only accept the broad, upper face panel and leave other frames untouched.
    """
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mask = (gray < 80).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)

    candidates: list[tuple[float, tuple[int, int, int, int]]] = []
    frame_area = width * height
    for i in range(1, count):
        x, y, box_w, box_h, area = map(int, stats[i])
        if area < 0.04 * frame_area or area > 0.5 * frame_area:
            continue
        ratio = box_w / max(box_h, 1)
        if not 1.15 <= ratio <= 3.5 or box_w < 0.35 * width:
            continue
        center_x = x + box_w / 2
        center_y = y + box_h / 2
        if not 0.15 * width <= center_x <= 0.85 * width:
            continue
        # Reject dark hands, chest panels, and shadows below the actual face.
        if y > 0.3 * height or center_y > 0.5 * height:
            continue
        score = area - 100 * abs(center_x - width / 2) - 60 * abs(center_y - height * 0.32)
        candidates.append((score, (x, y, x + box_w, y + box_h)))

    return max(candidates, default=(0, None), key=lambda item: item[0])[1]


def find_cartoon_mouth(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Find the actual mouth component inside the face area below blue eyes."""
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    eye_x1, eye_x2 = int(width * 0.25), int(width * 0.75)
    eye_y1, eye_y2 = int(height * 0.08), int(height * 0.58)
    eye_roi = hsv[eye_y1:eye_y2, eye_x1:eye_x2]
    blue = cv2.inRange(eye_roi, np.array((90, 80, 40), np.uint8), np.array((135, 255, 255), np.uint8))
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, _, stats, centroids = cv2.connectedComponentsWithStats(blue, 8)

    eyes: list[tuple[int, float, float, int, int]] = []
    for i in range(1, count):
        x, y, box_w, box_h, area = map(int, stats[i])
        center_x = eye_x1 + float(centroids[i][0])
        center_y = eye_y1 + float(centroids[i][1])
        if not 100 <= area <= 3000 or not 8 <= box_w <= 60 or not 8 <= box_h <= 65:
            continue
        if not 0.30 <= center_x / width <= 0.70 or not 0.14 <= center_y / height <= 0.56:
            continue
        eyes.append((area, center_x, center_y, box_w, box_h))

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    pairs: list[tuple[float, tuple[int, int, int, int]]] = []
    for i, first in enumerate(eyes):
        for second in eyes[i + 1 :]:
            left_eye, right_eye = sorted((first, second), key=lambda item: item[1])
            separation = right_eye[1] - left_eye[1]
            vertical_gap = abs(right_eye[2] - left_eye[2])
            center_x = (left_eye[1] + right_eye[1]) / 2
            center_y = (left_eye[2] + right_eye[2]) / 2
            if not 0.05 * width <= separation <= 0.18 * width or vertical_gap > 0.07 * height:
                continue
            if abs(center_x - width / 2) > 0.16 * width:
                continue

            eye_score = (
                left_eye[0]
                + right_eye[0]
                - 8 * vertical_gap
                - 0.6 * abs(separation - 0.10 * width)
                - 2 * abs(center_x - width / 2)
                - abs(center_y - height * 0.40)
            )
            roi_left = max(0, int(center_x - 0.9 * separation))
            roi_right = min(width, int(center_x + 0.9 * separation))
            roi_top = max(0, int(center_y + 0.30 * separation))
            roi_bottom = min(height, int(center_y + 1.50 * separation))
            if roi_left >= roi_right or roi_top >= roi_bottom:
                continue

            kernel_size = max(3, int(round(separation * 0.06)) | 1)
            kernel = np.ones((kernel_size, kernel_size), np.uint8)
            roi_gray = gray[roi_top:roi_bottom, roi_left:roi_right]
            dark = cv2.morphologyEx(
                cv2.inRange(roi_gray, 0, 88), cv2.MORPH_CLOSE, kernel
            )
            red_roi = hsv[roi_top:roi_bottom, roi_left:roi_right]
            red = cv2.inRange(
                red_roi,
                np.array((140, 35, 45), np.uint8),
                np.array((179, 255, 255), np.uint8),
            )
            red |= cv2.inRange(
                red_roi,
                np.array((0, 45, 45), np.uint8),
                np.array((18, 255, 255), np.uint8),
            )
            red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, kernel)

            mouth_candidates: list[tuple[float, tuple[int, int, int, int]]] = []
            for mask, minimum_area, is_red_anchor in (
                (dark, max(12, int(0.012 * separation * separation)), False),
                (red, max(5, int(0.002 * separation * separation)), True),
            ):
                count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
                for component in range(1, count):
                    x, y, box_w, box_h, area = map(int, stats[component])
                    if area < minimum_area:
                        continue
                    mouth_x = roi_left + float(centroids[component][0])
                    mouth_y = roi_top + float(centroids[component][1])
                    vertical_position = (mouth_y - center_y) / separation
                    if abs(mouth_x - center_x) > 0.55 * separation:
                        continue
                    if is_red_anchor:
                        # The tongue/lip color is a reliable anchor when the
                        # dark smile is connected to the robot's black neck.
                        if not 0.08 * separation <= box_w <= 0.70 * separation:
                            continue
                        if not 0.03 * separation <= box_h <= 0.30 * separation:
                            continue
                        if not 0.38 <= vertical_position <= 1.00:
                            continue
                    else:
                        # Reject large dark regions where the smile has merged
                        # with the chin, neck joint, or torso. Resizing those
                        # regions produced horizontal tearing below the face.
                        if not 0.28 * separation <= box_w <= 1.12 * separation:
                            continue
                        if not 0.06 * separation <= box_h <= 0.46 * separation:
                            continue
                        if box_w / max(box_h, 1) < 0.9:
                            continue
                        if not 0.34 <= vertical_position <= 1.05:
                            continue
                        if roi_top + y + box_h > center_y + 1.15 * separation:
                            continue

                    distance = float(
                        np.hypot(
                            mouth_x - center_x,
                            mouth_y - (center_y + 0.68 * separation),
                        )
                    )
                    component_score = area + 1.5 * box_w - 3.0 * distance
                    if is_red_anchor:
                        # Red pixels usually cover only the tongue. Expand that
                        # anchor to a compact face-relative mouth patch, ending
                        # above the neck joint.
                        patch_center_y = mouth_y - 0.06 * separation
                        half_width = max(6, int(round(0.40 * separation)))
                        half_height = max(4, int(round(0.16 * separation)))
                        mouth_box = (
                            max(0, int(round(mouth_x - half_width))),
                            max(0, int(round(patch_center_y - half_height))),
                            min(width, int(round(mouth_x + half_width))),
                            min(height, int(round(patch_center_y + half_height))),
                        )
                        component_score += 0.10 * separation * separation
                    else:
                        margin_x = max(2, int(round(0.08 * separation)))
                        margin_y = max(2, int(round(0.04 * separation)))
                        mouth_box = (
                            max(0, roi_left + x - margin_x),
                            max(0, roi_top + y - margin_y),
                            min(width, roi_left + x + box_w + margin_x),
                            min(height, roi_top + y + box_h + margin_y),
                        )
                    mouth_candidates.append((component_score, mouth_box))

            if mouth_candidates:
                mouth_score, mouth_box = max(mouth_candidates, key=lambda item: item[0])
                pairs.append((eye_score + mouth_score, mouth_box))

    return max(pairs, default=(0.0, None), key=lambda item: item[0])[1]


def find_cartoon_mouth_scaled(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Retry face-feature detection on enlarged frames when the robot is small."""
    box = find_cartoon_mouth(frame)
    if box is not None:
        return box

    for factor in (1.5, 2.0):
        enlarged = cv2.resize(
            frame,
            None,
            fx=factor,
            fy=factor,
            interpolation=cv2.INTER_CUBIC,
        )
        box = find_cartoon_mouth(enlarged)
        if box is not None:
            return tuple(int(round(coordinate / factor)) for coordinate in box)
    return None


def smooth_boxes(
    boxes: list[tuple[int, int, int, int] | None],
) -> list[np.ndarray | None]:
    valid = np.array([i for i, box in enumerate(boxes) if box is not None], dtype=np.int32)
    if len(boxes) == 0:
        return []
    if len(valid) == 0:
        return [None] * len(boxes)

    values = [np.asarray(box, dtype=np.float32) if box is not None else None for box in boxes]

    # Fill only very short detector gaps. Long profile-view intervals stay
    # untouched instead of interpolating a mouth over the robot's ear/body.
    valid_indices = np.flatnonzero([value is not None for value in values])
    for left, right in zip(valid_indices, valid_indices[1:]):
        gap = int(right - left - 1)
        if 0 < gap <= 4:
            start = values[left]
            end = values[right]
            assert start is not None and end is not None
            for index in range(left + 1, right):
                fraction = (index - left) / (right - left)
                values[index] = start * (1.0 - fraction) + end * fraction

    smoothed: list[np.ndarray | None] = []
    for i, value in enumerate(values):
        if value is None:
            smoothed.append(None)
            continue
        nearby = [values[j] for j in range(max(0, i - 2), min(len(values), i + 3)) if values[j] is not None]
        smoothed.append(np.median(np.stack(nearby), axis=0))
    return smoothed


def audio_opening(audio_path: Path, frame_count: int, fps: float) -> np.ndarray:
    with wave.open(str(audio_path), "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        sample_width = wav.getsampwidth()
        raw = wav.readframes(wav.getnframes())

    dtype_by_width = {1: np.uint8, 2: np.int16, 4: np.int32}
    if sample_width not in dtype_by_width:
        raise RuntimeError(f"Unsupported WAV sample width: {sample_width} bytes")
    samples = np.frombuffer(raw, dtype=dtype_by_width[sample_width]).astype(np.float32)
    if sample_width == 1:
        samples = (samples - 128.0) / 128.0
    elif sample_width == 2:
        samples /= 32768.0
    else:
        samples /= 2147483648.0
    if channels > 1:
        samples = samples[: len(samples) // channels * channels].reshape(-1, channels).mean(axis=1)

    rms = np.zeros(frame_count, dtype=np.float32)
    for i in range(frame_count):
        start = int(i * sample_rate / fps)
        end = min(len(samples), int((i + 1) * sample_rate / fps))
        if end > start:
            rms[i] = np.sqrt(np.mean(np.square(samples[start:end])))

    active = rms[rms > 0]
    if len(active) == 0:
        return rms
    floor = max(float(np.percentile(active, 15)) * 1.5, float(active.max()) * 0.04)
    peak = max(float(np.percentile(active, 92)), floor + 1e-5)
    opening = np.clip((rms - floor) / (peak - floor), 0.0, 1.0)
    if len(opening) >= 3:
        opening = np.convolve(opening, np.array([0.2, 0.6, 0.2]), mode="same")
    return opening.astype(np.float32)


def find_mouth_center(frame: np.ndarray, box: np.ndarray) -> tuple[int, int]:
    """Locate the generated pink mouth, which LTX may place below the screen."""
    x1, y1, x2, y2 = map(int, box)
    screen_w, screen_h = x2 - x1, y2 - y1
    center_x = x1 + screen_w * 0.52
    # Depending on LTX's camera crop, the mouth can be inside the panel or on
    # the turquoise chin just below it. This geometric estimate is a fallback
    # for frames where the generated mouth has no pink pixels.
    if screen_h > 270:
        center_y = y1 + screen_h * 0.78
    else:
        center_y = y2 + screen_h * 0.16

    left = max(0, int(center_x - screen_w * 0.18))
    right = min(frame.shape[1], int(center_x + screen_w * 0.18))
    top = max(0, int(y1 + screen_h * 0.48))
    bottom = min(frame.shape[0], int(y2 + screen_h * 0.58))
    if left < right and top < bottom:
        hsv = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2HSV)
        pink = (
            (hsv[:, :, 0] >= 140)
            & (hsv[:, :, 0] <= 179)
            & (hsv[:, :, 1] >= 40)
            & (hsv[:, :, 2] >= 40)
        ).astype(np.uint8)
        pink = cv2.morphologyEx(pink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, _, stats, centroids = cv2.connectedComponentsWithStats(pink, 8)
        components: list[tuple[float, tuple[int, int]]] = []
        for i in range(1, count):
            x, y, width, height, area = map(int, stats[i])
            if area < 8 or width > 0.32 * screen_w or height > 0.22 * screen_h:
                continue
            cx, cy = centroids[i]
            relative_x = (left + cx - x1) / screen_w
            relative_y = (top + cy - y1) / screen_h
            # Keep the mouth near the center of the face. Pink hands/accessories
            # outside this stable face-relative region caused the old tracker
            # to drift as the robot moved.
            max_relative_y = 1.0 if screen_h > 270 else 1.25
            if not 0.36 <= relative_x <= 0.62 or not 0.65 <= relative_y <= max_relative_y:
                continue
            score = area - 24 * abs((left + cx) - center_x)
            components.append((score, (int(left + cx), int(top + cy))))
        if components:
            return max(components, key=lambda item: item[0])[1]

    return int(center_x), int(center_y)


def smooth_mouth_centers(
    boxes: list[np.ndarray | None],
    centers: list[tuple[int, int] | None],
) -> list[tuple[int, int] | None]:
    """Smooth mouth positions in face-relative coordinates to prevent drift."""
    relative: list[np.ndarray | None] = []
    for box, center in zip(boxes, centers):
        if box is None or center is None:
            relative.append(None)
            continue
        x1, y1, x2, y2 = box
        width = max(float(x2 - x1), 1.0)
        height = max(float(y2 - y1), 1.0)
        relative.append(
            np.asarray(((center[0] - x1) / width, (center[1] - y1) / height), dtype=np.float32)
        )

    result: list[tuple[int, int] | None] = []
    for i, point in enumerate(relative):
        box = boxes[i]
        if point is None or box is None:
            result.append(None)
            continue

        left = i
        while left > 0 and boxes[left - 1] is not None and i - left < 3:
            left -= 1
        right = i + 1
        while right < len(boxes) and boxes[right] is not None and right - i <= 3:
            right += 1
        nearby = [relative[j] for j in range(left, right) if relative[j] is not None]
        median = np.median(np.stack(nearby), axis=0)

        # Replace abrupt outliers (usually a colored hand detail); otherwise
        # blend with the local median to suppress per-frame detector jitter.
        if abs(float(point[0] - median[0])) > 0.10 or abs(float(point[1] - median[1])) > 0.16:
            stable = median
        else:
            stable = point * 0.35 + median * 0.65

        x1, y1, x2, y2 = box
        result.append((int(round(x1 + stable[0] * (x2 - x1))), int(round(y1 + stable[1] * (y2 - y1)))))
    return result


def draw_robot_mouth(
    frame: np.ndarray,
    box: np.ndarray,
    opening: float,
    center: tuple[int, int],
) -> None:
    x1, y1, x2, y2 = map(int, box)
    screen_w, screen_h = x2 - x1, y2 - y1

    # Erase the robot's static smile while retaining the screen gradient.
    erase = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.ellipse(
        erase,
        center,
        (max(5, int(screen_w * 0.08)), max(4, int(screen_h * 0.07))),
        0,
        0,
        360,
        255,
        -1,
    )
    frame[:] = cv2.inpaint(frame, erase, 4, cv2.INPAINT_TELEA)

    glow = (194, 255, 150)  # mint cyan in BGR
    if opening < 0.12:
        cv2.ellipse(
            frame,
            center,
            (max(5, int(screen_w * 0.065)), max(3, int(screen_h * 0.045))),
            0,
            15,
            165,
            glow,
            max(2, int(screen_w * 0.012)),
            cv2.LINE_AA,
        )
        return

    mouth_w = max(8, int(screen_w * (0.09 + 0.04 * opening)))
    mouth_h = max(4, int(screen_h * (0.025 + 0.11 * opening)))
    axes = (mouth_w, mouth_h)
    cv2.ellipse(frame, center, axes, 0, 0, 360, (16, 8, 22), -1, cv2.LINE_AA)
    cv2.ellipse(frame, center, axes, 0, 0, 360, glow, max(2, int(screen_w * 0.012)), cv2.LINE_AA)
    if mouth_h >= 9:
        tongue_center = (center[0], center[1] + int(mouth_h * 0.42))
        cv2.ellipse(
            frame,
            tongue_center,
            (max(3, int(mouth_w * 0.48)), max(1, int(mouth_h * 0.18))),
            0,
            0,
            360,
            (145, 115, 245),
            -1,
            cv2.LINE_AA,
        )


def draw_cartoon_mouth(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    opening: float,
) -> None:
    """Animate the detected mouth by reshaping its own pixels.

    The old renderer erased the character's smile and painted a generic pink
    ellipse at an eye-derived position. This keeps the mouth artwork and colors
    from the current video frame, compressing or expanding it with the audio.
    """
    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = map(int, box)
    x1, x2 = max(0, x1), min(frame_width, x2)
    y1, y2 = max(0, y1), min(frame_height, y2)
    mouth_width, mouth_height = x2 - x1, y2 - y1
    if mouth_width < 4 or mouth_height < 3:
        return

    crop = frame[y1:y2, x1:x2].copy()
    center = (
        (x1 + x2) // 2,
        int(round((y1 + y2) / 2 - mouth_height * 0.05)),
    )
    amount = float(np.clip(opening, 0.0, 1.0))
    target_height = max(2, int(round(mouth_height * (0.18 + 0.82 * amount))))
    interpolation = cv2.INTER_CUBIC if target_height > mouth_height else cv2.INTER_AREA
    mouth_patch = cv2.resize(crop, (mouth_width, target_height), interpolation=interpolation)

    erase = np.zeros((frame_height, frame_width), dtype=np.uint8)
    cv2.ellipse(
        erase,
        center,
        (max(3, int(mouth_width * 0.70)), max(3, int(mouth_height * 0.68))),
        0,
        0,
        360,
        255,
        -1,
        cv2.LINE_AA,
    )
    # The original grin is wider at its upper corners than an ordinary oval.
    # Confine cleanup to the detected lower-face patch so it removes that grin
    # without painting over the nose or the neck joint.
    erase_top = max(0, y1 - max(1, int(round(mouth_height * 0.04))))
    erase_bottom = min(frame_height, y2 - max(1, int(round(mouth_height * 0.10))))
    erase[:erase_top, :] = 0
    erase[max(erase_bottom, 0) :, :] = 0
    background = cv2.inpaint(
        frame,
        erase,
        max(3, int(min(mouth_width, mouth_height) * 0.22)),
        cv2.INPAINT_TELEA,
    )

    left = max(0, center[0] - mouth_width // 2)
    top = max(0, center[1] - target_height // 2)
    right = min(frame_width, left + mouth_width)
    bottom = min(frame_height, top + target_height)
    patch = mouth_patch[: bottom - top, : right - left]
    alpha = np.zeros((target_height, mouth_width), dtype=np.uint8)
    cv2.ellipse(
        alpha,
        (mouth_width // 2, target_height // 2),
        (max(2, int(mouth_width * 0.49)), max(1, int(target_height * 0.48))),
        0,
        0,
        360,
        255,
        -1,
        cv2.LINE_AA,
    )
    alpha = cv2.GaussianBlur(alpha, (0, 0), max(0.6, mouth_width * 0.018))
    blend = (alpha[: bottom - top, : right - left].astype(np.float32) / 255.0)[:, :, None]
    frame[top:bottom, left:right] = np.clip(
        patch.astype(np.float32) * blend
        + background[top:bottom, left:right].astype(np.float32) * (1.0 - blend),
        0,
        255,
    ).astype(np.uint8)


def render(
    video_path: Path,
    audio_path: Path,
    output_path: Path,
    ffmpeg: Path,
    fallback_fps: float,
    cartoon_only: bool = False,
) -> None:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open robot video: {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or fallback_fps
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    screen_boxes: list[tuple[int, int, int, int] | None] = []
    cartoon_boxes: list[tuple[int, int, int, int] | None] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        screen_boxes.append(find_screen(frame))
        cartoon_boxes.append(find_cartoon_mouth_scaled(frame))
    if not screen_boxes:
        capture.release()
        raise RuntimeError("The input video contains no readable frames.")
    screen_count = sum(box is not None for box in screen_boxes)
    cartoon_count = sum(box is not None for box in cartoon_boxes)
    minimum_detections = max(8, int(len(screen_boxes) * 0.08))

    if not cartoon_only and screen_count >= minimum_detections and screen_count >= cartoon_count:
        mode = "screen"
        target_boxes = screen_boxes
        print(f"Robot screen detection: {screen_count}/{len(screen_boxes)} frames.", flush=True)
    elif cartoon_count >= minimum_detections:
        mode = "cartoon"
        target_boxes = cartoon_boxes
        print(f"Cartoon robot mouth detection: {cartoon_count}/{len(cartoon_boxes)} frames.", flush=True)
    else:
        capture.release()
        raise RuntimeError(
            "ROBOT_TARGET_NOT_FOUND: no reliable robot mouth target "
            f"({screen_count} display, {cartoon_count} cartoon detections / {len(screen_boxes)} frames)."
        )

    boxes_smooth = smooth_boxes(target_boxes)
    openings = audio_opening(audio_path, len(screen_boxes), fps)
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    mouth_centers: list[tuple[int, int] | None] = []
    for box in boxes_smooth:
        ok, frame = capture.read()
        if not ok:
            mouth_centers.append(None)
        elif box is None:
            mouth_centers.append(None)
        elif mode == "cartoon":
            x1, y1, x2, y2 = map(int, box)
            mouth_centers.append(((x1 + x2) // 2, (y1 + y2) // 2))
        else:
            mouth_centers.append(find_mouth_center(frame, box))
    if mode == "screen":
        mouth_centers = smooth_mouth_centers(boxes_smooth, mouth_centers)
    elif mode == "cartoon":
        for i, center in enumerate(mouth_centers):
            if center is None:
                continue
            nearby = [
                mouth_centers[j]
                for j in range(max(0, i - 2), min(len(mouth_centers), i + 3))
                if mouth_centers[j] is not None
            ]
            if nearby:
                median = np.median(np.asarray(nearby, dtype=np.float32), axis=0)
                mouth_centers[i] = (int(round(median[0])), int(round(median[1])))
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(ffmpeg), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
        "-r", f"{fps:.6f}", "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output_path),
    ]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert encoder.stdin is not None
    try:
        for i, (box, mouth_center) in enumerate(zip(boxes_smooth, mouth_centers)):
            ok, frame = capture.read()
            if not ok:
                break
            if box is not None and mouth_center is not None:
                if mode == "cartoon":
                    draw_cartoon_mouth(frame, tuple(map(int, box)), float(openings[i]))
                elif mode == "screen":
                    draw_robot_mouth(frame, box, float(openings[i]), mouth_center)
            encoder.stdin.write(frame.tobytes())
            if (i + 1) % 100 == 0:
                print(f"Robot mouth animation: {i + 1}/{len(boxes_smooth)} frames", flush=True)
    finally:
        capture.release()
        encoder.stdin.close()

    return_code = encoder.wait()
    if return_code != 0 or not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg could not encode the robot lip-sync video (exit {return_code}).")
    print(f"Robot lip-sync video saved to {output_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Animate a speaking mouth on a robot face screen.")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument(
        "--cartoon-only",
        action="store_true",
        help="Only select a tracked cartoon mouth; do not classify generic dark areas as a robot screen.",
    )
    args = parser.parse_args()
    render(args.video, args.audio, args.output, args.ffmpeg, args.fps, args.cartoon_only)


if __name__ == "__main__":
    main()

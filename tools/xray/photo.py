"""Makes an X-ray look like a phone photo of a screen showing it.

The screen's red, green and blue stripes are drawn and then resampled by the "camera", so moire
appears the way it does in real photos.
"""

import cv2
import numpy as np


def photo(image, rng, fill=(0.6, 0.95), size=1600):
    """Gray uint8 -> (gray uint8 photo, 3x3 matrix from image to photo pixels). rng: numpy Generator."""
    height, width = image.shape
    pitch = 3 * max(1, round(rng.uniform(1100, 1900) / width))  # drawn pixels per screen pixel column group
    shown = max(1, round(width * pitch / 3 / 3) * 3)
    screen = cv2.resize(image, (shown, round(height * shown / width)), interpolation=cv2.INTER_AREA if shown < width else cv2.INTER_LINEAR).astype(np.float32) / 255
    screen = screen ** rng.uniform(0.8, 1.5) * rng.uniform(0.8, 1.0) + rng.uniform(0.0, 0.08)
    fine = np.repeat(np.repeat(screen, 3, 0), 3, 1)  # each screen pixel becomes 3x3: one column per colour
    depth = rng.uniform(0.2, 0.9)
    stripes = np.full((3, 3), 1 - depth, np.float32)
    np.fill_diagonal(stripes, 1 + 2 * depth)
    columns = np.arange(fine.shape[1]) % 3
    rows = np.where(np.arange(fine.shape[0]) % 3 == 2, 1 - depth * 0.5, 1).astype(np.float32)[:, None]
    fine = np.stack([fine * stripes[c][columns] * rows for c in range(3)], -1)
    h, w = fine.shape[:2]
    # The camera: a slight angle and rotation, the screen filling part of the frame.
    out_w, out_h = size, round(size * max(0.75, height / width))
    share = rng.uniform(*fill)
    scale = share * min(out_w / w, out_h / h)
    angle = np.radians(rng.normal(0, 2.5))
    corners = np.array([[-w, -h], [w, -h], [w, h], [-w, h]], float) / 2 * scale
    corners = corners @ np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    corners *= 1 + rng.normal(0, 0.025, (4, 1))
    corners += [out_w / 2 + rng.normal(0, 0.02) * out_w, out_h / 2 + rng.normal(0, 0.02) * out_h]
    M = cv2.getPerspectiveTransform(np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32), corners.astype(np.float32))
    softness = max(0.3, 0.45 / scale * rng.uniform(0.7, 1.3))  # optics blur, in screen subpixels
    fine = cv2.GaussianBlur(fine, (0, 0), softness)
    room = rng.uniform(0.02, 0.25)
    seen = cv2.warpPerspective(fine, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=(room,) * 3)
    seen = cv2.GaussianBlur(seen, (0, 0), rng.uniform(0.4, 1.3))
    ys, xs = np.mgrid[:out_h, :out_w].astype(np.float32)
    seen *= (1 + rng.uniform(-0.25, 0.25) * (xs / out_w - 0.5) + rng.uniform(-0.25, 0.25) * (ys / out_h - 0.5))[..., None]
    for _ in range(rng.integers(0, 3)):  # reflections
        cx, cy, r = rng.uniform(0, out_w), rng.uniform(0, out_h), rng.uniform(0.05, 0.3) * out_w
        seen += (rng.uniform(0.05, 0.35) * np.exp(-((xs - cx) ** 2 + ((ys - cy) * rng.uniform(0.5, 2)) ** 2) / (2 * r * r)))[..., None]
    seen *= rng.uniform(0.85, 1.1, 3)
    seen = seen ** rng.uniform(0.7, 1.2) + rng.normal(0, rng.uniform(0.005, 0.03), seen.shape)
    raw = (np.clip(seen, 0, 1) * 255).astype(np.uint8)
    raw = cv2.imdecode(cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(50, 95))])[1], 1)
    grow = np.diag([w / width, h / height, 1.0])
    return raw.mean(2).astype(np.uint8), M @ grow

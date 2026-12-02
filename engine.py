import json
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

cv.setNumThreads(1)
ASSET = Path(__file__).with_name("watermark_templates.json")
DETECTION_SIZE = 600
MASK_KERNEL = 5
PADDING = 90
COMMON_LAYOUTS = {
    (0.73, 0), (0.78, 0), (0.78, -3), (0.83, -3), (0.83, 12),
    (0.88, -3), (0.88, 9), (0.88, 12), (0.93, 12),
}
RECOVERY_LAYOUTS = {(0.93, 0), (0.93, 3), (0.83, 18), (0.73, -12)}


def highpass(image):
    return image - cv.GaussianBlur(image, (0, 0), 1.3)


def edge_energy(image):
    return cv.GaussianBlur(np.abs(image), (0, 0), 0.8)


def transform(template, scale, angle):
    height, width = template.shape
    matrix = cv.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    bounds = np.abs(matrix[:, :2]) @ np.array([width, height])
    out_width, out_height = (np.ceil(bounds).astype(int) + 6).tolist()
    matrix[:, 2] += ((out_width - width) / 2, (out_height - height) / 2)
    return cv.warpAffine(template, matrix, (out_width, out_height))


@lru_cache(maxsize=2)
def templates(recovery=False):
    stored = json.loads(ASSET.read_text(encoding="utf-8"))
    tile = np.asarray(stored["tile"], dtype=np.float32)
    corner = np.asarray(stored["corner"], dtype=np.float32)
    common_layouts = COMMON_LAYOUTS | RECOVERY_LAYOUTS if recovery else COMMON_LAYOUTS
    common_tiles, other_tiles = [], []
    for scale in (0.64, 0.69, 0.73, 0.78, 0.83, 0.88, 0.93, 0.98, 1.04):
        for angle in range(-15, 22, 3):
            shape = transform(tile, scale, angle)
            high = highpass(shape)
            variants = common_tiles if (scale, angle) in common_layouts else other_tiles
            variants.append((shape, high, edge_energy(high), scale, angle))
    corners = []
    for scale in (0.64, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        for angle in (-2, 0, 2):
            shape = transform(corner, scale, angle)
            corners.append((shape, highpass(shape)))
    return tile, common_tiles, other_tiles, corners


def corners_in_image(padded, height, width, variants):
    areas = [(x, y) for y in (16, height - 13) for x in (43, width - 43)]
    matches = []
    for x, y in areas:
        best = None
        for shape, high in variants:
            half_width = shape.shape[1] // 2
            half_height = shape.shape[0] // 2
            left = PADDING + x - half_width - 17
            top = PADDING + y - half_height - 11
            region = padded[top:top + shape.shape[0] + 22,
                            left:left + shape.shape[1] + 34]
            match = np.abs(cv.matchTemplate(region, high, cv.TM_CCOEFF_NORMED))
            _, score, _, (dx, dy) = cv.minMaxLoc(match)
            if best is None or score > best[0]:
                best = (score, left + dx - PADDING, top + dy - PADDING, shape)
        if best[0] >= 0.18:
            matches.append(best)
    return matches


def strongest_peaks(scores, shape, height, width, cutoff, count):
    rows, cols = np.where(
        (scores == cv.dilate(scores, np.ones((13, 25), np.uint8)))
        & (scores >= cutoff)
    )
    centers_x = cols - PADDING + shape.shape[1] / 2
    centers_y = rows - PADDING + shape.shape[0] / 2
    reasonable = (
        (centers_x >= -25) & (centers_x <= width + 25)
        & (centers_y >= -12) & (centers_y <= height + 12)
        & ~((np.minimum(abs(centers_x - 43), abs(centers_x - width + 43)) < 40)
            & (np.minimum(abs(centers_y - 16), abs(centers_y - height + 13)) < 23))
    )
    rows, cols = rows[reasonable], cols[reasonable]
    order = np.argsort(-scores[rows, cols])[:count]
    return rows[order], cols[order]


def find_tiles(padded, height, width, variants):
    best = None
    for shape, signed, energy, scale, angle in variants:
        correlation = np.abs(cv.matchTemplate(padded, signed, cv.TM_CCOEFF_NORMED))
        rows, cols = strongest_peaks(correlation, shape, height, width, 0.12, 9)
        if len(rows) < 4:
            continue
        values = correlation[rows, cols]
        strength = np.minimum(values[:7], 0.4).sum()
        if best is None or strength > best[0]:
            best = (strength, shape, correlation, energy, scale, angle)
    if best is None:
        return None
    strength, shape, signed, energy, scale, angle = best
    absolute = cv.matchTemplate(edge_energy(padded), energy, cv.TM_CCOEFF_NORMED)
    scores = signed + 0.17 * np.maximum(absolute, 0)
    ys, xs = strongest_peaks(scores, shape, height, width, 0.18, 22)
    points = np.column_stack((xs, ys)).astype(np.float64)
    points += (shape.shape[1] / 2 - PADDING, shape.shape[0] / 2 - PADDING)
    return shape, points, scores[ys, xs], scale, angle, strength


def fit_grid(points, scores, minimum_cell_area=21000):
    if len(points) < 4:
        return None
    offsets = (points[:, None, :] - points[None, :, :]).reshape(-1, 2)
    x, y = offsets.T
    across = offsets[(x >= 200) & (x <= 390) & (np.abs(y) <= 83)]
    down = offsets[(y >= 68) & (y <= 205) & (np.abs(x) >= 75) & (np.abs(x) <= 235)]
    best = None
    for horizontal in across[:45]:
        for vertical in down[:55]:
            basis = np.stack((horizontal, vertical))
            if abs(np.linalg.det(basis)) < minimum_cell_area:
                continue
            inv = np.linalg.inv(basis)
            for origin in points[:5]:
                lattice = np.rint((points - origin) @ inv)
                residual = np.linalg.norm(points - (origin + lattice @ basis), axis=1)
                close = residual <= 5.0
                if close.sum() < 4:
                    continue
                coords = lattice[close]
                if len(np.unique(coords, axis=0)) != len(coords):
                    continue
                if np.linalg.matrix_rank(coords - coords[0]) < 2:
                    continue
                quality = (scores[close] - 0.10 - residual[close] * 0.009).sum()
                if best is None or quality > best[0]:
                    best = (quality, coords, points[close])
    if best is None:
        return None
    _, basis_coords, observed = best
    fitted = np.linalg.lstsq(
        np.column_stack((np.ones(len(observed)), basis_coords)), observed, rcond=None
    )[0]
    return fitted[0], fitted[1:]


def stamp(mask, shape, x, y):
    support = cv.dilate(
        np.uint8(np.abs(shape) >= 5.5) * 255,
        cv.getStructuringElement(cv.MORPH_ELLIPSE, (MASK_KERNEL, MASK_KERNEL)),
    )
    height, width = mask.shape
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + shape.shape[1]), min(height, y + shape.shape[0])
    if left < right and top < bottom:
        target = mask[top:bottom, left:right]
        np.maximum(target, support[top - y:bottom - y, left - x:right - x], out=target)


def refine_tile(padded, center, variants):
    radius = 5
    best = None
    for shape, high in variants:
        height, width = shape.shape
        x, y = np.rint(center - np.array([width, height]) / 2).astype(int)
        left, top = x + PADDING - radius, y + PADDING - radius
        if left < 0 or top < 0:
            continue
        region = padded[top:top + height + 2 * radius, left:left + width + 2 * radius]
        if region.shape[0] < height or region.shape[1] < width:
            continue
        correlations = np.abs(cv.matchTemplate(region, high, cv.TM_CCOEFF_NORMED))
        _, score, _, (dx, dy) = cv.minMaxLoc(correlations)
        if best is None or score > best[0]:
            best = (score, x + dx - radius, y + dy - radius, shape)
    if best is not None and best[0] >= 0.10:
        return best[1:]
    return None


def match_layout(padded, height, width, recovery, minimum_strength):
    _, common_tiles, other_tiles, _ = templates(recovery)
    for variants in (common_tiles, other_tiles):
        found = find_tiles(padded, height, width, variants)
        if found is None:
            continue
        shape, candidates, scores, scale, angle, strength = found
        if strength < minimum_strength or (strength < 1.25 and len(candidates) < 7):
            continue
        grid = fit_grid(candidates, scores, 14000 if recovery else 21000)
        if grid is not None:
            return shape, scale, angle, grid
    return None


def detect_watermark(image):
    native_height, native_width = image.shape[:2]
    ratio = DETECTION_SIZE / max(native_height, native_width)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    gray = cv.resize(gray, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA)
    height, width = gray.shape
    if min(height, width) < 160:
        return None
    padded = cv.copyMakeBorder(highpass(gray.astype(np.float32)),
                               PADDING, PADDING, PADDING, PADDING, cv.BORDER_CONSTANT)
    tile, _, _, corner_variants = templates()
    corners = corners_in_image(padded, height, width, corner_variants)
    corner_scores = [score for score, *_ in corners]
    if len(corner_scores) < 3 or sum(score >= 0.23 for score in corner_scores) < 2:
        return None

    match = None
    if sum(score >= 0.25 for score in corner_scores) >= 2:
        match = match_layout(padded, height, width, False, 1.25)
    if match is None:
        # Dense watermark grids can have weaker tile matches. Only lower the
        # match threshold when all four corners support the detection.
        strong_corners = len(corner_scores) == 4 and sum(corner_scores) >= 0.90
        minimum_strength = 0.95 if strong_corners else 1.25
        match = match_layout(padded, height, width, True, minimum_strength)
    if match is None:
        return None
    shape, scale, angle, grid = match

    mask = np.zeros((height, width), np.uint8)
    for _, x, y, corner_shape in corners:
        stamp(mask, corner_shape, x, y)
    origin, basis = grid
    refinements = []
    for delta_scale in (-0.025, 0, 0.025):
        for delta_angle in (-1.5, 0, 1.5):
            candidate = transform(tile, scale + delta_scale, angle + delta_angle)
            refinements.append((candidate, highpass(candidate)))
    template_height, template_width = shape.shape
    for row in range(-7, 8):
        for col in range(-7, 8):
            center = origin + np.array([col, row]) @ basis
            x, y = np.rint(center - np.array([template_width, template_height]) / 2).astype(int)
            if x >= width or y >= height or x + template_width <= 0 or y + template_height <= 0:
                continue
            candidate = refine_tile(padded, center, refinements)
            if candidate is None:
                stamp(mask, shape, x, y)
            else:
                left, top, refined = candidate
                stamp(mask, refined, left, top)
    return cv.resize(mask, (native_width, native_height), interpolation=cv.INTER_NEAREST)


def remove_watermark(image):
    mask = detect_watermark(image)
    if mask is None:
        return None
    radius = max(3, round(max(image.shape[:2]) / DETECTION_SIZE * 2))
    return cv.inpaint(image, mask, radius, cv.INPAINT_NS)

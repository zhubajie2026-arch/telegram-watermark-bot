"""Comparison of opacity inversion and AI inpainting with imperfect placement.

Training data are not required. Each watermark is simulated with independent
position, opacity and JPEG compression. Clean pixels are used for scoring only.
"""
from pathlib import Path
import json
from time import process_time

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage import data

from engine import transform
from photo_model import PhotoModel, model_file

cv.setNumThreads(1)
ROOT = Path(__file__).resolve().parent
TEMPLATE = np.asarray(json.loads((ROOT / "watermark_templates.json").read_text())["tile"], dtype=np.float32)
SEED = 574


def jpeg(image):
    good, encoded = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 88])
    assert good
    return cv.imdecode(encoded, cv.IMREAD_COLOR)


def mask_layers(signed):
    light = np.minimum(np.maximum(signed, 0) / 120, 0.65)
    dark = np.minimum(np.maximum(-signed, 0) / 145, 0.65)
    return light, dark


def generate(source, rng, angle, phase):
    marked = source.astype(np.float32)
    true_mask = np.zeros(marked.shape[:2], np.uint8)
    anticipated = np.zeros_like(true_mask)
    boxes = []
    stencil = transform(TEMPLATE, 0.78, angle)
    positive, negative = mask_layers(stencil)
    h, w = stencil.shape
    for top in range(40 + phase, marked.shape[0] - h - 10, 139):
        for left in range(16 + (top % 83), marked.shape[1] - w - 10, 187):
            x, y = (int(v) for v in rng.integers(-2, 3, size=2))
            x += left
            y += top
            white = positive * rng.uniform(0.74, 1.26)
            black = negative * rng.uniform(0.74, 1.26)
            if phase:
                # Separate rendering from fitting: soften glyph edges and vary ink shade.
                white = cv.GaussianBlur(white, (3, 3), 0.55)
                black = cv.GaussianBlur(black, (3, 3), 0.55)
            section = marked[y:y+h, x:x+w]
            section[:] = section * (1 - white[..., None] - black[..., None]) + 255 * white[..., None]
            true_mask[y:y+h, x:x+w] |= np.uint8((white + black) >= 0.02) * 255
            anticipated[top:top+h,left:left+w] |= np.uint8(np.abs(stencil) >= 4) * 255
            boxes.append((left, top, positive, negative))
    broad = cv.dilate(anticipated, np.ones((11,11), np.uint8))
    return jpeg(np.uint8(np.rint(marked).clip(0,255))), true_mask, broad, boxes


def fit_layer(observed, background, gradient, light, dark):
    delta = observed - background
    x = light * (255 - background)
    y = -dark * background
    weight = (light + dark >= 0.02) / (1 + (gradient / 12) ** 2)
    if weight.sum() < 15:
        return None
    a = b = 1.0
    for _ in range(3):
        robust = weight / np.maximum(np.abs(delta-x*a-y*b)/7, 1)
        xx = np.sum(robust*x*x) + 30
        yy = np.sum(robust*y*y) + 30
        xy = np.sum(robust*x*y)
        determinant = xx*yy - xy*xy
        rx, ry = np.sum(robust*x*delta), np.sum(robust*y*delta)
        a = float(np.clip((rx*yy-ry*xy)/determinant,0.45,1.5))
        b = float(np.clip((ry*xx-rx*xy)/determinant,0.45,1.5))
    error = np.sum(weight * np.minimum(abs(delta-x*a-y*b),35)) / np.sum(weight)
    return error, a, b


def inverse_repair(image, mask, boxes):
    prior = cv.inpaint(image, mask, 3, cv.INPAINT_NS)
    observed = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32)
    background = cv.cvtColor(prior, cv.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv.Sobel(background, cv.CV_32F, 1, 0, ksize=3) / 4
    gy = cv.Sobel(background, cv.CV_32F, 0, 1, ksize=3) / 4
    gradient = cv.magnitude(gx, gy)
    outcome = image.copy()
    decoded = 0
    for left, top, light, dark in boxes:
        h, w = light.shape
        best = None
        for dy in range(-2,3):
            for dx in range(-2,3):
                x, y = left+dx, top+dy
                region = np.s_[y:y+h,x:x+w]
                measure = fit_layer(observed[region], background[region], gradient[region], light, dark)
                if measure is None:
                    continue
                loss, a, b = measure
                if best is None or loss < best[0]:
                    best = (loss, x, y, a, b)
        if best is None or best[0] > 16:
            # A template that does not agree with the pixels is unsafe to invert.
            continue
        _, x, y, a, b = best
        area = np.s_[y:y+h,x:x+w]
        p, q = light*a, dark*b
        alpha = p+q
        stable = (alpha > 0.015) & (alpha < 0.80) & (mask[area] > 0)
        reversed_rgb = (image[area].astype(np.float32) - 255*p[...,None]) / np.maximum(1-alpha[...,None],0.20)
        outcome[area][stable] = np.uint8(np.rint(reversed_rgb[stable]).clip(0,255))
        decoded += 1
    return outcome, decoded


def score(restored, clean, modified):
    error = np.abs(restored.astype(np.float32) - clean.astype(np.float32)).mean(axis=2)
    edges = (cv.Canny(cv.cvtColor(clean, cv.COLOR_BGR2GRAY), 75, 150) > 0) & modified
    return [round(float(error[modified].mean()), 2), round(float(error[edges].mean()),2) if edges.any() else None]


def screen_sample():
    view = Image.new("RGB",(600,800),(102,129,118))
    draw = ImageDraw.Draw(view)
    draw.rounded_rectangle((75,40,540,750), radius=44, outline="#222832", width=8, fill="#f8f9fb")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",21)
    for i, label in enumerate(("Phone settings","Software version  27.1","Storage capacity  256 GB","Available space  235.42 GB","Battery health  99%","Display refresh  120 Hz","Device details")):
        draw.text((120,118+83*i),label,font=font,fill="#172027")
    return cv.cvtColor(np.array(view),cv.COLOR_RGB2BGR)


def main():
    rng = np.random.default_rng(SEED)
    full = PhotoModel(model_file())
    cases = {
        "screen": screen_sample(),
        "desk": cv.cvtColor(cv.resize(data.coffee(),(800,600)),cv.COLOR_RGB2BGR),
        "photo": cv.cvtColor(cv.resize(data.astronaut(),(800,600)),cv.COLOR_RGB2BGR),
    }
    result = {}
    for name, image in cases.items():
        clean = jpeg(image)
        for sample, angle in enumerate((-9.0,8.0)):
            observed, mask, region, boxes = generate(image,rng,angle,sample)
            started = process_time()
            reversed_image, registered = inverse_repair(observed, region, boxes)
            seconds = process_time() - started
            generated = full.repair(observed,region)
            assert np.array_equal(reversed_image[region==0],observed[region==0])
            item = {
                "input": score(observed,clean,mask>0),
                "ai": score(generated,clean,mask>0),
                "inverse": score(reversed_image,clean,mask>0),
                "cpu_s": round(seconds,3),
                "registered": [registered,len(boxes)],
            }
            result[f"{name}-{sample}"] = item
            print("WATERMARK_MATTE_RESULT",name,sample,json.dumps(item,separators=(",",":")),flush=True)
    Path("/tmp/watermark-bench/matte-results.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()

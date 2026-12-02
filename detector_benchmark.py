"""End-to-end test. The detector receives only the marked JPEG, never the layout."""

import json
from pathlib import Path
from time import process_time

import cv2 as cv
import numpy as np
from skimage import data

from engine import ASSET, detect_watermark_layout, transform
from photo_model import PhotoModel, model_file
from stencil_benchmark import fit_layer, jpeg, mask_layers, score, screen_sample

cv.setNumThreads(1)
TEMPLATES = json.loads(ASSET.read_text(encoding="utf-8"))


def clipped_box(width, height, x, y, template_shape):
    th, tw = template_shape
    left, top, right, bottom = max(0, x), max(0, y), min(width, x + tw), min(height, y + th)
    if right <= left or bottom <= top:
        return None
    return np.s_[top:bottom,left:right], np.s_[top-y:bottom-y,left-x:right-x]


def overlay(source, rng, phase, soft):
    height, width = source.shape[:2]
    marked = source.astype(np.float32)
    changed = np.zeros((height,width), np.uint8)
    tile = transform(np.asarray(TEMPLATES["tile"], dtype=np.float32), 0.78, phase)
    corner = transform(np.asarray(TEMPLATES["corner"], dtype=np.float32), 0.85, 0)
    candidate = [(x,y,corner) for x in (43,width-43) for y in (16,height-15)]
    for row in range(-4,5):
        for col in range(-4,5):
            x = 83 + col*275 + row*127
            y = 83 + col*32 + row*113
            candidate.append((x,y,tile))
    for cx, cy, stencil in candidate:
        sh, sw = stencil.shape
        x, y = cx - sw//2, cy - sh//2
        if stencil is tile:
            jitter_x, jitter_y = [int(v) for v in rng.integers(-2,3,2)]
            x += jitter_x
            y += jitter_y
        bounds = clipped_box(width,height,x,y,stencil.shape)
        if bounds is None:
            continue
        dest, part = bounds
        pos, neg = mask_layers(stencil[part])
        light, dark = pos*rng.uniform(.80,1.20), neg*rng.uniform(.80,1.20)
        if soft:
            light, dark = [cv.GaussianBlur(v,(3,3),.54) for v in (light,dark)]
        marked[dest] = marked[dest] * (1-light[...,None]-dark[...,None]) + 255*light[...,None]
        changed[dest] |= np.uint8(light+dark >= .025) * 255
    return jpeg(np.uint8(marked.clip(0,255))), changed


def recover(image, mask, stamps):
    height,width = mask.shape
    prior = cv.inpaint(image, mask, 3, cv.INPAINT_NS)
    base = cv.cvtColor(prior,cv.COLOR_BGR2GRAY).astype(np.float32)
    observed = cv.cvtColor(image,cv.COLOR_BGR2GRAY).astype(np.float32)
    magnitude = cv.magnitude(cv.Sobel(base,cv.CV_32F,1,0)/4,cv.Sobel(base,cv.CV_32F,0,1)/4)
    result = image.copy()
    for x,y,stencil in stamps:
        best = None
        for soften in (False,True):
            light,dark = mask_layers(stencil)
            if soften:
                light,dark = [cv.GaussianBlur(v,(3,3),.55) for v in (light,dark)]
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    region = clipped_box(width,height,x+dx,y+dy,stencil.shape)
                    if region is None:
                        continue
                    dest, sub = region
                    p,q = light[sub],dark[sub]
                    fitted = fit_layer(observed[dest],base[dest],magnitude[dest],p,q)
                    if fitted is None:
                        continue
                    err,a,b = fitted
                    if best is None or err < best[0]:
                        best = (err,a,b,p,q,dest)
        if best is None or best[0] > 13:
            continue
        _,a,b,p,q,dest = best
        ink = a*p
        alpha = ink+b*q
        stable = (alpha > .015) & (alpha < .78) & (mask[dest] > 0)
        restored = (image[dest].astype(np.float32)-255*ink[...,None]) / np.maximum(1-alpha[...,None],.22)
        result[dest][stable] = np.uint8(np.rint(restored[stable]).clip(0,255))
    return result


def main():
    rng = np.random.default_rng(201)
    inpainting = PhotoModel(model_file())
    pictures = {
        "screen": cv.resize(screen_sample(),(450,600)),
        "desk": cv.cvtColor(cv.resize(data.coffee(),(600,450)),cv.COLOR_RGB2BGR),
        "photo": cv.cvtColor(cv.resize(data.astronaut(),(600,450)),cv.COLOR_RGB2BGR),
    }
    details = {}
    for name, clean in pictures.items():
        expected = jpeg(clean)
        assert detect_watermark_layout(expected) is None, f"false positive on {name}"
        for sample, angle in enumerate((-3, 3)):
            marked, active = overlay(clean,rng,angle,bool(sample))
            began = process_time()
            layout = detect_watermark_layout(marked)
            if layout is None:
                row = {"detected":False,"cpu_s":round(process_time()-began,3)}
            else:
                mask, stamps = layout
                solved = recover(marked,mask,stamps)
                cpu = round(process_time()-began,3)
                ai = inpainting.repair(marked,mask)
                row = {"detected":True,"coverage_pct":round(float((mask[active>0]>0).mean()*100),1),
                       "cpu_s":cpu,"input":score(marked,expected,active>0),
                       "inverse":score(solved,expected,active>0),"ai":score(ai,expected,active>0)}
            details[f"{name}-{sample}"] = row
            print("WATERMARK_AUTOMATIC",name,sample,json.dumps(row,separators=(",",":")),flush=True)
    Path("/tmp/watermark-bench/detector-results.json").write_text(json.dumps(details,indent=2))


if __name__ == "__main__":
    main()

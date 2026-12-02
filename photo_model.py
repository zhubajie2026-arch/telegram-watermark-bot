"""MI-GAN inference for the detected watermark pixels."""

import hashlib
import logging
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

import cv2 as cv
import numpy as np
import openvino as ov
from PIL import Image

LOG = logging.getLogger("watermark")
SIZE = 512
MODEL_CAP = 32 * 1024 * 1024
MODEL_URL = (
    "https://huggingface.co/andraniksargsyan/migan/resolve/"
    "1538c13/migan_pipeline_v2.onnx"
)
MODEL_SHA256 = "6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b"


def checksum(path):
    with path.open("rb") as model:
        return hashlib.file_digest(model, "sha256").hexdigest()


def model_file():
    override = os.environ.get("MIGAN_MODEL_PATH")
    if override:
        path = Path(override)
        if checksum(path) != MODEL_SHA256:
            raise ValueError("MI-GAN model checksum mismatch")
        return path
    directory = Path(tempfile.gettempdir()) / "keai-watermark-model"
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / "migan-v2.onnx"
    if path.is_file() and checksum(path) == MODEL_SHA256:
        return path
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as working:
        temporary = Path(working.name)
        try:
            with urlopen(MODEL_URL, timeout=35) as response:
                total = 0
                digest = hashlib.sha256()
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > MODEL_CAP:
                        raise ValueError("Unexpected MI-GAN model size")
                    digest.update(chunk)
                    working.write(chunk)
            if digest.hexdigest() != MODEL_SHA256:
                raise ValueError("MI-GAN model checksum mismatch")
            working.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


class PhotoModel:
    def __init__(self, asset):
        core = ov.Core()
        full = core.read_model(str(asset))
        nodes = {node.get_friendly_name(): node for node in full.get_ordered_ops()}

        # Keep the generator. Python handles the pinned export's crop, mask and
        # compositing so only the fixed-size inference graph runs in the service.
        generator_input = ov.opset13.parameter([1, 4, SIZE, SIZE], ov.Type.f32, "masked_rgb")
        nodes["/Concat_23"].output(0).replace(generator_input.output(0))
        generator = ov.Model(
            [nodes["/model/synthesis/b512/Add_1"].output(0)], [generator_input], "MI-GAN"
        )
        config = {"INFERENCE_NUM_THREADS": 1, "NUM_STREAMS": 1}
        capabilities = core.get_property("CPU", "OPTIMIZATION_CAPABILITIES")
        self.precision = "bf16" if "BF16" in capabilities else "f32"
        try:
            self.compiled = core.compile_model(generator, "CPU", {
                **config, "INFERENCE_PRECISION_HINT": self.precision,
            })
        except RuntimeError:
            if self.precision == "f32":
                raise
            self.precision = "f32"
            self.compiled = core.compile_model(generator, "CPU", {
                **config, "INFERENCE_PRECISION_HINT": self.precision,
            })
        LOG.info("WATERMARK_MODEL_BACKEND device=CPU precision=%s", self.precision)

    def repair(self, image, mask):
        height, width = mask.shape
        rgb = Image.fromarray(image[:, :, ::-1]).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        known = (cv.resize(mask, (SIZE, SIZE), interpolation=cv.INTER_NEAREST) == 0).astype(np.float32)
        normalized = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) * (2 / 255) - 1
        network_input = np.concatenate((known[None] - 0.5, normalized * known[None]), axis=0)[None]
        inferred = self.compiled([network_input])[0][0].transpose(1, 2, 0)[:, :, ::-1]
        repaired = cv.resize(np.uint8(np.clip(inferred * 127.5 + 127.5, 0, 255)),
                             (width, height), interpolation=cv.INTER_LINEAR)

        # Feather the inside edge of the repair without changing pixels
        # outside the detected watermark.
        inside = mask > 0
        border = cv.erode(mask, np.ones((3, 3), np.uint8))
        blend = cv.GaussianBlur(border, (5, 5), 1)[inside, None].astype(np.float32) / 255
        output = image.copy()
        output[inside] = np.rint(image[inside] * (1 - blend) + repaired[inside] * blend)
        return output

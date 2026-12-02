"""MI-GAN inference for the detected watermark pixels."""

import ctypes
import hashlib
import logging
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

import cv2 as cv
import numpy as np
import onnxruntime as ort

LOG = logging.getLogger("watermark")
WORKING_SIDE = 896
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


def glibc_trim():
    """Return unused allocator pages between large inference jobs on Linux."""
    try:
        trim = ctypes.CDLL(None).malloc_trim
    except AttributeError:
        return lambda: None
    trim.argtypes = [ctypes.c_size_t]
    trim.restype = ctypes.c_int
    return lambda: trim(0)


def configure_glibc_allocator():
    # Return large, temporary ONNX buffers to the OS as soon as they are freed.
    # glibc otherwise raises the mmap threshold after repeated large allocations.
    allocator = getattr(ctypes.CDLL(None), "mallopt", None)
    if allocator is not None:
        allocator.argtypes = (ctypes.c_int, ctypes.c_int)
        allocator.restype = ctypes.c_int
        mmap_threshold = -3
        max_arenas = -8
        allocator(mmap_threshold, 128 * 1024)
        allocator(max_arenas, 2)


class PhotoModel:
    def __init__(self, asset):
        configure_glibc_allocator()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.disable_prepacking", "1")
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        self.session = ort.InferenceSession(
            str(asset), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.trim = glibc_trim()
        LOG.info("WATERMARK_MODEL_BACKEND device=CPU runtime=ONNX")

    def repair(self, image, mask):
        height, width = mask.shape
        if max(height, width) > WORKING_SIDE:
            ratio = WORKING_SIDE / max(height, width)
            working = cv.resize(image, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA)
            working_mask = cv.resize(mask, working.shape[:2][::-1],
                                     interpolation=cv.INTER_NEAREST)
        else:
            working = image
            working_mask = mask
        rgb = np.ascontiguousarray(working[:, :, ::-1].transpose(2, 0, 1)[None])
        keep = 255 - working_mask[None, None]
        self.trim()
        result = self.session.run(["result"], {"image": rgb, "mask": keep})[0]
        self.trim()
        repaired = result[0].transpose(1, 2, 0)[:, :, ::-1]
        if repaired.shape[:2] != mask.shape:
            repaired = cv.resize(repaired, (width, height), interpolation=cv.INTER_LINEAR)
        affected = mask > 0
        output = image.copy()
        output[affected] = repaired[affected]
        return output


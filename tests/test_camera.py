"""The page's noise and compression, measured from its pixels alone."""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from ocr import camera, samples

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "showcase"))
import scenes                                                                   # noqa: E402


def compress(image, quality, halved=True):
    ways = [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
            cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420 if halved else cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    data = cv2.imencode(".jpg", image[..., ::-1], ways)[1]
    return np.ascontiguousarray(cv2.imdecode(data, cv2.IMREAD_COLOR)[..., ::-1])


def sensor(strength, level, seed=0, size=384):
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.normal(size=(size, size, 3)).astype(np.float32), (0, 0), .7) * 2.2
    return np.clip(np.round(level + noise * strength), 0, 255).astype(np.uint8)


def strength(image):
    return float((camera._levels(camera._tiles(image, None, 32, 400), 32) @ camera.LUMA).std((1, 2)).mean())


@pytest.mark.parametrize("name", ["clipping", "poster"])
@pytest.mark.parametrize("quality", [40, 60, 78, 90, 95])
@pytest.mark.parametrize("halved", [True, False])
def test_compression_is_recognised(name, quality, halved):
    image = compress(samples.make(name).image, quality, halved)
    start = time.process_time()
    found = camera.find_jpeg(image)
    assert time.process_time() - start < 1
    assert (found.quality, found.halved, found.x, found.y) == (quality, halved, 0, 0)


def test_a_cropped_picture_keeps_its_block_grid():
    found = camera.find_jpeg(compress(samples.make("clipping").image, 80)[5:, 3:])
    assert (found.quality, found.halved, found.x, found.y) == (80, True, 13, 11)


@pytest.mark.parametrize("name", list(samples.SAMPLES))
def test_uncompressed_pages_have_no_compression(name):
    assert camera.find_jpeg(samples.make(name).image) is None


def test_a_screenshot_is_clean():
    page = np.full((500, 700, 3), 246, np.uint8)
    for i in range(12):
        cv2.putText(page, "Settings and more", (40, 40 + i * 36), cv2.FONT_HERSHEY_SIMPLEX, .8, (30, 40, 60),
                    1, cv2.LINE_AA)
    assert camera.study(page) == camera.Camera(None, None)


@pytest.mark.parametrize("quality", [None, 95, 80, 65])
@pytest.mark.parametrize("amount", [2.5, 7])
def test_developed_pixels_are_as_noisy_as_the_page(quality, amount):
    page = np.concatenate([sensor(amount, v, v) for v in (70, 200)], 1)
    page = compress(page, quality) if quality else page
    jpeg = camera.Jpeg(quality, True) if quality else None
    model = camera.Camera(camera.find_noise(page), jpeg)
    for x, level in ((0, 70), (384, 200)):
        clean = np.full((256, 256, 3), level, np.uint8)
        made = np.round(model.develop(clean, 0, 0, 5)).astype(np.uint8)
        assert strength(made) == pytest.approx(strength(page[:, x:x+384]), rel=.12)
        assert np.array_equal(made, np.round(model.develop(clean, 0, 0, 5)).astype(np.uint8))


def test_print_does_not_pass_for_noise():
    """Without a mask, dense text once gave a noise strength of 58."""
    noise = camera.find_noise(samples.make("clipping").image)
    assert 2 < noise.strength.min() and noise.strength.max() < 8    # Its halftone photo is rougher
    assert np.interp(222, noise.level, noise.strength) == pytest.approx(3.1, abs=.3)
    noise = camera.find_noise(samples.make("notice").image)
    assert noise.strength.max() < 1.8
    noise = camera.find_noise(scenes.photocopy().image)
    assert noise is None or noise.strength.max() < 9

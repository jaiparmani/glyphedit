"""Filling the paper behind removed text: it must look like the paper around it."""
import sys
import time

import cv2
import numpy as np
import pytest

from ocr.engines.inpaint import TextureInpainter, halo
from tests.surfaces import DARK, SANS, SERIF, SURFACES, printed


def fill(photo, mask, avoid):
    out = TextureInpainter().fill(photo, mask, avoid)
    assert out.dtype == np.uint8 and out.shape == photo.shape
    assert np.array_equal(out[mask == 0], photo[mask == 0])
    return out


def off(out, truth, mask):
    """Largest difference per removed pixel, without the grain."""
    away = np.where(mask[..., None] > 0, out.astype(np.float32) - truth, 0)
    return np.abs(cv2.GaussianBlur(away, (0, 0), 1.5)).max(2)[mask > 0]


def grain(image, mask):
    grey = image.astype(np.float32).mean(2)
    return (grey - cv2.GaussianBlur(grey, (0, 0), 1))[mask > 0].std()


def with_things(draw, colour=(178, 172, 160)):
    def base(h, w):
        page = np.full((h, w, 3), colour, np.float32)
        draw(page, h, w)
        return page
    return base


@pytest.mark.parametrize("name", ["gradient", "table", "underlined", "screen"])
def test_clean_pages_are_restored_exactly(name):
    photo, mask, avoid, truth = printed(*SURFACES[name])
    away = np.abs(fill(photo, mask, avoid).astype(int) - truth)
    assert away.max() <= 1 and (away > 0).mean() < .002         # Rounding of a gradient


@pytest.mark.parametrize("name", ["scan", "ruled", "security", "wood", "fabric", "night"])
def test_grain_is_as_strong_as_around(name):
    photo, mask, avoid, truth = printed(*SURFACES[name])
    assert .85 < grain(fill(photo, mask, avoid), mask) / grain(truth, mask) < 1.2


def test_lines_go_on_behind_the_text():
    for name in ("ruled", "squared", "security"):
        photo, mask, avoid, truth = printed(*SURFACES[name])
        assert np.percentile(off(fill(photo, mask, avoid), truth, mask), 99) < 6


def red_things(page, h, w):
    cv2.rectangle(page, (300, 8), (420, 60), (150, 30, 30), -1)
    cv2.ellipse(page, (w - 50, 70), (40, 30), 20, 0, 360, (130, 20, 30), -1)
    cv2.circle(page, (200, 70), 40, (180, 40, 50), 4)


def specks(page, h, w):
    rng = np.random.default_rng(3)
    for y, x, size in zip(rng.integers(0, h, 260), rng.integers(0, w, 260), rng.integers(0, 3, 260)):
        cv2.circle(page, (int(x), int(y)), int(size), (50, 45, 45), -1)


def photo_above(page, h, w):
    rng = np.random.default_rng(5)
    page[:84] = np.clip(120 + 420 * cv2.GaussianBlur(rng.normal(size=(84, w, 3)).astype(np.float32), (0, 0), 3), 0, 255)


@pytest.mark.parametrize("quality", [None, 82])
@pytest.mark.parametrize("draw, size", [(red_things, 90), (specks, 60), (photo_above, 50)])
def test_nothing_foreign_is_copied(draw, size, quality):
    """Coloured things, specks and pictures elsewhere on the page stay where they are."""
    photo, mask, avoid, _ = printed(with_things(draw), dict(noise=3, quality=quality), DARK, size, SERIF)
    even = np.full(photo.shape, (178, 172, 160), np.float32)
    assert off(fill(photo, mask, avoid), even, mask).max() < 12


def test_light_text_on_a_dark_strip():
    def strip(page, h, w):
        photo_above(page, h, w)
        page[84:] = 30
    photo, mask, avoid, truth = printed(with_things(strip), dict(noise=2, quality=85), (240, 240, 235), 50, SANS)
    assert off(fill(photo, mask, avoid), truth, mask).max() < 8


def test_same_result_every_time_and_with_one_thread(monkeypatch):
    photo, mask, avoid, _ = printed(*SURFACES["scan"])
    first = fill(photo, mask, avoid)
    assert np.array_equal(first, fill(photo, mask, avoid))
    monkeypatch.setattr(sys, "platform", "emscripten")
    assert np.array_equal(first, fill(photo, mask, avoid))


def test_odd_holes():
    photo = printed(*SURFACES["paper"])[0]
    nothing = np.zeros(photo.shape[:2], np.uint8)
    for box in (np.s_[:, :], np.s_[:60, :80], np.s_[-1:, -1:], np.s_[100:101, 50:51], np.s_[:, 20:-1], np.s_[0:0, 0:0]):
        mask = nothing.copy()
        mask[box] = 255
        fill(photo, mask, nothing)
        fill(photo[:40, :30], mask[:40, :30], nothing[:40, :30])
    mask[50:90, 100:300] = 255
    fill(photo, mask, 255 - mask)                       # No clean paper at all


def test_a_large_picture_takes_seconds():
    photo = printed(*SURFACES["paper"][:2], DARK, 40, SERIF, h=1600, w=1200)[0]
    mask = np.zeros(photo.shape[:2], np.uint8)
    mask[60:1540, 60:1100] = 255
    start = time.process_time()
    fill(photo, mask, mask * 0)
    assert time.process_time() - start < 20              # About 3 s on a laptop


def test_halo_covers_ripples_only():
    photo, mask, avoid, truth = printed(*SURFACES["poor_jpeg"])
    wide = halo(photo, mask, mask * 0)
    assert (wide[mask > 0] > 0).all() and (wide > 0).sum() > (mask > 0).sum()
    photo, mask, avoid, _ = printed(*SURFACES["underlined"])
    assert np.array_equal(halo(photo, mask, mask * 0), mask)

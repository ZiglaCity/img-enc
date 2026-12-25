import numpy as np
import pytest

from img_enc.algorithms.substitution import Substitution
from img_enc.data import SUBSTITUTIONS

rng = np.random.default_rng(0)

# Small random images in the shapes we support: grayscale, RGB, RGBA.
IMAGES = {
    "grayscale": rng.integers(0, 256, size=(20, 30), dtype=np.uint8),
    "rgb": rng.integers(0, 256, size=(20, 30, 3), dtype=np.uint8),
    "rgba": rng.integers(0, 256, size=(20, 30, 4), dtype=np.uint8),
}

# Every possible pixel value, so edge cases like 0 and 255 are always covered.
ALL_VALUES = np.arange(256, dtype=np.uint8)

KEYS = [0, 1, 10, 100, 120, 255, 256, 300, -1, -50]


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("name", IMAGES)
def test_round_trip_is_exact(name, key):
    image = IMAGES[name]
    sub = Substitution(key=key)
    decrypted = sub.decrypt(sub.encrypt(image))
    assert np.array_equal(decrypted, image)


@pytest.mark.parametrize("key", range(-256, 512))
def test_round_trip_every_value(key):
    sub = Substitution(key=key)
    assert np.array_equal(sub.decrypt(sub.encrypt(ALL_VALUES)), ALL_VALUES)


@pytest.mark.parametrize("name", IMAGES)
def test_keeps_shape_and_dtype(name):
    image = IMAGES[name]
    encrypted = Substitution(key=120).encrypt(image)
    assert encrypted.shape == image.shape
    assert encrypted.dtype == np.uint8


@pytest.mark.parametrize("key", [1, 10, 120, 255])
def test_encrypt_changes_every_value(key):
    # A shift by a key that isn't a multiple of 256 moves every value.
    encrypted = Substitution(key=key).encrypt(ALL_VALUES)
    assert not np.any(encrypted == ALL_VALUES)


def test_does_not_modify_input():
    image = IMAGES["rgb"]
    before = image.copy()
    sub = Substitution(key=120)
    sub.decrypt(sub.encrypt(image))
    assert np.array_equal(image, before)


# --- Table substitution types (random_01 ... random_30) ---

@pytest.mark.parametrize("etype", SUBSTITUTIONS)
@pytest.mark.parametrize("name", IMAGES)
def test_table_round_trip_is_exact(name, etype):
    image = IMAGES[name]
    sub = Substitution(etype=etype)
    assert np.array_equal(sub.decrypt(sub.encrypt(image)), image)


@pytest.mark.parametrize("etype", SUBSTITUTIONS)
def test_table_round_trip_every_value(etype):
    sub = Substitution(etype=etype)
    assert np.array_equal(sub.decrypt(sub.encrypt(ALL_VALUES)), ALL_VALUES)


@pytest.mark.parametrize("etype", SUBSTITUTIONS)
def test_table_encrypt_matches_table(etype):
    # Pixel value v should become exactly table[v].
    encrypted = Substitution(etype=etype).encrypt(ALL_VALUES)
    assert encrypted.tolist() == SUBSTITUTIONS[etype]


@pytest.mark.parametrize("name", IMAGES)
def test_table_keeps_shape_and_dtype(name):
    image = IMAGES[name]
    encrypted = Substitution(etype="random_01").encrypt(image)
    assert encrypted.shape == image.shape
    assert encrypted.dtype == np.uint8


def test_table_does_not_modify_input():
    image = IMAGES["rgb"]
    before = image.copy()
    sub = Substitution(etype="random_01")
    sub.decrypt(sub.encrypt(image))
    assert np.array_equal(image, before)


def test_unknown_etype_fails():
    with pytest.raises(ValueError):
        Substitution(etype="not_a_real_type")

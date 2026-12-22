import numpy as np


class Substitution:
    def __init__(self, key=100):
        self.key = key

    def encrypt(self, image):
        # Widen to int16 so the addition can't wrap before the modulo.
        shifted = (image.astype(np.int16) + self.key) % 256
        return shifted.astype(np.uint8)

    def decrypt(self, image):
        unshifted = (image.astype(np.int16) - self.key) % 256
        return unshifted.astype(np.uint8)

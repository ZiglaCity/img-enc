import numpy as np
from img_enc.data import SUBSTITUTIONS as TABLES


class Substitution:
    def __init__(self, key=100, etype="shift"):
        self.key = key
        self.etype = etype

        if etype != "shift":
            if etype not in TABLES:
                raise ValueError(f"Unknown etype {etype!r}, use 'shift' or one of the tables in data.py")

            self.table = np.array(TABLES[etype], dtype=np.uint8)
            self.inverse = np.argsort(self.table).astype(np.uint8)

    def encrypt(self, image):
        if self.etype == "shift":
            # Widen to int16 so the addition can't wrap before the modulo.
            shifted = (image.astype(np.int16) + self.key) % 256
            return shifted.astype(np.uint8)

        return self.table[image]

    def decrypt(self, image):
        if self.etype == "shift":
            unshifted = (image.astype(np.int16) - self.key) % 256
            return unshifted.astype(np.uint8)

        return self.inverse[image]

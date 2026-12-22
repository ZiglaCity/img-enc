import numpy as np
class Substitution:
    def __init__(self, key):
        self.key = key

    def encrypt(self, image):
        height, width = image.shape[0:2]

        result = image.copy()
        for i in range(height):
            for j in range(width):
                result[i][j] = [0, 0, 0]

        return result



    def decrypt(self, image):
        pass
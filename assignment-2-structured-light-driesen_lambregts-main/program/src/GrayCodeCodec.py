import math
import cv2
import numpy as np
from typing import Tuple

from src.codec import Encoder, Decoder


def binary_to_gray(num: int) -> int:
    """
    The purpose of this function is to convert an unsigned
    binary number to reflected binary Gray code.

    The operator >> is shift right. The operator ^ is exclusive or.
    Source: http://en.wikipedia.org/wiki/Gray_code
    """
    return (num >> 1) ^ num


def get_bit(decimal: int, n: int) -> int:
    """
    Function takes the decimal number
    Function takes the Nth bit (1 to 31)
    Return the value of Nth bit from decimal
    Source: http://icfun.blogspot.com/2009/04/get-n-th-bit-value-of-any-integer.html
    """
    constant = 1 << (n - 1)
    return 1 if decimal & constant else 0


class GrayCodeEncoder(Encoder):
    def __init__(self, rows: int, cols: int, depth: int):
        super().__init__(cols, rows)
        self.n = depth * 4  # number of frames to be computed
        self.patterns = []

        n_horiz_bits = math.ceil(math.log2(float(self.cols)))
        n_vert_bits = math.ceil(math.log2(float(self.rows)))

        # compute horizontal encoding patterns
        for i in range(depth):
            pattern = np.zeros((1, cols, 3), np.uint8)
            # loop through columns in first row
            for j in range(cols):
                gray = binary_to_gray(j)
                # amplitude of channels
                amp = get_bit(gray, n_horiz_bits - i)
                pattern[0, j] = [255.0 * amp, 255.0 * amp, 255.0 * amp]
            self.patterns.append(pattern)
            self.patterns.append(cv2.bitwise_not(pattern))

        # compute vertical encoding patterns
        for i in range(depth):
            pattern = np.zeros((rows, 1, 3), np.uint8)
            # Loop through rows in first column
            for j in range(rows):
                gray = binary_to_gray(j)
                # Amplitude of channels
                amp = get_bit(gray, n_vert_bits - i)
                pattern[j, 0] = [255.0 * amp, 255.0 * amp, 255.0 * amp]
            self.patterns.append(pattern)
            self.patterns.append(cv2.bitwise_not(pattern))

    def get_encoding_pattern(self, depth) -> np.array:
        return self.patterns[depth]


class GrayCodeDecoder(Decoder):
    def __init__(self, cols: int, rows: int, depth: int):
        super().__init__(cols, rows)
        self.n = depth * 4 + 2
        self.frames = self.n * [None]
        
    def gray_to_binary(self, num: int) -> int:
        mask = num >> 1
        while mask != 0:
            num ^= mask
            mask >>= 1
        return num

    def decode_frames(self) -> Tuple[np.array, np.array, np.array]:
        horizontal_codes = np.zeros((self.rows, self.cols))
        vertical_codes = np.zeros((self.rows, self.cols))
        mask = np.zeros((self.rows, self.cols))

        
        # Deel om het masker te berekenen, zoals opdracht aan geeft het verschil tussen volledig licht en volledig dark
        full_light = self.frames[0]
        full_dark = self.frames[1]
        diff = cv2.absdiff(full_light, full_dark)
        _, mask = cv2.threshold(cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY), 50, 255, cv2.THRESH_BINARY)
        mask = mask.astype(bool)
        
        depth = self.n // 4  # Aantal bits

        horiz_gray = np.zeros((self.rows, self.cols), dtype=np.uint16)
        vert_gray = np.zeros((self.rows, self.cols), dtype=np.uint16)

        # Decode horizontal Gray code
        for i in range(depth):
            normal = cv2.cvtColor(self.frames[2 * i], cv2.COLOR_BGR2GRAY)
            inverse = cv2.cvtColor(self.frames[2 * i + 1], cv2.COLOR_BGR2GRAY)
            bit_mask = (normal > inverse).astype(np.uint16)
            horiz_gray = (horiz_gray << 1) | bit_mask

        # Decode vertical Gray code
        for i in range(depth):
            idx = 2 * depth + 2 * i
            normal = cv2.cvtColor(self.frames[idx], cv2.COLOR_BGR2GRAY)
            inverse = cv2.cvtColor(self.frames[idx + 1], cv2.COLOR_BGR2GRAY)
            bit_mask = (normal > inverse).astype(np.uint16)
            vert_gray = (vert_gray << 1) | bit_mask

        # Gray Code naar binary
        gray_to_bin_vec = np.vectorize(self.gray_to_binary)
        horizontal_codes = gray_to_bin_vec(horiz_gray)
        vertical_codes = gray_to_bin_vec(vert_gray)

        # Mask toepassen
        horizontal_codes[~mask] = 0
        vertical_codes[~mask] = 0

        return horizontal_codes, vertical_codes, mask
    
    
    def visualize_codes(code_map: np.ndarray, mask: np.ndarray = None) -> np.ndarray:
        norm = cv2.normalize(code_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        color_map = cv2.applyColorMap(norm.astype(np.uint8), cv2.COLORMAP_SUMMER)

        if mask is not None:
            color_map[~mask] = [0, 0, 0]

        return color_map

    def set_frame(self, depth: int, frame: np.array):
        self.frames[depth] = frame

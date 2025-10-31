from .GrayCodeCodec import GrayCodeDecoder
from .utils import load_images
import cv2
import numpy as np
import os

def process_view(view_name, xml_path):
    print(f"Verwerken van {view_name}..., {xml_path}")

    frames = load_images(xml_path)
    if not frames:
        print(f"Fout bij laden van testdata voor {view_name}!")
        return None

    rows, cols = frames[0].shape[:2]
    total_frames = len(frames)
    depth = (total_frames - 2) // 4

    decoder = GrayCodeDecoder(cols, rows, depth)
    for i, frame in enumerate(frames):
        decoder.set_frame(i, frame)

    horizontal, vertical, mask = decoder.decode_frames()

    coordinate_array = np.stack((horizontal, vertical), axis=-1).astype(np.int64)

    coordinate_array[~mask] = [-1, -1]

    output_dir = "output_task1"
    os.makedirs(output_dir, exist_ok=True)

    horiz_visual = GrayCodeDecoder.visualize_codes(horizontal, mask)
    vert_visual = GrayCodeDecoder.visualize_codes(vertical, mask)

    cv2.imwrite(os.path.join(output_dir, f"{view_name}_horizontal_codes.jpg"), horiz_visual)
    cv2.imwrite(os.path.join(output_dir, f"{view_name}_vertical_codes.jpg"), vert_visual)
    cv2.imwrite(os.path.join(output_dir, f"{view_name}_mask.jpg"), mask.astype(np.uint8) * 255)
    
    false_image = vertical * cols + horizontal

    false_color_visual = GrayCodeDecoder.visualize_codes(false_image, mask)

    cv2.imwrite(os.path.join(output_dir, f"{view_name}_false_image.jpg"), false_color_visual)

    print(f"{view_name} opgeslagen in /output_task1")

    return coordinate_array
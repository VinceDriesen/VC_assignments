from skimage.metrics import structural_similarity as compare_ssim
import cv2 as cv
import numpy as np
import os
import imutils
from matplotlib import pyplot as plt

dirname = os.path.dirname(__file__)

template_images = [
    os.path.join(dirname, "../template_images/01.JPG"), 
    os.path.join(dirname, "../template_images/05.JPG")
]

input_images_01 = [
    ("short_01", os.path.join(dirname, "input/01_short_01.jpg")),
]

input_images_05 = [
    ("short_08", os.path.join(dirname, "input/05_short_08.jpg")),
]

folderName = os.path.join(dirname, f"output")
os.makedirs(folderName, exist_ok=True)

processed_foler = os.path.join(dirname, "processed")
os.makedirs(processed_foler, exist_ok=True)


def read_image(image_path):
    img = cv.imread(image_path, cv.IMREAD_GRAYSCALE)
    assert img is not None, f"Bestand kon niet worden gelezen: {image_path}"
    return img

def compute_dft(img):
    dft = cv.dft(np.float32(img), flags=cv.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    return dft_shift

def compute_magnitude_spectrum(dft_shift):
    magnitude = cv.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1])
    magnitude_spectrum = 20 * np.log(magnitude + 1e-5)  # Voorkomt log(0)
    return magnitude_spectrum

def butterworth_filter(shape, d0, n):
    P, Q = shape
    H = np.zeros((P, Q), dtype=np.float32)
    for u in range(P):
        for v in range(Q):
            D_uv = np.sqrt((u - P/2)**2 + (v - Q/2)**2)
            H[u, v] = 1 / (1 + (D_uv / d0)**(2*n))
    return H

def apply_filter_and_inverse_dft(dft_shift, filter_mask):
    fshift = dft_shift * filter_mask[:, :, np.newaxis]
    f_ishift = np.fft.ifftshift(fshift)
    img_back = cv.idft(f_ishift)
    img_back = cv.magnitude(img_back[:, :, 0], img_back[:, :, 1])
    return img_back


def filter_image(img_path):
    d0 = 250  
    n = 2 

    img = read_image(img_path)

    dft_shift = compute_dft(img)
    magnitude_spectrum = compute_magnitude_spectrum(dft_shift)

    rows, cols = img.shape
    filter_mask = butterworth_filter((rows, cols), d0, n)
    img_back = apply_filter_and_inverse_dft(dft_shift, filter_mask)

    return img_back

def main():
    for idx, template in enumerate(template_images):
        template_image = filter_image(template)
        input_images = input_images_01 if idx == 0 else input_images_05
        for name, input_image in input_images:
            filtered_input_image = filter_image(input_image)
            
            image1 = template_image
            image2 = filtered_input_image
            
            image1 = cv.normalize(image1, None, 0, 255, cv.NORM_MINMAX)
            image1 = np.uint8(image1)
            
            image2 = cv.normalize(image2, None, 0, 255, cv.NORM_MINMAX)
            image2 = np.uint8(image2)
            
            color_image = cv.imread(input_image) 
            processed_sub_foler = os.path.join(processed_foler, f"input_name_{name}")
            os.makedirs(processed_sub_foler, exist_ok=True)
            cv.imwrite(os.path.join(processed_sub_foler, f"template_{name}.jpg"), image1)
            cv.imwrite(os.path.join(processed_sub_foler, f"input_{name}.jpg"), image2)
            (score, diff) = compare_ssim(image1, image2, full=True, win_size=5)
            diff = (diff * 255).astype("uint8")
            print(f"SSIM for {name}: {score}")
            
            _, thresh = cv.threshold(diff, 150, 255, cv.THRESH_BINARY_INV)
            cnts = cv.findContours(thresh.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            cnts = imutils.grab_contours(cnts)
 
            for c in cnts:
                (x, y, w, h) = cv.boundingRect(c)
                cv.rectangle(color_image, (x, y), (x + w, y + h), (0, 0, 255), 2)

            cv.imwrite(os.path.join(folderName, f"{name}.jpg"), color_image)
            # cv.imwrite(os.path.join(folderName, "Diff.jpg"), diff)
            # cv.imwrite(os.path.join(folderName, "Thresh.jpg"), thresh)
           

if __name__ == "__main__":
    main()


from skimage.metrics import structural_similarity as compare_ssim
import cv2 as cv
import imutils
import os
import sys

dirname = os.path.dirname(__file__)

template_images = [
    os.path.join(dirname, "../template_images/01.JPG"), 
    os.path.join(dirname, "../template_images/05.JPG")
]

input_images_01 = [
    ("missing_hole_01", os.path.join(dirname, "input/01_missing_hole_01.jpg")),
    ("spur_01", os.path.join(dirname, "input/01_spur_01.jpg")),
]

input_images_05 = [
    ("missing_hole_08", os.path.join(dirname, "input/05_missing_hole_08.jpg")),
    ("spur_03", os.path.join(dirname, "input/05_spur_03.jpg"))
]
output_folder = os.path.join(dirname, "output")
os.makedirs(output_folder, exist_ok=True)
processed_foler = os.path.join(dirname, "processed")
os.makedirs(processed_foler, exist_ok=True)

for idx, template in enumerate(template_images):
    input_images = input_images_01 if idx == 0 else input_images_05
    for name, input_image in input_images:
        image1 = cv.imread(template)
        image2 = cv.imread(input_image)

        gray_img_1 = cv.cvtColor(image1, cv.COLOR_BGR2GRAY)
        gray_img_2 = cv.cvtColor(image2, cv.COLOR_BGR2GRAY)
        
        processed_sub_foler = os.path.join(processed_foler, f"input_name_{name}")
        os.makedirs(processed_sub_foler, exist_ok=True)
        cv.imwrite(os.path.join(processed_sub_foler, f"template_{name}.jpg"), gray_img_1)
        cv.imwrite(os.path.join(processed_sub_foler, f"input_{name}.jpg"), gray_img_2)

        (score, diff) = compare_ssim(gray_img_1, gray_img_2, full=True)
        diff = (diff * 255).astype("uint8")
        print(f"SSIM for {name}: {score}")

        _, thresh = cv.threshold(diff, 100, 255, cv.THRESH_BINARY_INV)
        cnts = cv.findContours(thresh.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        cnts = imutils.grab_contours(cnts)

        for c in cnts:
            (x, y, w, h) = cv.boundingRect(c)
            cv.rectangle(image1, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv.rectangle(image2, (x, y), (x + w, y + h), (0, 0, 255), 2)

        output_path = os.path.join(output_folder, f"{name}.jpg")
        cv.imwrite(output_path, image2)
        print(f"Saved: {output_path}")
        

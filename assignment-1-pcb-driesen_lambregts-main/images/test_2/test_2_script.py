import cv2 as cv
import numpy as np
from skimage.metrics import structural_similarity as compare_ssim
import os

dirname = os.path.dirname(__file__)

template_images = [
    os.path.join(dirname, "../template_images/01.JPG"), 
    os.path.join(dirname, "../template_images/05.JPG")
]

input_images_01 = [
    ("mouse_bite_03", os.path.join(dirname, "input/01_mouse_bite_03.jpg")),
    ("spurious_copper_01", os.path.join(dirname, "input/01_spurious_copper_01.jpg")),
]

input_images_05 = [
    ("mouse_bite_08", os.path.join(dirname, "input/05_mouse_bite_08.jpg")),
    ("spurious_copper_08", os.path.join(dirname, "input/05_spurious_copper_08.jpg"))
]

output_folder = os.path.join(dirname, "output")
os.makedirs(output_folder, exist_ok=True)
processed_foler = os.path.join(dirname, "processed")
os.makedirs(processed_foler, exist_ok=True)

for idx, template_path in enumerate(template_images):
    input_images = input_images_01 if idx == 0 else input_images_05

    for name, input_path in input_images:
        print(f"Processing defect: {name}, Image: {input_path}")

        image1 = cv.imread(template_path)
        image2 = cv.imread(input_path)


        grayscale1 = cv.cvtColor(image1, cv.COLOR_BGR2GRAY)
        grayscale2 = cv.cvtColor(image2, cv.COLOR_BGR2GRAY)

        grayscale1 = cv.fastNlMeansDenoising(grayscale1, None, 10, 7, 21)
        grayscale2 = cv.fastNlMeansDenoising(grayscale2, None, 10, 7, 21)
       
        processed_sub_foler = os.path.join(processed_foler, f"input_name_{name}")
        os.makedirs(processed_sub_foler, exist_ok=True)
        cv.imwrite(os.path.join(processed_sub_foler, f"template_{name}.jpg"), grayscale1)
        cv.imwrite(os.path.join(processed_sub_foler, f"input_{name}.jpg"), grayscale2)
        
        (score, diff) = compare_ssim(grayscale1, grayscale2, full=True)
        diff = (diff * 255).astype("uint8")
        print(f"SSIM score for {name}: {score}")

        _, thresh = cv.threshold(diff, 110, 255, cv.THRESH_BINARY_INV)

        kernel = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
        processed_diff = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel)

        contours, _ = cv.findContours(processed_diff, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        result_image = image2.copy()

        for contour in contours:
            area = cv.contourArea(contour)
            x, y, w, h = cv.boundingRect(contour)

            if area > 58:
                cv.rectangle(result_image, (x, y), (x + w, y + h), (0, 0, 255), 2)

        output_path = os.path.join(output_folder, f"{name}.jpg")
        cv.imwrite(output_path, result_image)
        print(f"Saved: {output_path}")

        # Display the images
        # cv.namedWindow("Original Image", cv.WINDOW_NORMAL)
        # cv.resizeWindow("Original Image", 600, 400)
        # cv.imshow("Original Image", image1)
 
        # cv.namedWindow("Defect Image", cv.WINDOW_NORMAL)
        # cv.resizeWindow("Defect Image", 600, 400)
        # cv.imshow("Defect Image", image2)
 
        # cv.namedWindow("Detection", cv.WINDOW_NORMAL)
        # cv.resizeWindow("Detection", 600, 400)
        # cv.imshow("Detection", result_image)
 
        # cv.namedWindow("Processed Image", cv.WINDOW_NORMAL)
        # cv.resizeWindow("Processed Image", 600, 400)
        # cv.imshow("Processed Image", processed_diff)
 
        # cv.waitKey(0)


    print("-" * 40)


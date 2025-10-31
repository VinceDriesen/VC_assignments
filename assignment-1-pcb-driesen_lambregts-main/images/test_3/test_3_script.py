import cv2 as cv
import numpy as np
from skimage.metrics import structural_similarity as compare_ssim
import os

# Set up file paths
dirname = os.path.dirname(__file__)

template_images = [
    os.path.join(dirname, "../template_images/01.JPG"), 
    os.path.join(dirname, "../template_images/05.JPG")
]

input_images_01 = [
    ("open_circuit", os.path.join(dirname, "input/01_open_circuit_01.jpg")),
]

input_images_05 = [
    ("open_circuit_03", os.path.join(dirname, "input/05_open_circuit_03.jpg")),
]

# Create output directory
output_folder = os.path.join(dirname, "output")
os.makedirs(output_folder, exist_ok=True)


processed_foler = os.path.join(dirname, "processed")
os.makedirs(processed_foler, exist_ok=True)



# Loop over templates and inputs
for idx, template_path in enumerate(template_images):
    print(f"Processing template: {template_path}")
    
    # Select correct input list
    input_images = input_images_01 if idx == 0 else input_images_05

    for name, input_path in input_images:
        print(f"Processing defect: {name}, Image: {input_path}")

        # Load images
        image1 = cv.imread(template_path)
        image2 = cv.imread(input_path)

        # Apply frequency-based noise removal
        denoised_image = cv.medianBlur(image2, 3)
        gray_image2 = cv.cvtColor(denoised_image, cv.COLOR_BGR2GRAY)

        # Convert images to grayscale
        gray_image1 = cv.cvtColor(image1, cv.COLOR_BGR2GRAY)
        
        processed_sub_foler = os.path.join(processed_foler, f"input_name_{name}")
        os.makedirs(processed_sub_foler, exist_ok=True)
        cv.imwrite(os.path.join(processed_sub_foler, f"template_{name}.jpg"), gray_image1)
        cv.imwrite(os.path.join(processed_sub_foler, f"input_{name}.jpg"), gray_image2)

        # Compute SSIM and get the difference image
        (score, diff) = compare_ssim(gray_image2, gray_image1, full=True)
        diff = (diff * 255).astype("uint8")
        diff = cv.bitwise_not(diff)

        # Apply thresholding to get binary mask of differences
        _, diff_thresh = cv.threshold(diff, 120, 255, cv.THRESH_BINARY)

        # Find contours
        contours, _ = cv.findContours(diff_thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        result_image = denoised_image.copy()

        # Draw bounding boxes around defects
        for contour in contours:
            area = cv.contourArea(contour)
            x, y, w, h = cv.boundingRect(contour)
            if area > 90:
                print(f"Defect at ({x}, {y}), size: {w}x{h}, area: {area}")
                cv.rectangle(result_image, (x, y), (x + w, y + h), (0, 0, 255), 2)

            
        # Save the processed image in the output folder
        output_path = os.path.join(output_folder, f"{name}.jpg")
        cv.imwrite(output_path, result_image)
        print(f"Saved: {output_path}")

        # Display the images
        # cv.namedWindow("Original Image", cv.WINDOW_NORMAL)
        # cv.resizeWindow("Original Image", 600, 400)
        # cv.imshow("Original Image", diff)
 
        # cv.namedWindow("Defect Image", cv.WINDOW_NORMAL)
        # cv.resizeWindow("Defect Image", 600, 400)
        # cv.imshow("Defect Image", diff_thresh)
 
        # cv.namedWindow("Detection", cv.WINDOW_NORMAL)
        # cv.resizeWindow("Detection", 600, 400)
        # cv.imshow("Detection", result_image)
 
        # cv.namedWindow("Processed Image", cv.WINDOW_NORMAL)
        # cv.resizeWindow("Processed Image", 600, 400)
        # cv.imshow("Processed Image", denoised_image)
        # cv.waitKey(0)

    print("-" * 40)
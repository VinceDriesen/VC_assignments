import cv2 as cv
from skimage.metrics import structural_similarity as compare_ssim
import numpy as np
import os
from matplotlib import pyplot as plt

dirname = os.path.dirname(__file__)

def apply_noise_filter(image):
    blurred = cv.GaussianBlur(image, (5, 5), 0)
    filtered = cv.bilateralFilter(blurred, 9, 75, 75)
    return filtered

template_images = [
    os.path.join(dirname, "../template_images/01.JPG"), 
    os.path.join(dirname, "../template_images/05.JPG")
]

input_images_01 = [
    ("missing_hole_03", os.path.join(dirname, "input/01_missing_hole_03.jpg")),
    ("open_circuit_01", os.path.join(dirname, "input/01_open_circuit_01.jpg")),
]

input_images_05 = [
    ("missing_hole_02", os.path.join(dirname, "input/05_missing_hole_02.jpg")),
    ("mouse_bite_02", os.path.join(dirname, "input/05_mouse_bite_02.jpg")),
]

folderName = os.path.join(dirname, f"output")
os.makedirs(folderName, exist_ok=True)
processed_foler = os.path.join(dirname, "processed")
os.makedirs(processed_foler, exist_ok=True)

def SIFT(image_path):
    imgGray = cv.imread(image_path, cv.IMREAD_GRAYSCALE)
    imgGray = apply_noise_filter(imgGray)
    sift = cv.SIFT_create()
    kp, des = sift.detectAndCompute(imgGray, None)
    return kp, des

def ORB(image_path):
    imgGray = cv.imread(image_path, cv.IMREAD_GRAYSCALE)
    imgGray = apply_noise_filter(imgGray)
    orb = cv.ORB_create()
    kp, des = orb.detectAndCompute(imgGray, None)
    return kp, des

def FLANN(img_path_1, img_path_2):
    kp1, des1 = SIFT(img_path_1)
    kp2, des2 = SIFT(img_path_2)
    
    FLANN_INDEX_KDTREE = 1
    indexParams = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    searchParams = dict(checks=50)
    
    flann = cv.FlannBasedMatcher(indexParams, searchParams)
    matches = flann.knnMatch(des1, des2, k=2)
    
    good_matches = [m for m, n in matches if m.distance < 0.75 * n.distance]
    print(f"Number of good matches: {len(good_matches)}")
    return good_matches, kp1, kp2

def homography(img_path_1, img_path_2):
    img1_color = cv.imread(img_path_1)
    img2_color = cv.imread(img_path_2)
    matches, kp1, kp2 = FLANN(img_path_1, img_path_2)
    
    if len(matches) > 800:
        srcPoints = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
        destPoints = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1,1,2)
        M, mask = cv.findHomography(srcPoints, destPoints, cv.RANSAC, 5)
        h, w, c = img2_color.shape
        aligned_img = cv.warpPerspective(img1_color, M, (w, h))
        return aligned_img
    else:
        print("Not enough matches")
        return None

def find_differences(template_path, input_path, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    image1 = cv.imread(template_path)
    image2 = cv.imread(input_path)

    grayscale1 = apply_noise_filter(cv.cvtColor(image1, cv.COLOR_BGR2GRAY))
    grayscale2 = apply_noise_filter(cv.cvtColor(image2, cv.COLOR_BGR2GRAY))
    
    grayscale1 = cv.fastNlMeansDenoising(grayscale1, None, 10, 7, 21)
    grayscale2 = cv.fastNlMeansDenoising(grayscale2, None, 10, 7, 21)
    
    name = os.path.basename(input_path) 
    processed_sub_foler = os.path.join(processed_foler, f"input_name_{os.path.splitext(name)[0]}")
    os.makedirs(processed_sub_foler, exist_ok=True)
    cv.imwrite(os.path.join(processed_sub_foler, f"template_{name}"), grayscale1)
    cv.imwrite(os.path.join(processed_sub_foler, f"input_{name}"), grayscale2)
    
    (score, diff) = compare_ssim(grayscale1, grayscale2, full=True)
    diff = (diff * 255).astype("uint8")
    print(f"SSIM score: {score}")
    
    _, thresh = cv.threshold(diff, 220, 255, cv.THRESH_BINARY_INV)
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (5, 5))
    processed_diff = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel)
    contours, hierarchy = cv.findContours(processed_diff, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    result_image = image2.copy()
    
    for contour in contours:
        area = cv.contourArea(contour)
        x, y, w, h = cv.boundingRect(contour)
        if area > 150:
            print(f"Defect at ({x}, {y}), size: {w}x{h}, area: {area}")
            cv.rectangle(result_image, (x, y), (x + w, y + h), (0, 0, 255), 2)
    
    output_path = os.path.join(output_folder, name)
    cv.imwrite(output_path, result_image)
    print(f"Saved: {output_path}")
    
    # Display the images
    # cv.namedWindow("Original Image", cv.WINDOW_NORMAL)
    # cv.resizeWindow("Original Image", 600, 400)
    # cv.imshow("Original Image", grayscale1)
    # cv.namedWindow("Defect Image", cv.WINDOW_NORMAL)
    # cv.resizeWindow("Defect Image", 600, 400)
    # cv.imshow("Defect Image", grayscale2)
    # cv.namedWindow("Detection", cv.WINDOW_NORMAL)
    # cv.resizeWindow("Detection", 600, 400)
    # cv.imshow("Detection", result_image)
    # cv.namedWindow("Processed Image", cv.WINDOW_NORMAL)
    # cv.resizeWindow("Processed Image", 600, 400)
    # cv.imshow("Processed Image", diff)
    # cv.waitKey(6000)

def main():
    for idx, template in enumerate(template_images):
        input_images = input_images_01 if idx == 0 else input_images_05
        for name, input_image in input_images:
            aligned_img = homography(input_image, template)
            if aligned_img is not None:
                output_image_path = os.path.join(folderName, f"{name}.jpg")
                cv.imwrite(output_image_path, aligned_img)
                find_differences(template, output_image_path, f"{folderName}/differences")

if __name__ == "__main__":
    main()

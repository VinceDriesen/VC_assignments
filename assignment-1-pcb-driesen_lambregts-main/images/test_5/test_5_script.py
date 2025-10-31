import cv2 as cv
from skimage.metrics import structural_similarity as compare_ssim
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
    ("missing_hole_06", os.path.join(dirname, "input/01_missing_hole_06.jpg")),
    ("mouse_bite_13", os.path.join(dirname, "input/01_mouse_bite_13.jpg")),
]

input_images_05 = [
    ("short_04", os.path.join(dirname, "input/05_short_04.jpg")),
    ("spurious_copper_07", os.path.join(dirname, "input/05_spurious_copper_07.jpg")),
]

folderName = os.path.join(dirname, f"output")
os.makedirs(folderName, exist_ok=True)
processed_foler = os.path.join(dirname, "processed")
os.makedirs(processed_foler, exist_ok=True)


def SIFT(image_path):
    imgGray = cv.imread(image_path, cv.IMREAD_GRAYSCALE)
    
    sift = cv.SIFT_create()
    kp, des = sift.detectAndCompute(imgGray, None)
    return kp, des
    # imgGray = cv.drawKeypoints(imgGray, kp, None, flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    # plt.figure()
    # plt.title("SIFT")
    # plt.imshow(imgGray, cmap="gray")
    # plt.show()

def SURF(image_path):
    imgGray = cv.imread(image_path, cv.IMREAD_GRAYSCALE)

    
    surf = cv.xfeatures2d.SURF_create(400)  # Hessian threshold
    kp, des = surf.detectAndCompute(imgGray, None)
    return kp, des
    # imgGray = cv.drawKeypoints(imgGray, kp, None, flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    # plt.figure()
    # plt.title("SURF")
    # plt.imshow(imgGray, cmap="gray")
    # plt.show()

def ORB(image_path):
    imgGray = cv.imread(image_path, cv.IMREAD_GRAYSCALE)
    
    if imgGray is None:
        print("Error: Image not found or cannot be read.")
        return
    
    orb = cv.ORB_create()
    kp, des = orb.detectAndCompute(imgGray, None)
    return kp, des
    # imgGray = cv.drawKeypoints(imgGray, kp, None, flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    # plt.figure()
    # plt.title("ORB")
    # plt.imshow(imgGray, cmap="gray")
    # plt.show()

def BRIEF(image_path):
    imgGray = cv.imread(image_path, cv.IMREAD_GRAYSCALE)
    

    star = cv.xfeatures2d.StarDetector_create()
    brief = cv.xfeatures2d.BriefDescriptorExtractor_create()
    kp = star.detect(imgGray, None)
    kp, des = brief.compute(imgGray, kp)
    return kp, des
    # imgGray = cv.drawKeypoints(imgGray, kp, None, flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    # plt.figure()
    # plt.title("BRIEF")
    # plt.imshow(imgGray, cmap="gray")
    # plt.show()

def FAST(image_path):
    imgGray = cv.imread(image_path, cv.IMREAD_GRAYSCALE)

    fast = cv.FastFeatureDetector_create()
    kp, des = fast.detect(imgGray, None)
    return kp, des
    # imgGray = cv.drawKeypoints(imgGray, kp, None, flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    # plt.figure()
    # plt.title("FAST")
    # plt.imshow(imgGray, cmap="gray")
    # plt.show()
    
def knn(img_path_1, img_path_2):
    img1 = cv.imread(img_path_1, cv.IMREAD_GRAYSCALE)
    img2 = cv.imread(img_path_2, cv.IMREAD_GRAYSCALE)
    
    kp1, des1 = SIFT(img_path_1)
    kp2, des2 = SIFT(img_path_2)
    bf = cv.BFMatcher()
    
    nNeighbors = 2
    matches = bf.knnMatch(des1, des2, k=nNeighbors)
    goodMatches = []
    testRatio = 0.10
    for m, n in matches:
        if m.distance < testRatio * n.distance:
            goodMatches.append([m])
    imgMatch = cv.drawMatchesKnn(img1, kp1, img2, kp2, goodMatches, None, flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS) 
    plt.figure()
    plt.imshow(imgMatch)
    plt.show()


def bruteForce(img_path_1, img_path_2):
    img1 = cv.imread(img_path_1, cv.IMREAD_GRAYSCALE)
    img2 = cv.imread(img_path_2, cv.IMREAD_GRAYSCALE)
    
    kp1, des1 = ORB(img_path_1)
    kp2, des2 = ORB(img_path_2)
    bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True)
    
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x:x.distance)
    nMatches = 20
    imgMatch = cv.drawMatches(img1, kp1, img2, kp2, matches[:nMatches], None, flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    
    plt.figure()
    plt.imshow(imgMatch)
    plt.show()

def FLANN(img_path_1, img_path_2):
    kp1, des1 = SIFT(img_path_1)
    kp2, des2 = SIFT(img_path_2)
    
    FLANN_INDEX_KDTREE = 1
    nKDtrees = 5
    nLeafChecks = 50
    nNeighbors = 2
    testRatio = 0.10
    indexParams = dict(algorithm=FLANN_INDEX_KDTREE, trees=nKDtrees)
    searchParams = dict(checks=nLeafChecks)
    
    flann = cv.FlannBasedMatcher(indexParams, searchParams)
    
    matches = flann.knnMatch(des1, des2, k=nNeighbors)
    
    good_matches = []
    for m, n in matches:
        if m.distance < testRatio * n.distance:
            good_matches.append(m)

    print(f"Number of good matches: {len(good_matches)}")

    # imgMatch = cv.drawMatches(img1, kp1, img2, kp2, good_matches, None, flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    # plt.figure(figsize=(10, 5))
    # plt.imshow(imgMatch)
    # plt.axis('off')
    # plt.show()
    
    return good_matches, kp1, kp2
    
def homography(img_path_1, img_path_2):
    img1_color = cv.imread(img_path_1)
    img2_color = cv.imread(img_path_2)

    matches, kp1, kp2 = FLANN(img_path_1, img_path_2)
    minGoodMatches = 20
    
    if len(matches) > minGoodMatches:
        srcPoints = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
        destPoints = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1,1,2)
        errorTreshold = 5

        M, mask = cv.findHomography(srcPoints, destPoints, cv.RANSAC, errorTreshold)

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


    grayscale1 = cv.cvtColor(image1, cv.COLOR_BGR2GRAY)
    grayscale2 = cv.cvtColor(image2, cv.COLOR_BGR2GRAY)

    (score, diff) = compare_ssim(grayscale1, grayscale2, full=True)
    diff = (diff * 255).astype("uint8")
    print(f"SSIM score: {score}")

    _, thresh = cv.threshold(diff, 110, 255, cv.THRESH_BINARY_INV)


    contours, _ = cv.findContours(thresh.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    result_image = image2.copy()

    for contour in contours:
        area = cv.contourArea(contour)
        x, y, w, h = cv.boundingRect(contour)

        if area > 58:
            print(f"Defect at ({x}, {y}), size: {w}x{h}, area: {area}")
            cv.rectangle(result_image, (x, y), (x + w, y + h), (0, 0, 255), 2)

    output_path = os.path.join(output_folder, os.path.basename(input_path))
    cv.imwrite(output_path, result_image)


def main():
    for idx, template in enumerate(template_images):
        input_images = input_images_01 if idx == 0 else input_images_05
        for name, input_image in input_images:
            aligned_img = homography(input_image, template)
            if aligned_img is not None:
                processed_image_path = os.path.join(processed_foler, f"{name}.jpg")
                cv.imwrite(processed_image_path, aligned_img)
                find_differences(template, processed_image_path, f"{folderName}")

           
if __name__ == "__main__":
    main()

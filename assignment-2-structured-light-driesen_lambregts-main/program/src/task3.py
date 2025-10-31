import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import open3d as o3d
from tqdm import tqdm
import random

OUTPUT_DIR = "output_task3"
PROCESSED_SUBDIR = "processed"
RESULTS_SUBDIR = "results"
dirname = os.path.dirname(__file__)


def find_matches(global_id_left: np.ndarray, global_id_right: np.ndarray) -> dict:
    matches = {}
    h, w = global_id_right.shape[:2]

    coord_to_pixel_right = {}
    for y in tqdm(range(h), leave=False):
        for x in range(w):
            coord = tuple(global_id_right[y, x])
            if coord != (-1, -1):
                coord_to_pixel_right[coord] = (y, x)

    h, w = global_id_left.shape[:2]
    for y in tqdm(range(h), leave=False):
        for x in range(w):
            coord = tuple(global_id_left[y, x])
            if coord != (-1, -1) and coord in coord_to_pixel_right:
                matches[(y, x)] = coord_to_pixel_right[coord]

    print(f"Aantal matches gevonden: {len(matches)}")
    return matches


def save_matches_visualization(left_img, right_img, kp_left, kp_right, matches_list):
    vis_output_path = os.path.join(OUTPUT_DIR, PROCESSED_SUBDIR, 'combined_matches.jpg')
    os.makedirs(os.path.dirname(vis_output_path), exist_ok=True)

    num_matches_to_draw = min(100, len(matches_list))
    selected_matches = random.sample(matches_list, num_matches_to_draw)

    img_matches = cv2.drawMatches(
        left_img, kp_left,
        right_img, kp_right,
        selected_matches, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    cv2.imwrite(vis_output_path, img_matches)


def process_stereo_correspondences(K, dist, global_id_left, global_id_right):
    os.makedirs(os.path.join(OUTPUT_DIR, PROCESSED_SUBDIR), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, RESULTS_SUBDIR), exist_ok=True)

    left_img_path = os.path.join(dirname, '../dataset/GrayCodes/view0/00.jpg')
    right_img_path = os.path.join(dirname, '../dataset/GrayCodes/view1/00.jpg')
    left_img_for_vis = cv2.imread(left_img_path)
    right_img_for_vis = cv2.imread(right_img_path)

    if left_img_for_vis is None or right_img_for_vis is None:
        print("Kon visualisatiebeelden niet laden!")
        return None

    matches = find_matches(global_id_left, global_id_right)

    if not matches:
        print("Geen matches gevonden!")
        return None

    kp_left = []
    kp_right = []
    matches_list = []
    pts_left_pixels = []
    pts_right_pixels = []

    for idx, ((yL, xL), (yR, xR)) in enumerate(matches.items()):
        kp_left.append(cv2.KeyPoint(float(xL), float(yL), 1))
        kp_right.append(cv2.KeyPoint(float(xR), float(yR), 1))
        matches_list.append(cv2.DMatch(_queryIdx=idx, _trainIdx=idx, _distance=0))
        pts_left_pixels.append((xL, yL))
        pts_right_pixels.append((xR, yR))

    save_matches_visualization(left_img_for_vis, right_img_for_vis, kp_left, kp_right, matches_list)

    pts_left = np.array(pts_left_pixels, dtype=np.float32)
    pts_right = np.array(pts_right_pixels, dtype=np.float32)

    E, mask = cv2.findEssentialMat(pts_left, pts_right, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)

    _, R, t, mask_pose = cv2.recoverPose(E, pts_left, pts_right, K, mask=mask)

    points_3d, colors = triangulate_points(
        matches=matches,
        K=K,
        dist=dist,
        R=R,
        t=t,
        color_image=left_img_for_vis
    )

    visualize_point_cloud(points_3d, colors)

    return points_3d, colors


def triangulate_points(matches, K, dist, R, t, color_image):
    pts_left_pixels = np.array([(x, y) for (y, x) in matches.keys()], dtype=np.float32)
    pts_right_pixels = np.array([(x, y) for (y, x) in matches.values()], dtype=np.float32)

    pts_left_ud = cv2.undistortPoints(pts_left_pixels.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2).T
    pts_right_ud = cv2.undistortPoints(pts_right_pixels.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2).T

    P1 = K @ np.hstack((np.eye(3), np.zeros((3, 1))))
    P2 = K @ np.hstack((R, t))

    points_hom = cv2.triangulatePoints(P1, P2, pts_left_ud, pts_right_ud)

    points_3d = cv2.convertPointsFromHomogeneous(points_hom.T).reshape(-1, 3)

    colors = []
    for (y, x) in matches.keys():
        if 0 <= y < color_image.shape[0] and 0 <= x < color_image.shape[1]:
            colors.append(color_image[y, x])
        else:
            colors.append([0, 0, 0])

    colors = np.array(colors)

    return points_3d, colors

def visualize_point_cloud(points_3d: np.ndarray, colors: np.ndarray):
    R_correction = np.array([
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, -1],
    ])
    points_3d_corrected = (R_correction @ points_3d.T).T

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_3d_corrected)
    pcd.colors = o3d.utility.Vector3dVector(colors[:, ::-1].astype(np.float64) / 255.0)

    output_ply_path = os.path.join(OUTPUT_DIR, RESULTS_SUBDIR, "output_point_cloud.ply")
    o3d.io.write_point_cloud(output_ply_path, pcd)

    o3d.visualization.draw_geometries([pcd])


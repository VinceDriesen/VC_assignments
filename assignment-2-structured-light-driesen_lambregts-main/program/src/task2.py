import numpy as np
import cv2 as cv
import os
from .utils import load_images 

OUTPUT_DIR = 'output_task2'
PROCESSED_SUBDIR = 'processed'
UNDISTORTED_SUBDIR = 'undistorted'

def calibrate_camera(xml_path, chessboard_size=(9,7), frame_size=(1440,1080)):

    os.makedirs(os.path.join(OUTPUT_DIR, PROCESSED_SUBDIR), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, UNDISTORTED_SUBDIR), exist_ok=True)
    
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    
    objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
    
    objpoints = []
    imgpoints = []

    frames = load_images(xml_path)
    if not frames:
        raise FileNotFoundError(f"Geen frames gevonden in XML-bestand: {xml_path}")
    
    print(f"Found {len(frames)} frames.")
    
    for i, frame in enumerate(frames):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        
        ret, corners = cv.findChessboardCorners(gray, chessboard_size, None)
        
        if ret:
            objpoints.append(objp)
            corners_refined = cv.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
            imgpoints.append(corners_refined)
            
            frame_with_corners = frame.copy()
            cv.drawChessboardCorners(frame_with_corners, chessboard_size, corners_refined, ret)
            
            cv.imwrite(
                os.path.join(OUTPUT_DIR, PROCESSED_SUBDIR, f'processed_frame_{i:02d}.jpg'),
                frame_with_corners
            )

    ret, cameraMatrix, dist, rvecs, tvecs = cv.calibrateCamera(
        objpoints, imgpoints, frame_size, None, None)
    
    for i, frame in enumerate(frames):
        h, w = frame.shape[:2]
        
        newCameraMatrix, roi = cv.getOptimalNewCameraMatrix(
            cameraMatrix, dist, (w,h), 1, (w,h))
        
        dst = cv.undistort(frame, cameraMatrix, dist, None, newCameraMatrix)
        x, y, w, h = roi
        dst = dst[y:y+h, x:x+w]
        
        cv.imwrite(
            os.path.join(OUTPUT_DIR, UNDISTORTED_SUBDIR, f'undistorted_frame_{i:02d}.jpg'),
            dst
        )
    
    return {
        'retval': ret,
        'camera_matrix': cameraMatrix,
        'distortion': dist,
        'rotation_vecs': rvecs,
        'translation_vecs': tvecs,
        'objpoints': objpoints,
        'imgpoints': imgpoints
    }
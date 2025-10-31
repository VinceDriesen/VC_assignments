from src.task1 import process_view
from src.task2 import calibrate_camera
from src.task3 import process_stereo_correspondences

import os
dirname = os.path.dirname(__file__)
dataSetPath = 'GrayCodes'

def task1():
    global_id_left = process_view("left", os.path.join(dirname, f"dataset/{dataSetPath}/graycodes_view0.xml"))
    global_id_right = process_view("right", os.path.join(dirname, f"dataset/{dataSetPath}/graycodes_view1.xml"))
    return global_id_left, global_id_right
    
def task2():
    result = calibrate_camera(
        xml_path=os.path.join(dirname, f"dataset/{dataSetPath}/graycodes_chess.xml"),
        chessboard_size=(9,7),
        frame_size=(1440,1080)
    )

    print("Camera calibration results:")
    print(f"Camera matrix:\n{result['camera_matrix']}")
    print(f"Distortion coefficients:\n{result['distortion']}")
    return result
    
def task3(result2, global_id_left, global_id_right):
    results = process_stereo_correspondences(
        K=result2['camera_matrix'],
        dist=result2['distortion'],
        global_id_left = global_id_left,
        global_id_right = global_id_right 
    )
    


def main():
    global_id_left, global_id_right = task1()
    result2 = task2()
    task3(result2, global_id_left, global_id_right)

if __name__ == "__main__":
    main()

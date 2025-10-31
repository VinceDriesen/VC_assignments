import tensorflow as tf
import numpy as np
import cv2
import os
import time
import pyautogui

def preprocess_frame(frame, target_height, target_width):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (target_width, target_height))
    img_normalized = img_resized.astype('float32') / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0)
    return img_batch

def test_model(model_path, camera_index, img_height, img_width, class_names):
    if not os.path.exists(model_path):
        print(f"Fout: Modelbestand niet gevonden op {model_path}")
        exit()
    try:
        print("Model laden...")
        model = tf.keras.models.load_model(model_path)
        print("Model succesvol geladen.")
    except Exception as e:
        print(f"Fout bij het laden van het model: {e}")
        exit()

    print(f"Camera openen met index {camera_index}...")
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Fout: Kan camera met index {camera_index} niet openen.")
        print("Probeer eventueel een andere index (bijv. 1 of -1).")
        exit()
    print("Camera geopend. Druk op 'q' om te stoppen.")

    prev_time = 0

    while True:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)  # Spiegelbeeld van de camera
        if not ret:
            print("Fout: Kan geen frame van camera lezen.")
            break

        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        prev_time = current_time

        frame_to_process = frame.copy()
        processed_frame = preprocess_frame(frame_to_process, img_height, img_width)
        predictions = model.predict(processed_frame)

        predicted_class_index = np.argmax(predictions[0])
        predicted_class_name = class_names[predicted_class_index]
        confidence = np.max(predictions[0]) * 100
        
        # Als juiste pose gedetecteerd wordt en vertrouwen is hoog genoeg
        if predicted_class_name == "pose_a":
            pyautogui.keyDown('left')
            time.sleep(0.1)
            pyautogui.keyUp('left')
        elif predicted_class_name == "pose_b":
            pyautogui.keyDown('up')
            time.sleep(0.1)
            pyautogui.keyUp('up')
        elif predicted_class_name == "pose_c":
            pyautogui.keyDown('right')
            time.sleep(0.1)
            pyautogui.keyUp('right')

        display_text = f"Pose: {predicted_class_name} ({confidence:.1f}%)"
        fps_text = f"FPS: {fps:.1f}"

        cv2.putText(frame, display_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, fps_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

        cv2.imshow('Live Pose Prediction - Druk op "q" om te stoppen', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Stoppen...")
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Camera en vensters gesloten.")

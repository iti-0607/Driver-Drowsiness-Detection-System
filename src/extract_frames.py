import cv2
import os

# -------- SETTINGS --------
video_folder = "dataset/raw_videos"
output_folder = "dataset/images"

frame_skip = 5  # take 1 frame every 5 frames

labels = ['alert', 'drowsy', 'yawn', 'head_tilt']

for label in labels:
    video_path = os.path.join(video_folder, f"{label}.mp4")
    save_path = os.path.join(output_folder, label)

    os.makedirs(save_path, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    count = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % frame_skip == 0:
            frame = cv2.resize(frame, (224, 224))
            filename = f"{label}_{saved}.jpg"
            cv2.imwrite(os.path.join(save_path, filename), frame)
            saved += 1

        count += 1

    cap.release()
    print(f"{label}: {saved} images saved")

print("All videos processed!")
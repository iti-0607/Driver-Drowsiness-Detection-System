import cv2
import os

# -------- SETTINGS --------
save_path = "../dataset/images"
img_size = 224

# Labels mapping
labels = {
    'a': 'alert',
    'd': 'drowsy',
    'y': 'yawn',
    't': 'head_tilt'
}

# Create folders if not exist
for label in labels.values():
    os.makedirs(os.path.join(save_path, label), exist_ok=True)

cap = cv2.VideoCapture(0)

print("\nInstructions:")
print("Press 'a' → Alert")
print("Press 'd' → Drowsy (eyes closed)")
print("Press 'y' → Yawning")
print("Press 't' → Head tilt")
print("Press 'q' → Quit\n")

count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not working")
        break

    frame = cv2.flip(frame, 1)

    # Show instructions on screen
    cv2.putText(frame, "A:Alert D:Drowsy Y:Yawn T:Tilt Q:Quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.imshow("Data Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if chr(key) in labels:
        label = labels[chr(key)]

        img = cv2.resize(frame, (img_size, img_size))

        filename = f"{label}_{count}.jpg"
        filepath = os.path.join(save_path, label, filename)

        cv2.imwrite(filepath, img)

        print(f"Saved: {filepath}")
        count += 1

cap.release()
cv2.destroyAllWindows()
import winsound
import cv2
import numpy as np
import mediapipe as mp
import math
from tensorflow.keras.models import load_model

# -------- LOAD MODEL --------
model = load_model("models/drowsiness_model.h5")
labels = ['alert', 'drowsy', 'yawn', 'head_tilt']

# -------- MEDIAPIPE --------
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(refine_landmarks=True)

# -------- CAMERA --------
cap = cv2.VideoCapture(0)

# -------- VARIABLES --------
eye_closed_frames = 0
drowsy_score = 0

# -------- FUNCTIONS --------
def dist(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

def calculate_head_tilt(landmarks):
    left_eye = landmarks[33]
    right_eye = landmarks[263]

    dx = right_eye.x - left_eye.x
    dy = right_eye.y - left_eye.y

    angle = math.degrees(math.atan2(dy, dx))
    return angle

def calculate_ear(landmarks):
    left = [33, 160, 158, 133, 153, 144]
    ear = (dist(landmarks[left[1]], landmarks[left[5]]) +
           dist(landmarks[left[2]], landmarks[left[4]])) / \
          (2.0 * dist(landmarks[left[0]], landmarks[left[3]]))
    return ear

def calculate_mar(landmarks):
    return abs(landmarks[13].y - landmarks[14].y)

# -------- MAIN LOOP --------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    status = "ALERT"

    # -------- FEATURE DETECTION --------
    if result.multi_face_landmarks:
        landmarks = result.multi_face_landmarks[0].landmark

    #     mp.solutions.drawing_utils.draw_landmarks(
    # frame,
    # result.multi_face_landmarks[0],
    # mp_face.FACEMESH_TESSELATION
    # )

        ear = calculate_ear(landmarks)
        mar = calculate_mar(landmarks)

        angle = calculate_head_tilt(landmarks)

        # Head tilt detection
        if abs(angle) > 15:
            drowsy_score += 2
            status = "DROWSY (Head Tilt)"

        # Eyes closed logic
        if ear < 0.2:
            eye_closed_frames += 1
            drowsy_score += 2
        else:
            eye_closed_frames = 0

        if eye_closed_frames > 15:
            status = "DROWSY (Eyes)"

        # Yawning logic
        if mar > 0.05:
            drowsy_score += 2
            status = "DROWSY (Yawning)"

    # -------- ML MODEL --------
    img = cv2.resize(frame, (224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)
    ml_label = labels[np.argmax(prediction)]

    if ml_label == "drowsy":
        drowsy_score += 3

    # -------- FINAL DECISION --------

    if drowsy_score > 15:
        status = "DROWSY !!!"
        winsound.Beep(1000, 500)

    # Reduce score slowly (to avoid flickering)
    drowsy_score = max(0, drowsy_score - 1)

    # -------- DISPLAY --------
    cv2.putText(frame, f"Status: {status}", (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.putText(frame, f"Score: {drowsy_score}", (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.imshow("Smart Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
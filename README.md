# 🚗 Driver Drowsiness Detection System using Artificial Intelligence 💤

## 📌 Overview

Driver drowsiness is one of the major causes of road accidents, especially during long-distance and night driving. Fatigue reduces attention, reaction time, and decision-making ability, which can lead to serious accidents.

This project presents a **real-time Driver Drowsiness Detection System** using **Artificial Intelligence, Computer Vision, and Deep Learning** techniques. The system continuously monitors the driver’s facial behavior through a webcam and detects signs of drowsiness such as:

* 👁️ Eye Closure
* 😮 Yawning
* 🤕 Head Tilt

When drowsiness is detected, the system triggers an alert alarm to warn the driver.

---

# 🧠 Hybrid AI-Based Approach

Instead of relying on a single method, this project uses a **Hybrid Intelligent System** combining:

✅ Deep Learning Model (MobileNetV2)
✅ Facial Landmark Detection (MediaPipe Face Mesh)
✅ Temporal Scoring Mechanism

This combination improves:

* Stability
* Accuracy
* Real-time performance
* Reduction of false positives

---

# ⚙️ Key Features

✨ Real-time webcam monitoring
✨ Facial landmark tracking (468 face points)
✨ Eye Aspect Ratio (EAR) calculation
✨ Mouth Aspect Ratio (MAR) calculation
✨ Head tilt angle detection
✨ Deep learning-based classification
✨ Drowsiness score system
✨ Alarm/Buzzer alert system
✨ Real-time status display
✨ Temporal behavior analysis

---

# 🛠️ Technologies Used

| Technology   | Purpose                         |
| ------------ | ------------------------------- |
| Python       | Core programming language       |
| OpenCV       | Real-time video processing      |
| TensorFlow   | Deep learning framework         |
| MobileNetV2  | CNN model for classification    |
| MediaPipe    | Facial landmark detection       |
| NumPy        | Numerical computation           |
| Scikit-learn | Dataset splitting and utilities |
| Winsound     | Alarm/Buzzer system             |

---

# 🤖 AI Concepts and Techniques Used

## 🔹 Computer Vision

Used OpenCV for:

* Webcam access
* Frame processing
* Real-time display

## 🔹 Deep Learning

Used MobileNetV2 transfer learning model for:

* Feature learning
* Real-time classification

## 🔹 Facial Landmark Detection

Used MediaPipe Face Mesh to detect:

* 468 facial landmark points

## 🔹 Feature Extraction

Extracted:

* EAR (Eye Aspect Ratio)
* MAR (Mouth Aspect Ratio)
* Head Tilt Angle

## 🔹 Temporal Analysis

Implemented a scoring mechanism to:

* Avoid false detection
* Analyze driver behavior over time

---

# 📂 Dataset Creation

Instead of depending only on online datasets, we created a **custom dataset** for better real-world performance.

## 📸 Data Collection Methods

* Webcam image capture
* Video recording
* Video-to-frame extraction

## 📁 Dataset Classes

* Alert
* Drowsy
* Yawn
* Head Tilt

## 📈 Dataset Improvements

To improve generalization, dataset included:

* Different lighting conditions
* Different face angles
* Different expressions
* Head movements
* Slight positional changes

---

# 🧹 Data Preprocessing

Before training:

* Images resized to 224×224
* Pixel normalization performed
* Images converted to NumPy arrays
* Labels encoded into classes
* Train-validation split applied

---

# 🧠 Model Training

## 🔹 Model Used

MobileNetV2 (Transfer Learning)

## 🔹 Why MobileNetV2?

* Lightweight
* Fast
* Suitable for real-time systems
* Efficient for webcam applications

## 🔹 Training Process

1. Images loaded from dataset
2. Converted into arrays using NumPy
3. Passed into TensorFlow model
4. Model trained on four classes:

   * Alert
   * Drowsy
   * Yawn
   * Head Tilt

## 🔹 Output

Trained model saved as:

```bash
models/drowsiness_model.h5
```

---

# 🔍 Facial Landmark Detection

MediaPipe Face Mesh detects **468 facial landmarks** on the face.

Key regions used:

* Eyes
* Mouth
* Face orientation

These landmarks help in:

* Eye closure detection
* Yawning detection
* Head tilt detection

---

# 👁️ Eye Aspect Ratio (EAR)

EAR is used to measure eye openness.

* Low EAR → Eyes closed
* Continuous low EAR → Drowsiness

---

# 😮 Mouth Aspect Ratio (MAR)

MAR is used to detect yawning.

* High MAR → Mouth widely open
* Repeated yawning → Increased drowsiness score

---

# 🤕 Head Tilt Detection

The angle between facial landmark points is calculated to detect:

* Head tilt
* Abnormal posture

Large tilt angle may indicate:

* Fatigue
* Loss of attention

---

# 📊 Temporal Scoring System

One of the most important components of the project is the **Drowsiness Score Mechanism**.

Instead of making decisions from a single frame, the system accumulates evidence over time.

## 🔹 Score Calculation

| Event         | Score |
| ------------- | ----- |
| Eye Closure   | +2    |
| Yawning       | +2    |
| Head Tilt     | +2    |
| ML Prediction | +3    |

The score decreases gradually over time to avoid false positives.

## 🔹 Final Decision

If:

```text
Drowsiness Score > Threshold
```

Then:
🚨 Driver classified as DROWSY
🚨 Alarm triggered

---

# 🚨 Alarm System

When drowsiness is detected:

* Alarm/Buzzer is activated
* Driver receives warning alert

This helps in:

* Preventing accidents
* Increasing driver awareness

---

# 🔄 System Workflow

## Step 1 — Webcam Capture

Real-time video captured using webcam.

## Step 2 — Face Detection

MediaPipe detects facial landmarks.

## Step 3 — Feature Extraction

System computes:

* EAR
* MAR
* Head Tilt

## Step 4 — Deep Learning Prediction

Frame passed to MobileNetV2 model.

## Step 5 — Score Calculation

Drowsiness score updated.

## Step 6 — Final Detection

If threshold crossed:

* Drowsiness detected
* Alarm activated

---

# 🖥️ Real-Time Output

The system displays:

* Driver Status (Alert / Drowsy)
* Drowsiness Score
* Facial Landmarks
* Alarm Alert

---

# 🚀 How to Run the Project

## 1️⃣ Clone Repository

```bash
git clone <repository-link>
cd Driver-Drowsiness-Detection
```

---

## 2️⃣ Create Virtual Environment

```bash
python -m venv venv
```

---

## 3️⃣ Activate Virtual Environment

### Windows PowerShell

```bash
.\venv\Scripts\Activate.ps1
```

### CMD

```bash
venv\Scripts\activate
```

---

## 4️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 5️⃣ Train Model 

```bash
python src/train_model.py
```

---

## 6️⃣ Run Detection System

```bash
python src/detect.py
```

---

## 📌 Note
Pretrained model file is already included in the repository.
Users can directly run the detection system without retraining.

# 📁 Project Structure

```text
Driver-Drowsiness/
│
├── dataset/
│   ├── raw_videos/
│   ├── images/
│
├── models/
│   └── drowsiness_model.h5
│
├── src/
│   ├── data_collection.py
│   ├── extract_frames.py
│   ├── train_model.py
│   ├── detect.py
│
├── requirements.txt
├── README.md
└── run_steps.txt
```

---

# ⚠️ Limitations

* Performance depends on lighting conditions
* Face should remain visible
* Accuracy depends on dataset quality
* Extreme face angles may reduce detection accuracy

---

# 🔮 Future Scope

🚀 Improve accuracy using larger dataset
🚀 Night-time detection using infrared cameras
🚀 Integration with vehicle systems
🚀 Mobile and embedded deployment
🚀 Cloud-based driver monitoring
🚀 Advanced behavioral analysis

---

# 🎓 Learning Outcomes

Through this project, we learned:

✅ Real-time computer vision
✅ Deep learning model training
✅ Facial landmark analysis
✅ Dataset creation and preprocessing
✅ TensorFlow and OpenCV integration
✅ AI system design
✅ Dependency and environment management
✅ Real-time intelligent system implementation

---

# 🌟 Conclusion

This project successfully demonstrates a **real-time intelligent Driver Drowsiness Detection System** using a hybrid AI approach.

By combining:

* Deep Learning
* Facial Landmark Analysis
* Temporal Scoring

the system provides robust and reliable drowsiness detection in real time.

---

# 👩‍💻 Team Information

SVNIT Surat
Department of Computer Science Engineering

---

# 📹 Demonstration

The project demonstrates:

* Real-time face monitoring
* Eye closure detection
* Yawning detection
* Head tilt analysis
* Drowsiness score calculation
* Alarm triggering system

---

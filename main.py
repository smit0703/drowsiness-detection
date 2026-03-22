"""
Driver Drowsiness Detection System
Real-time Eye Aspect Ratio (EAR) based fatigue detection
B.E. Project | Computer Engineering | MBIT, CVM University

Run: python main.py
Press Q to quit.
"""

import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist
from imutils import face_utils
import pygame
import time
import argparse

# ── Configuration ────────────────────────────────────────────────────
EAR_THRESHOLD    = 0.25   # Below this = eyes closed
CONSEC_FRAMES    = 48     # ~2 seconds at 25 FPS
MODEL_PATH       = "models/shape_predictor_68_face_landmarks.dat"
ALARM_PATH       = "assets/alarm.wav"

# dlib eye landmark indices
(L_START, L_END) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(R_START, R_END) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]


def eye_aspect_ratio(eye):
    """Calculate Eye Aspect Ratio (EAR)."""
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)


def init_alarm():
    """Initialize pygame mixer for alarm sound."""
    try:
        pygame.mixer.init()
        pygame.mixer.music.load(ALARM_PATH)
        return True
    except Exception as e:
        print(f"Warning: Could not load alarm — {e}")
        return False


def run_detection(camera_index=0):
    """Main detection loop."""
    print("Loading face detector and landmark predictor...")
    detector  = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(MODEL_PATH)
    alarm_ok  = init_alarm()

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("❌ Cannot open camera.")
        return

    frame_count  = 0   # consecutive closed-eye frames
    alarm_on     = False
    total_alerts = 0

    print("✅ Detection started. Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray, 0)

        for face in faces:
            shape     = predictor(gray, face)
            shape_np  = face_utils.shape_to_np(shape)

            left_eye  = shape_np[L_START:L_END]
            right_eye = shape_np[R_START:R_END]

            left_ear  = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)
            ear        = (left_ear + right_ear) / 2.0

            # Draw eye contours
            left_hull  = cv2.convexHull(left_eye)
            right_hull = cv2.convexHull(right_eye)
            cv2.drawContours(frame, [left_hull],  -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [right_hull], -1, (0, 255, 0), 1)

            if ear < EAR_THRESHOLD:
                frame_count += 1
                if frame_count >= CONSEC_FRAMES:
                    # Drowsiness detected!
                    if not alarm_on:
                        alarm_on = True
                        total_alerts += 1
                        print(f"⚠️  DROWSINESS DETECTED! (Alert #{total_alerts})")
                        if alarm_ok:
                            pygame.mixer.music.play(-1)

                    cv2.putText(frame, "⚠ DROWSINESS ALERT!", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
                    cv2.rectangle(frame, (0, 0),
                                  (frame.shape[1], frame.shape[0]), (0, 0, 255), 4)
            else:
                frame_count = 0
                if alarm_on:
                    alarm_on = False
                    if alarm_ok:
                        pygame.mixer.music.stop()

            # HUD
            status_color = (0, 0, 255) if alarm_on else (0, 255, 0)
            status_text  = "DROWSY" if alarm_on else "ALERT"
            cv2.putText(frame, f"EAR: {ear:.3f}", (frame.shape[1]-160, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, f"Status: {status_text}", (10, frame.shape[0]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

        cv2.imshow("Drowsiness Detection System", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nSession ended. Total alerts: {total_alerts}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    args = parser.parse_args()
    run_detection(args.camera)

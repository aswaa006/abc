"""
Face Emotion Recognition Project
Author: Aswath S
Description: Detects faces and recognizes facial emotions in real-time using webcam.
"""

import cv2
from fer import FER
import datetime
import os

# Create a directory to save optional captures
os.makedirs("assets/captured", exist_ok=True)

# Initialize webcam
cap = cv2.VideoCapture(0)

# Initialize FER emotion detector (MTCNN for better accuracy)
emotion_detector = FER(mtcnn=True)

# Get frame width/height (optional, for resizing)
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

print("🎥 Starting webcam... Press 'c' to capture emotion or 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Error accessing webcam!")
        break

    # Detect emotions in the current frame
    results = emotion_detector.detect_emotions(frame)

    # Loop through detected faces
    for face in results:
        (x, y, w, h) = face["box"]
        emotions = face["emotions"]
        top_emotion = max(emotions, key=emotions.get)
        confidence = emotions[top_emotion]

        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Display detected emotion
        cv2.putText(frame, f"{top_emotion.upper()} ({confidence*100:.1f}%)",
                    (x, y - 10), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 255), 2)

    # Display the live video feed
    cv2.imshow("Facial Emotion Recognition - Press 'c' to capture, 'q' to quit", frame)

    key = cv2.waitKey(1) & 0xFF

    # Press 'c' to capture the current frame with detected emotions
    if key == ord('c'):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"assets/captured/emotion_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"📸 Saved capture: {filename}")

    # Press 'q' to quit the program
    elif key == ord('q'):
        print("👋 Exiting...")
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

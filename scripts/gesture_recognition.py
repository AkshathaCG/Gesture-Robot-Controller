
import cv2
import mediapipe as mp
import math
from collections import deque

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)

# Gesture mapping
GESTURE_MAP = {
    0: "STOP",
    1: "FORWARD",
    2: "BACKWARD",
    3: "LEFT",
    4: "RIGHT",
    5: "STOP"
}

def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def count_fingers(lm):
    wrist = lm[0]
    count = 0

    finger_pairs = [
        (8, 6),
        (12, 10),
        (16, 14),
        (20, 18)
    ]

    for tip, pip in finger_pairs:
        if distance(wrist, lm[tip]) > distance(wrist, lm[pip]):
            count += 1

    # Thumb
    if distance(lm[4], lm[17]) > distance(lm[3], lm[17]):
        count += 1

    return count

# Initialize camera
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

# Command filtering
history = deque(maxlen=5)
stable_command = "STOP"

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("Camera frame unavailable")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        raw_command = "STOP"
        finger_count = 0

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                lm = hand_landmarks.landmark

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                finger_count = count_fingers(lm)
                raw_command = GESTURE_MAP[finger_count]

        else:
            # No hand detected: immediately request STOP
            history.clear()
            stable_command = "STOP"

        if results.multi_hand_landmarks:
            history.append(raw_command)

            if len(history) == 5 and all(
                command == history[0] for command in history
            ):
                stable_command = history[0]

        cv2.putText(
            frame,
            f"Fingers: {finger_count}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Raw: {raw_command}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Stable: {stable_command}",
            (20, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("Gesture Robot Controller", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()



import cv2
import mediapipe as mp
import math
import time
from collections import deque

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


# -----------------------------
# Gesture recognition settings
# -----------------------------

GESTURE_MAP = {
    0: "STOP",
    1: "FORWARD",
    2: "BACKWARD",
    3: "LEFT",
    4: "RIGHT",
    5: "STOP"
}

VELOCITY_MAP = {
    "STOP": (0.0, 0.0),
    "FORWARD": (1.0, 0.0),
    "BACKWARD": (-1.0, 0.0),
    "LEFT": (0.0, 1.5),
    "RIGHT": (0.0, -1.5)
}


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def count_fingers(lm):
    wrist = lm[0]
    count = 0

    for tip, pip in (
        (8, 6), (12, 10), (16, 14), (20, 18)
    ):
        if distance(wrist, lm[tip]) > distance(wrist, lm[pip]):
            count += 1

    if distance(lm[4], lm[17]) > distance(lm[3], lm[17]):
        count += 1

    return count


# -----------------------------
# ROS 2 Controller
# -----------------------------

class GestureRobotController(Node):

    def __init__(self):
        super().__init__("gesture_robot_controller")

        self.publisher = self.create_publisher(
            Twist,
            "/turtle1/cmd_vel",
            10
        )

        self.get_logger().info(
            "Gesture Robot Controller initialized"
        )

    def publish_command(self, command):
        linear, angular = VELOCITY_MAP[command]

        msg = Twist()
        msg.linear.x = float(linear)
        msg.angular.z = float(angular)

        self.publisher.publish(msg)

    def stop_robot(self):
        self.publish_command("STOP")


# -----------------------------
# Main application
# -----------------------------

def main():

    rclpy.init()
    node = GestureRobotController()

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=0,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        node.get_logger().error("Cannot open webcam")
        node.destroy_node()
        rclpy.shutdown()
        raise RuntimeError("Camera unavailable")

    history = deque(maxlen=5)
    stable_command = "STOP"

    try:
        while rclpy.ok():

            success, frame = cap.read()

            if not success:
                node.get_logger().warning("Camera frame unavailable")
                node.stop_robot()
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

                history.append(raw_command)

                if len(history) == 5 and all(
                    cmd == history[0] for cmd in history
                ):
                    stable_command = history[0]

            else:
                history.clear()
                stable_command = "STOP"

            # Publish the current stable command
            node.publish_command(stable_command)

            rclpy.spin_once(node, timeout_sec=0)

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
                f"Command: {stable_command}",
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow("ROS 2 Gesture Robot Controller", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        pass

    finally:
        node.stop_robot()
        cap.release()
        hands.close()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()


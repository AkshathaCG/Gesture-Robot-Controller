#!/usr/bin/env python3
"""
Hand gesture control for Linux (MediaPipe Hands + OpenCV).

Finger count -> command:
    0 (fist)       STOP
    1              FORWARD
    2              BACKWARD
    3              LEFT
    4              RIGHT
    5 (open palm)  STOP
No hand in view -> STOP (safety default).

Modes:
    --mode print   prints commands to the terminal (default)
    --mode ros2    publishes geometry_msgs/Twist on /cmd_vel (needs ROS 2 sourced)

Quit with 'q' or ESC.
"""
import argparse
import collections
import math
import sys
import time

import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

GESTURE_MAP = {0: "STOP", 1: "FORWARD", 2: "BACKWARD", 3: "LEFT", 4: "RIGHT", 5: "STOP"}
# command -> (linear.x multiplier, angular.z multiplier)
VELOCITY = {
    "STOP": (0.0, 0.0),
    "FORWARD": (1.0, 0.0),
    "BACKWARD": (-1.0, 0.0),
    "LEFT": (0.0, 1.0),
    "RIGHT": (0.0, -1.0),
}


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def count_fingers(lm):
    """Count extended fingers. Orientation independent: compares distances
    from the wrist (fingers) or from the pinky base (thumb)."""
    wrist = lm[0]
    count = 0
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        if dist(wrist, lm[tip]) > dist(wrist, lm[pip]):
            count += 1
    # thumb: tip farther from pinky base than the thumb IP joint
    if dist(lm[4], lm[17]) > dist(lm[3], lm[17]):
        count += 1
    return count


class RosPublisher:
    def __init__(self, topic, lin, ang):
        import rclpy
        from geometry_msgs.msg import Twist

        self.rclpy = rclpy
        self.Twist = Twist
        self.lin, self.ang = lin, ang
        rclpy.init()
        self.node = rclpy.create_node("gesture_control")
        self.pub = self.node.create_publisher(Twist, topic, 10)

    def send(self, command):
        lx, az = VELOCITY[command]
        msg = self.Twist()
        msg.linear.x = lx * self.lin
        msg.angular.z = az * self.ang
        self.pub.publish(msg)

    def close(self):
        self.send("STOP")
        self.node.destroy_node()
        self.rclpy.shutdown()


class PrintPublisher:
    def __init__(self):
        self.last = None

    def send(self, command):
        if command != self.last:
            print(f"[cmd] {command}", flush=True)
            self.last = command

    def close(self):
        pass


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0, help="camera index (/dev/videoN)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--mode", choices=["print", "ros2"], default="print")
    p.add_argument("--topic", default="/cmd_vel")
    p.add_argument("--linear", type=float, default=0.2, help="m/s for FORWARD/BACKWARD")
    p.add_argument("--angular", type=float, default=0.8, help="rad/s for LEFT/RIGHT")
    p.add_argument("--hold", type=int, default=5, help="frames a gesture must persist before it is accepted")
    p.add_argument("--no-flip", action="store_true", help="do not mirror the preview")
    p.add_argument("--no-display", action="store_true", help="run headless (no window)")
    return p.parse_args()


def main():
    args = parse_args()

    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {args.camera}. Check `ls /dev/video*` and that you are in the 'video' group.")

    out = RosPublisher(args.topic, args.linear, args.angular) if args.mode == "ros2" else PrintPublisher()

    history = collections.deque(maxlen=args.hold)
    stable_cmd = "STOP"
    prev_t = time.time()
    fps = 0.0

    hands = mp_hands.Hands(
        max_num_hands=1,
        model_complexity=0,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed, exiting.", file=sys.stderr)
                break
            t0 = time.time()
            if not args.no_flip:
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            raw_cmd, n = "STOP", None
            if result.multi_hand_landmarks:
                hand = result.multi_hand_landmarks[0]
                n = count_fingers(hand.landmark)
                raw_cmd = GESTURE_MAP[n]
                if not args.no_display:
                    mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            # debounce: accept a command only after it is seen `hold` frames in a row
            history.append(raw_cmd)
            if len(history) == history.maxlen and len(set(history)) == 1:
                stable_cmd = raw_cmd

            out.send(stable_cmd)

            latency_ms = (time.time() - t0) * 1000
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_t, 1e-6))
            prev_t = now

            if not args.no_display:
                cv2.putText(frame, f"fingers: {n}  raw: {raw_cmd}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.putText(frame, f"CMD: {stable_cmd}", (10, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.putText(frame, f"{fps:.0f} FPS | {latency_ms:.0f} ms", (10, args.height - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                cv2.imshow("Gesture Control", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        out.close()
        hands.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

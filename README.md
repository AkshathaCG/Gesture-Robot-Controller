
# Hand Gesture-Based Robot Controller

A real-time hand gesture recognition project using Python, OpenCV and MediaPipe. Hand gestures are mapped to directional robot commands, with optional ROS 2 velocity publishing using `geometry_msgs/Twist`.

The project includes independent hand tracking, gesture recognition, a configurable controller and a ROS 2 integrated controller.

## Features

- Real-time hand detection and landmark tracking.
- Finger-count-based gesture recognition.
- Gesture stability filtering to reduce command jitter.
- ROS 2 velocity command publishing.
- Webcam-based robot control using hand gestures.
- OpenCV visual feedback.

## Gesture Mapping

| Fingers detected | Command |
|---|---|
| 0 – Fist | STOP |
| 1 | FORWARD |
| 2 | BACKWARD |
| 3 | LEFT |
| 4 | RIGHT |
| 5 – Open palm | STOP |
| No hand detected | STOP |

The recognition system uses geometric landmark distances and a rule-based approach rather than a trained machine-learning classifier.

## Project Structure

```text
gesture_robot_controller/
├── README.md
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── hand_tracking.py
│   ├── gesture_recognition.py
│   ├── gesture_control.py
│   └── ros2_gesture_control.py
├── docs/
└── screenshots/
```

## Technologies

- Python 3
- OpenCV
- MediaPipe
- NumPy
- ROS 2 Humble
- Ubuntu 22.04
- Turtlesim

## Installation

Install the required system packages:

```bash
sudo apt update
sudo apt install -y python3-venv v4l-utils
```

Create and activate a virtual environment:

```bash
python3 -m venv --system-site-packages venv
source venv/bin/activate
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

The virtual environment uses system site packages to access ROS 2 Python libraries.

## Running the Scripts

### 1. Hand Tracking

```bash
python scripts/hand_tracking.py
```

Displays detected hand landmarks and camera FPS.

### 2. Gesture Recognition

```bash
python scripts/gesture_recognition.py
```

Recognises finger-count gestures and displays the stable command.

### 3. Configurable Gesture Controller

Terminal output mode:

```bash
python scripts/gesture_control.py
```

ROS 2 mode:

```bash
source /opt/ros/humble/setup.bash
python scripts/gesture_control.py --mode ros2 --topic /turtle1/cmd_vel
```

Additional options include camera selection, velocity settings, gesture hold frames and headless operation.

### 4. Integrated ROS 2 Gesture Controller

Source ROS 2:

```bash
source /opt/ros/humble/setup.bash
```

Run:

```bash
python scripts/ros2_gesture_control.py
```

This application integrates webcam capture, hand tracking, gesture recognition and ROS 2 velocity publishing.

## Testing with Turtlesim

Open a terminal:

```bash
source /opt/ros/humble/setup.bash
ros2 run turtlesim turtlesim_node
```

In another terminal, run the integrated gesture controller:

```bash
cd ~/gesture_robot_controller
source venv/bin/activate
source /opt/ros/humble/setup.bash
python scripts/ros2_gesture_control.py
```

The turtle responds to recognised hand gestures through the `/turtle1/cmd_vel` topic.

To inspect published velocity commands:

```bash
ros2 topic echo /turtle1/cmd_vel
```

## Safety

The current ROS 2 demonstration has been tested using Turtlesim. It has not been validated for controlling a physical robot. Physical deployment requires additional safety measures, command limits and communication-loss handling.

## Future Improvements

- Train an ML-based gesture classifier using a custom landmark dataset.
- Improve gesture robustness under different lighting conditions.
- Add filtering to reduce landmark noise.
- Implement robotic arm control using hand-position mapping.
- Measure recognition accuracy, latency and FPS.
- Add command watchdog and safety handling for physical robots.


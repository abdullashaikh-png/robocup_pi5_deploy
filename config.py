import platform
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
IS_PI = platform.system() == "Linux" and platform.machine() in ("aarch64", "armv7l")

# Model selection: prefer NCNN directory, fall back to .pt automatically
NCNN_MODEL_DIR = BASE_DIR / "models" / "yolo26n_ncnn_model"
PT_MODEL_FILE = BASE_DIR / "models" / "yolo26n.pt"
MODEL_PATH = str(NCNN_MODEL_DIR if NCNN_MODEL_DIR.exists() else PT_MODEL_FILE)

# Inference parameters
IMGSZ = 320
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
# [32] = COCO 'sports ball'. Set to None when using custom-trained Rescue Line/Maze weights.
TARGET_CLASSES = [32]

# Camera parameters
USE_PICAMERA2 = IS_PI          # Uses CSI Pi Camera on Pi 5; set False if using USB webcam on Pi
USB_CAMERA_INDEX = 0
FRAME_WIDTH = 320
FRAME_HEIGHT = 240
TARGET_FPS = 30
EXPOSURE_US = 4000             # Locks Pi camera shutter to 4 ms to prevent motion blur
HORIZONTAL_FOV_DEG = 62.2      # Pi Camera Module 2/3 horizontal FOV
KNOWN_TARGET_WIDTH_CM = 4.27   # Golf ball / Rescue Line sphere (~4.3 cm)

# Tracking & PID steering
MIN_CONFIRM_FRAMES = 2
LOST_TIMEOUT_S = 0.35
EMA_ALPHA = 0.45
KP = 1.15
KI = 0.05
KD = 0.18
MAX_LINEAR_SPEED = 0.45
MAX_ANGULAR_SPEED = 1.0
STOP_DISTANCE_CM = 14.0

# Serial link to ESP32 or SPIKE Prime
SERIAL_PORT = "/dev/ttyUSB0" if IS_PI else "COM3"  # Change to /dev/ttyAMA0 for Pi GPIO UART
BAUD_RATE = 115200

# UI window: ON for Windows laptop testing, OFF (headless) on Pi 5 for max FPS
SHOW_DEBUG_WINDOW = not IS_PI
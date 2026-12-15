#!/usr/bin/env bash
set -e

echo "=== 1. Installing Raspberry Pi 5 OS dependencies ==="
sudo apt update
sudo apt install -y python3-pip python3-venv python3-picamera2 python3-opencv rpicam-apps

echo "=== 2. Creating venv with system-site-packages (for picamera2) ==="
python3 -m venv --system-site-packages venv
source venv/bin/activate

echo "=== 3. Installing Ultralytics, NCNN, and PySerial ==="
pip install -U pip
pip install -r requirements_pi5.txt

echo "=== 4. Checking NCNN model ==="
if [ ! -d "models/yolo26n_ncnn_model" ]; then
    echo "Exporting models/yolo26n.pt to NCNN (imgsz=320)..."
    yolo export model=models/yolo26n.pt format=ncnn imgsz=320
fi

echo "=== Setup complete. Run ./run_pi5.sh to start ==="
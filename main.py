import math
import signal
import time
import cv2
import numpy as np
from ultralytics import YOLO

import config as cfg
from camera import CameraStream
from serial_bridge import SerialBridge


def main() -> None:
    print(f"[INFO] Platform Pi={cfg.IS_PI} | Loading model: {cfg.MODEL_PATH}")
    model = YOLO(cfg.MODEL_PATH, task="detect")
    cam = CameraStream(
        width=cfg.FRAME_WIDTH,
        height=cfg.FRAME_HEIGHT,
        fps=cfg.TARGET_FPS,
        use_picamera2=cfg.USE_PICAMERA2,
        usb_index=cfg.USB_CAMERA_INDEX,
        exposure_us=cfg.EXPOSURE_US,
    )
    bridge = SerialBridge(cfg.SERIAL_PORT, cfg.BAUD_RATE)
    bridge.connect()
    cam.start()

    focal_px = (cfg.FRAME_WIDTH / 2.0) / math.tan(math.radians(cfg.HORIZONTAL_FOV_DEG) / 2.0)
    img_cx = cfg.FRAME_WIDTH / 2.0

    # Tracking & PID state
    confirm_count = 0
    last_seen = 0.0
    smooth_box = None
    locked_cls = "none"
    locked_conf = 0.0
    integral = 0.0
    prev_err = 0.0
    prev_t = time.monotonic()

    running = True

    def stop_handler(_sig, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)

    frame_idx = 0
    fps_t0 = time.monotonic()

    try:
        while running:
            t0 = time.monotonic()
            dt = max(1e-3, t0 - prev_t)
            prev_t = t0

            frame = cam.read()
            if frame is None:
                time.sleep(0.002)
                continue

            results = model.predict(
                source=frame,
                imgsz=cfg.IMGSZ,
                conf=cfg.CONF_THRESHOLD,
                iou=cfg.IOU_THRESHOLD,
                classes=cfg.TARGET_CLASSES,
                verbose=False,
            )
            boxes = results[0].boxes
            names = results[0].names

            detected = False
            action = "SEARCH"
            err_x = 0.0
            dist_cm = -1.0
            v_lin = cfg.MAX_LINEAR_SPEED
            v_ang = 0.0

            if len(boxes) > 0:
                best = max(boxes, key=lambda b: float(b.conf[0].item()))
                raw_box = np.array(best.xyxy[0].tolist(), dtype=np.float32)
                locked_cls = names[int(best.cls[0].item())]
                locked_conf = float(best.conf[0].item())
                confirm_count += 1
                last_seen = t0
                smooth_box = raw_box if smooth_box is None else (cfg.EMA_ALPHA * raw_box + (1.0 - cfg.EMA_ALPHA) * smooth_box)
            elif (t0 - last_seen) > cfg.LOST_TIMEOUT_S:
                confirm_count = 0
                smooth_box = None
                locked_cls = "none"
                locked_conf = 0.0
                integral = 0.0
                prev_err = 0.0

            if smooth_box is not None and confirm_count >= cfg.MIN_CONFIRM_FRAMES:
                detected = True
                x1, y1, x2, y2 = smooth_box.tolist()
                cx = (x1 + x2) / 2.0
                box_w = max(1.0, x2 - x1)
                err_x = max(-1.0, min(1.0, (cx - img_cx) / img_cx))
                dist_cm = (cfg.KNOWN_TARGET_WIDTH_CM * focal_px) / box_w

                if (t0 - last_seen) > 0.05:
                    action, v_lin, v_ang = "HOLD_LOST", 0.0, 0.0
                elif dist_cm <= cfg.STOP_DISTANCE_CM and abs(err_x) < 0.15:
                    action, v_lin, v_ang = "TARGET_REACHED", 0.0, 0.0
                else:
                    integral = max(-0.5, min(0.5, integral + err_x * dt))
                    deriv = (err_x - prev_err) / dt
                    prev_err = err_x
                    raw_ang = cfg.KP * err_x + cfg.KI * integral + cfg.KD * deriv
                    v_ang = max(-cfg.MAX_ANGULAR_SPEED, min(cfg.MAX_ANGULAR_SPEED, raw_ang))
                    v_lin = cfg.MAX_LINEAR_SPEED * max(0.25, 1.0 - abs(err_x))
                    action = "APPROACH"

            pkt = bridge.send(detected, locked_cls, locked_conf, err_x, dist_cm, action, v_lin, v_ang)

            frame_idx += 1
            if frame_idx % 20 == 0:
                fps = 20.0 / max(1e-3, time.monotonic() - fps_t0)
                loop_ms = (time.monotonic() - t0) * 1000.0
                print(f"[FPS: {fps:5.1f} | {loop_ms:5.1f} ms] {pkt}")
                fps_t0 = time.monotonic()

            if cfg.SHOW_DEBUG_WINDOW:
                cv2.line(frame, (int(img_cx), 0), (int(img_cx), cfg.FRAME_HEIGHT), (255, 255, 0), 1)
                if detected and smooth_box is not None:
                    x1, y1, x2, y2 = map(int, smooth_box.tolist())
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"{locked_cls} {locked_conf:.2f} err={err_x:+.2f} d={dist_cm:.0f}cm",
                        (x1, max(16, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 255, 0),
                        1,
                    )
                cv2.imshow("RoboCup Vision (Q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        bridge.close()
        cam.stop()
        if cfg.SHOW_DEBUG_WINDOW:
            cv2.destroyAllWindows()
        print("[INFO] Clean shutdown.")


if __name__ == "__main__":
    main()
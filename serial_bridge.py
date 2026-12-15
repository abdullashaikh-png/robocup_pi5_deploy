import json
from typing import Optional
import serial


class SerialBridge:
    """Sends CRC8-checked NDJSON packets to ESP32 or SPIKE Prime over USB/UART."""

    def __init__(self, port: str, baud_rate: int = 115200):
        self.port = port
        self.baud_rate = baud_rate
        self._ser: Optional[serial.Serial] = None
        self._seq = 0

    def connect(self) -> bool:
        try:
            self._ser = serial.Serial(self.port, self.baud_rate, timeout=0.02, write_timeout=0.02)
            return True
        except Exception as exc:
            print(f"[WARN] Serial {self.port} not connected ({exc}). Running vision-only dry run.")
            self._ser = None
            return False

    @staticmethod
    def _crc8(data: bytes) -> str:
        crc = 0x00
        for b in data:
            crc ^= b
            for _ in range(8):
                crc = ((crc << 1) ^ 0x07) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
        return f"{crc:02X}"

    def send(self, detected: bool, cls_name: str, conf: float,
             error_x: float, distance_cm: float, action: str,
             v_lin: float, v_ang: float) -> str:
        self._seq = (self._seq + 1) % 65536
        payload = {
            "seq": self._seq,
            "detected": detected,
            "class": cls_name,
            "conf": round(conf, 2),
            "err_x": round(error_x, 3),
            "dist_cm": round(distance_cm, 1),
            "act": action,
            "v_lin": round(v_lin, 3),
            "v_ang": round(v_ang, 3),
        }
        raw = json.dumps(payload, separators=(",", ":"))
        payload["crc"] = self._crc8(raw.encode("utf-8"))
        line = json.dumps(payload, separators=(",", ":")) + "\n"

        if self._ser is not None and self._ser.is_open:
            self._ser.write(line.encode("utf-8"))
        return line.strip()

    def close(self) -> None:
        if self._ser is not None and self._ser.is_open:
            self.send(False, "none", 0.0, 0.0, -1.0, "ESTOP", 0.0, 0.0)
            self._ser.flush()
            self._ser.close()
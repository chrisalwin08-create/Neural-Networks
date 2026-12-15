"""Live Sensor Data Integration: Simulator, USB Serial, Wi-Fi HTTP, and MQTT."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
import json
import math
import time
import numpy as np
import pandas as pd
import requests

try:
    import serial  # type: ignore
    import serial.tools.list_ports  # type: ignore

    PYSERIAL_AVAILABLE = True
except Exception:
    serial = None  # type: ignore
    PYSERIAL_AVAILABLE = False

try:
    import paho.mqtt.client as mqtt  # type: ignore

    MQTT_AVAILABLE = True
except Exception:
    mqtt = None  # type: ignore
    MQTT_AVAILABLE = False


def list_serial_ports() -> List[str]:
    """Return list of available COM/tty serial port names."""
    if not PYSERIAL_AVAILABLE or serial is None:
        return []
    try:
        return [p.device for p in serial.tools.list_ports.comports()]
    except Exception:
        return []


def generate_simulated_sensor_reading(
    step_idx: int,
    noise_level: float = 0.08,
    inject_anomaly: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Generate a realistic multi-channel IoT/biomedical sensor packet."""
    gen = rng or np.random.default_rng()
    t = step_idx * 0.25

    temp = 26.5 + 2.0 * math.sin(0.15 * t) + float(gen.normal(0, noise_level * 2.5))
    humidity = 52.0 + 4.5 * math.cos(0.10 * t) + float(gen.normal(0, noise_level * 5.0))
    # Synthetic ECG-like pulse wave
    phase = t % 2.0
    ecg = 0.1 * math.sin(3.0 * t) + (1.15 if 0.85 < phase < 1.0 else 0.0) + float(gen.normal(0, noise_level))
    accel_x = 0.25 * math.sin(0.8 * t) + float(gen.normal(0, noise_level))
    accel_y = 0.20 * math.cos(0.8 * t) + float(gen.normal(0, noise_level))
    accel_z = 9.81 + 0.12 * math.sin(1.2 * t) + float(gen.normal(0, noise_level))

    anomaly = 0
    if inject_anomaly:
        temp += float(gen.uniform(8.0, 14.0))
        ecg += float(gen.uniform(1.2, 2.5))
        accel_x += float(gen.uniform(2.5, 4.5))
        anomaly = 1

    return {
        "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
        "step": int(step_idx),
        "temperature_c": round(temp, 3),
        "humidity_pct": round(humidity, 3),
        "ecg_mv": round(ecg, 4),
        "accel_x": round(accel_x, 4),
        "accel_y": round(accel_y, 4),
        "accel_z": round(accel_z, 4),
        "anomaly": anomaly,
    }


def generate_simulated_sensor_batch(
    n_points: int = 120,
    anomaly_ratio: float = 0.15,
    noise_level: float = 0.08,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create a complete simulated multi-channel sensor dataset."""
    rng = np.random.default_rng(random_state)
    rows: List[Dict[str, Any]] = []
    for i in range(n_points):
        is_anom = bool(rng.random() < anomaly_ratio)
        rows.append(
            generate_simulated_sensor_reading(
                step_idx=i,
                noise_level=noise_level,
                inject_anomaly=is_anom,
                rng=rng,
            )
        )
    return pd.DataFrame(rows)


def parse_sensor_payload(raw_text: str, step_idx: int = 0) -> Optional[Dict[str, Any]]:
    """Parse a JSON object or comma-separated sensor line into a structured dict."""
    text = raw_text.strip()
    if not text:
        return None
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]

    if text.startswith("{"):
        data = json.loads(text)
        data.setdefault("timestamp", ts)
        data.setdefault("step", step_idx)
        return data

    parts = [p.strip() for p in text.split(",")]
    nums = [float(p) for p in parts]
    keys = ["temperature_c", "humidity_pct", "ecg_mv", "accel_x", "accel_y", "accel_z", "anomaly"]
    record: Dict[str, Any] = {"timestamp": ts, "step": step_idx}
    for idx, val in enumerate(nums):
        k = keys[idx] if idx < len(keys) else f"ch_{idx+1}"
        record[k] = val
    return record


def read_usb_serial_lines(
    port: str, baud_rate: int = 115200, max_lines: int = 10, timeout: float = 1.0
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Read up to max_lines packets from a USB Serial port (ESP32 / Arduino)."""
    if not PYSERIAL_AVAILABLE or serial is None:
        return [], "pyserial is not installed in this environment."
    readings: List[Dict[str, Any]] = []
    try:
        with serial.Serial(port=port, baudrate=baud_rate, timeout=timeout) as ser:
            time.sleep(0.15)
            for idx in range(max_lines):
                raw = ser.readline().decode("utf-8", errors="ignore").strip()
                if not raw:
                    continue
                parsed = parse_sensor_payload(raw, step_idx=idx)
                if parsed:
                    readings.append(parsed)
        return readings, None
    except Exception as exc:
        return [], f"Serial error on {port}: {exc}"


def fetch_http_sensor_reading(url: str, timeout: float = 2.5, step_idx: int = 0) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Poll an ESP32/Arduino HTTP JSON or CSV endpoint."""
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        parsed = parse_sensor_payload(resp.text, step_idx=step_idx)
        return parsed, None
    except Exception as exc:
        return None, f"HTTP request failed: {exc}"


def fetch_mqtt_snapshot(
    broker: str,
    port: int = 1883,
    topic: str = "neurolab/sensors",
    wait_seconds: float = 1.5,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Subscribe briefly to an MQTT topic and collect available messages."""
    if not MQTT_AVAILABLE or mqtt is None:
        return [], "paho-mqtt is not installed in this environment."

    messages: List[Dict[str, Any]] = []

    def _on_message(_client, _userdata, msg):
        try:
            payload = msg.payload.decode("utf-8", errors="ignore")
            parsed = parse_sensor_payload(payload, step_idx=len(messages))
            if parsed:
                messages.append(parsed)
        except Exception:
            pass

    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        client.on_message = _on_message
        client.connect(broker, int(port), keepalive=15)
        client.subscribe(topic)
        client.loop_start()
        time.sleep(wait_seconds)
        client.loop_stop()
        client.disconnect()
        return messages, None
    except Exception as exc:
        return [], f"MQTT connection failed ({broker}:{port}): {exc}"


ARDUINO_ESP32_SKETCH = """// NeuroLab ESP32 / Arduino JSON Serial & Wi-Fi Example
void setup() {
  Serial.begin(115200);
}

void loop() {
  float temp = 25.0 + (analogRead(34) / 4095.0) * 15.0;
  float hum  = 50.0 + (analogRead(35) / 4095.0) * 25.0;
  float ecg  = (analogRead(32) / 4095.0) * 2.0;

  Serial.print("{\\"temperature_c\\":");
  Serial.print(temp, 2);
  Serial.print(",\\"humidity_pct\\":");
  Serial.print(hum, 2);
  Serial.print(",\\"ecg_mv\\":");
  Serial.print(ecg, 3);
  Serial.println("}");
  delay(250);
}
"""

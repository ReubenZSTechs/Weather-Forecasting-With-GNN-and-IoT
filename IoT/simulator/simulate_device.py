"""
A pretend ESP32, to test the whole system without hardware. It sends the same messages as the firmware.

    python IoT/simulator/simulate_device.py                      # one reading per minute
    python IoT/simulator/simulate_device.py --interval 5         # one reading every 5 seconds
    python IoT/simulator/simulate_device.py --backfill-hours 6   # first send the last 6 hours

These readings are invented. Stop the real device first, and do not use them in your results.
"""
import argparse
import json
import math
import os
import random
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import paho.mqtt.client as mqtt
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def make_reading(recorded_at: datetime) -> dict:
    """A typical day in Jakarta: warmest around 14:00 WIB, and more humid when it is cooler."""
    hour = recorded_at.hour + recorded_at.minute / 60 + 7
    warmth = math.cos(2 * math.pi * (hour - 14) / 24)

    return {
        "recorded_at": recorded_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "temperature": round(28.5 + 3 * warmth + random.gauss(0, 0.2), 1),
        "humidity": round(78 - 12 * warmth + random.gauss(0, 1), 1),
    }


def connect(args: argparse.Namespace) -> mqtt.Client:
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=args.device_id)
    client.username_pw_set("weather-device", os.getenv("MQTT_DEVICE_PASSWORD", ""))
    client.connect(args.host, args.port)
    client.loop_start()
    return client


def publish(client: mqtt.Client, device_id: str, recorded_at: datetime):
    """Send one reading and wait until the broker has it."""
    reading = make_reading(recorded_at)
    message = client.publish(f"weather/{device_id}/readings", json.dumps(reading), qos=1)
    message.wait_for_publish(timeout=10)
    if not message.is_published():
        raise SystemExit("The broker did not accept the message. Check MQTT_DEVICE_PASSWORD in .env")
    print(reading, flush=True)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=os.getenv("MQTT_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MQTT_PORT", "1883")))
    parser.add_argument("--device-id", default="esp32-jakarta-01")
    parser.add_argument("--interval", type=float, default=60, help="seconds between two readings")
    parser.add_argument("--count", type=int, default=0, help="stop after this many live readings (0 = never)")
    parser.add_argument("--backfill-hours", type=int, default=0, help="first send one reading per minute of the past")
    return parser.parse_args()


def main():
    args = parse_arguments()
    client = connect(args)

    now = datetime.now(UTC).replace(microsecond=0)
    for minutes_ago in range(args.backfill_hours * 60, 0, -1):
        publish(client, args.device_id, now - timedelta(minutes=minutes_ago))

    sent = 0
    while args.count == 0 or sent < args.count:
        publish(client, args.device_id, datetime.now(UTC))
        sent += 1
        if sent != args.count:
            time.sleep(args.interval)

    client.disconnect()
    client.loop_stop()


if __name__ == "__main__":
    main()

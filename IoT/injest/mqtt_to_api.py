"""
Bridge between the IoT devices and the backend: MQTT message in, REST API call out.

    python IoT/injest/mqtt_to_api.py

Topic   : weather/<device_id>/readings
Message : {"recorded_at": "2027-01-01T06:40:00Z", "temperature": 29.8, "humidity": 72.0}

No reading gets lost when the backend is down:
  1. The broker keeps every message until we acknowledge it.
  2. We acknowledge a message only after the backend has saved it.
  3. A message that arrives twice is harmless, because the backend saves it only once.
"""
import json
import logging
import os
import time
from queue import Queue
from threading import Thread

import paho.mqtt.client as mqtt
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("mqtt_to_api")

CONFIG = {
    "MQTT_HOST": os.getenv("MQTT_HOST", "localhost"),
    "MQTT_PORT": int(os.getenv("MQTT_PORT", "1883")),
    "MQTT_USER": "weather-bridge",
    "MQTT_PASSWORD": os.getenv("MQTT_BRIDGE_PASSWORD", ""),
    "MQTT_TOPIC": "weather/+/readings",      # + means: any device

    "API_URL": os.getenv("API_URL", "http://localhost:8000"),
    "API_KEY": os.getenv("API_KEY", ""),
    "API_TIMEOUT": 10,
    "MAX_RETRY_WAIT": 60,
}

# The backend understood these and said no. Sending the same message again would not help.
REJECTED = (400, 404, 413, 422)


def parse_message(topic: str, payload: bytes) -> dict:
    """Turn an MQTT message into the JSON body of the REST API. Raises ValueError for a bad message."""
    device_id = topic.split("/")[1]
    reading = json.loads(payload)
    if not isinstance(reading, dict):
        raise ValueError("the message is not a JSON object")
    return {**reading, "device_id": device_id}      # the topic decides which device this is


class MqttToApiBridge:
    def __init__(self, config: dict = CONFIG):
        self.config = config
        self.waiting = Queue()

        self.api = requests.Session()
        self.api.headers["X-API-Key"] = config["API_KEY"]

        # clean_session=False: the broker remembers us and keeps our messages while we are offline
        # manual_ack=True: we decide when a message is finished
        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id="mqtt-to-api",
            clean_session=False,
            manual_ack=True,
        )
        self.client.username_pw_set(config["MQTT_USER"], config["MQTT_PASSWORD"])
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message

    def on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            logger.error(f"The MQTT broker refused the connection: {reason_code}")
            return
        client.subscribe(self.config["MQTT_TOPIC"], qos=1)
        logger.info(f"Connected, listening to {self.config['MQTT_TOPIC']}")

    def on_message(self, client, userdata, message):
        """Only put the message in line. Waiting for the API here would block the MQTT connection."""
        self.waiting.put(message)

    def send_to_api(self, reading: dict) -> bool:
        """One try. Returns True when the reading is finished: saved, or refused for good."""
        url = f"{self.config['API_URL']}/api/v1/sensors/readings"
        try:
            response = self.api.post(url, json=reading, timeout=self.config["API_TIMEOUT"])
        except requests.RequestException as error:
            logger.warning(f"The API is not reachable ({type(error).__name__})")
            return False

        if response.ok:
            logger.info(f"Saved reading of {reading['device_id']} at {reading.get('recorded_at')}")
            return True
        if response.status_code in REJECTED:
            logger.error(f"Reading refused, skipping it: {response.text[:300]}")
            return True

        logger.warning(f"The API answered {response.status_code}: {response.text[:200]}")
        return False

    def handle_message(self, message: mqtt.MQTTMessage):
        """Send one message to the API, and keep trying until it is finished."""
        try:
            reading = parse_message(message.topic, message.payload)
        except ValueError as error:
            logger.error(f"Bad message on {message.topic}, skipping it: {error}")
        else:
            wait = 1
            while not self.send_to_api(reading):
                logger.info(f"Trying again in {wait}s")
                time.sleep(wait)
                wait = min(wait * 2, self.config["MAX_RETRY_WAIT"])

        self.client.ack(message.mid, message.qos)

    def work(self):
        """Handle the waiting messages one by one, forever."""
        while True:
            message = self.waiting.get()
            try:
                self.handle_message(message)
            except Exception:
                logger.exception("Unexpected problem with a message; the broker will send it again later")

    def run(self):
        Thread(target=self.work, daemon=True).start()
        self.client.connect_async(self.config["MQTT_HOST"], self.config["MQTT_PORT"])
        self.client.loop_forever(retry_first_connection=True)


if __name__ == "__main__":
    MqttToApiBridge().run()

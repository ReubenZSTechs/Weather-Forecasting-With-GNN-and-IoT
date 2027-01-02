"""The bridge between MQTT and the REST API."""
from types import SimpleNamespace

import pytest
import requests

from IoT.injest import mqtt_to_api
from IoT.injest.mqtt_to_api import MqttToApiBridge, parse_message

TOPIC = "weather/esp32-jakarta-01/readings"


@pytest.fixture
def bridge(monkeypatch):
    """A bridge that remembers what it acknowledged and does not really wait."""
    monkeypatch.setattr(mqtt_to_api.time, "sleep", lambda seconds: None)
    bridge = MqttToApiBridge()
    bridge.acknowledged = []
    monkeypatch.setattr(bridge.client, "ack", lambda mid, qos: bridge.acknowledged.append(mid))
    return bridge


def answer_with(bridge, monkeypatch, *answers) -> list[dict]:
    """The API gives these answers one after another. An exception means it is not reachable."""
    remaining, sent = list(answers), []

    def post(url, json, timeout):
        assert bridge.acknowledged == [], "acknowledged before the API was finished"
        sent.append(json)
        answer = remaining.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(ok=answer < 400, status_code=answer, text="")

    monkeypatch.setattr(bridge.api, "post", post)
    return sent


def make_message(payload: bytes):
    return SimpleNamespace(topic=TOPIC, payload=payload, mid=7, qos=1)


def test_the_topic_decides_the_device():
    reading = parse_message(TOPIC, b'{"device_id": "someone-else", "temperature": 30}')
    assert reading == {"device_id": "esp32-jakarta-01", "temperature": 30}


def test_retries_until_the_api_is_back(bridge, monkeypatch):
    sent = answer_with(bridge, monkeypatch, requests.ConnectionError(), 503, 401, 201)
    bridge.handle_message(make_message(b'{"temperature": 30}'))
    assert len(sent) == 4
    assert bridge.acknowledged == [7]


def test_refused_reading_is_not_sent_again(bridge, monkeypatch):
    sent = answer_with(bridge, monkeypatch, 422)
    bridge.handle_message(make_message(b'{"temperature": 999}'))
    assert len(sent) == 1
    assert bridge.acknowledged == [7]


@pytest.mark.parametrize("payload", [b"not json", b"[1, 2]", b"\xff\xfe"])
def test_bad_message_is_skipped(bridge, monkeypatch, payload):
    sent = answer_with(bridge, monkeypatch)
    bridge.handle_message(make_message(payload))
    assert sent == []
    assert bridge.acknowledged == [7]

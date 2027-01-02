/*
 * ESP32 weather station with a DHT22.
 *
 * Every minute:
 *   1. Make sure Wi-Fi and the MQTT broker are connected
 *   2. Read temperature and humidity
 *   3. Send them to  weather/<DEVICE_ID>/readings  as JSON, for example
 *      {"recorded_at":"2027-01-01T06:40:00Z","temperature":29.8,"humidity":72.0}
 *
 * Place the DHT22 outdoors, in the shade and protected from rain. Indoor readings mislead the model.
 *
 * To add a sensor later: read it in sendReading() and add "pressure" (hPa) or "rainfall" (mm since
 * the previous reading) to the JSON. The backend already accepts both.
 */
#include <Arduino.h>
#include <ArduinoJson.h>
#include <DHT.h>
#include <MQTT.h>
#include <WiFi.h>
#include <time.h>

#include "config.h"

const char* TOPIC = "weather/" DEVICE_ID "/readings";
const unsigned long WIFI_TIMEOUT_MS = 20000;
const unsigned long NTP_TIMEOUT_MS = 10000;
const time_t OLDEST_VALID_TIME = 1735689600;  // 2025-01-01: before this, the clock was never set

DHT dht(DHT_PIN, DHT22);
WiFiClient network;
MQTTClient mqtt(256);

unsigned long lastReadingAt = 0;
bool isFirstReading = true;

// ---------------------------------------------------------
// Connections
// ---------------------------------------------------------
bool connectWifi() {
  if (WiFi.status() == WL_CONNECTED) return true;

  Serial.print("Connecting to Wi-Fi");
  WiFi.disconnect();
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  const unsigned long startedAt = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - startedAt < WIFI_TIMEOUT_MS) {
    delay(500);
    Serial.print(".");
  }

  const bool connected = WiFi.status() == WL_CONNECTED;
  Serial.println(connected ? " connected" : " failed, will try again");
  return connected;
}

bool clockIsSet() { return time(nullptr) > OLDEST_VALID_TIME; }

// The ESP32 does not know the time after a restart, so it asks the internet (NTP). Time is in UTC.
bool syncClock() {
  if (clockIsSet()) return true;

  configTime(0, 0, "pool.ntp.org", "time.google.com");
  const unsigned long startedAt = millis();
  while (!clockIsSet() && millis() - startedAt < NTP_TIMEOUT_MS) delay(200);

  if (!clockIsSet()) Serial.println("Could not get the time, will try again");
  return clockIsSet();
}

bool connectMqtt() {
  if (mqtt.connected()) return true;

  if (mqtt.connect(DEVICE_ID, MQTT_USER, MQTT_PASSWORD)) {
    Serial.println("Connected to the MQTT broker");
    return true;
  }
  Serial.printf("MQTT failed (error %d, answer %d)\n", mqtt.lastError(), mqtt.returnCode());
  return false;
}

bool connectAll() { return connectWifi() && syncClock() && connectMqtt(); }

// ---------------------------------------------------------
// Readings
// ---------------------------------------------------------
String currentTimeUtc() {
  const time_t now = time(nullptr);
  struct tm utc;
  gmtime_r(&now, &utc);

  char text[21];
  strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &utc);
  return String(text);
}

void sendReading() {
  // 1. Read the sensor
  const float temperature = dht.readTemperature();
  const float humidity = dht.readHumidity();
  if (isnan(temperature) || isnan(humidity)) {
    Serial.println("The DHT22 gave no value, check the wiring");
    return;
  }

  // 2. Make the JSON message
  JsonDocument reading;
  reading["recorded_at"] = currentTimeUtc();
  reading["temperature"] = serialized(String(temperature, 1));
  reading["humidity"] = serialized(String(humidity, 1));

  String message;
  serializeJson(reading, message);

  // 3. Send it with QoS 1: the broker confirms that it arrived
  const bool sent = mqtt.publish(TOPIC, message, false, 1);
  Serial.printf("%s %s\n", sent ? "Sent" : "Could not send", message.c_str());
}

// ---------------------------------------------------------
// Program
// ---------------------------------------------------------
void setup() {
  Serial.begin(115200);
  dht.begin();
  WiFi.mode(WIFI_STA);
  mqtt.begin(MQTT_HOST, MQTT_PORT, network);
  delay(2000);  // the DHT22 needs 2 seconds after power on
}

void loop() {
  mqtt.loop();  // keeps the MQTT connection alive

  const bool isTime = isFirstReading || millis() - lastReadingAt >= READING_INTERVAL_MS;
  if (isTime) {
    lastReadingAt = millis();
    isFirstReading = false;
    if (connectAll()) sendReading();
  }

  delay(10);
}

// Copy this file to config.h and fill in your own values.
// config.h is ignored by git, so your passwords stay on your computer.
#pragma once

// Wi-Fi (the ESP32 only supports 2.4 GHz)
#define WIFI_SSID "your-wifi-name"
#define WIFI_PASSWORD "your-wifi-password"

// MQTT broker: the IP address of the computer that runs docker compose (find it with: hostname -I)
#define MQTT_HOST "192.168.1.10"
#define MQTT_PORT 1883
#define MQTT_USER "weather-device"
#define MQTT_PASSWORD "same as MQTT_DEVICE_PASSWORD in .env"

// This name must also be in DEVICE_CITIES in .env
#define DEVICE_ID "esp32-jakarta-01"

// Sensor: the data pin of the DHT22
#define DHT_PIN 4

// Time between two readings
#define READING_INTERVAL_MS 60000

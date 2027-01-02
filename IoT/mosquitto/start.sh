#!/bin/sh
# Writes the password file from the values in .env, then starts the broker.
set -eu

passwords=/mosquitto/data/passwords
rm -f "$passwords"
touch "$passwords"
chmod 600 "$passwords"
mosquitto_passwd -b "$passwords" weather-device "$MQTT_DEVICE_PASSWORD"
mosquitto_passwd -b "$passwords" weather-bridge "$MQTT_BRIDGE_PASSWORD"
chown -R mosquitto:mosquitto /mosquitto/data

exec mosquitto -c /mosquitto/config/mosquitto.conf

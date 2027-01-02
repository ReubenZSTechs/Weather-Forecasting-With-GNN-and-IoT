# Rain Forecasting with a Graph Neural Network and IoT

Forecasts the rain of the next 48 hours, hour by hour, for 25 Indonesian cities. Every city is a node in a graph, so the model can learn how rain travels from one city to another. An ESP32 in Jakarta adds its own measurements.

## How it works

```mermaid
flowchart LR
    ESP32[ESP32 + DHT22] -- MQTT --> Broker[Mosquitto]
    Broker -- MQTT --> Bridge[mqtt_to_api.py]
    Bridge -- REST --> API[FastAPI backend]
    Meteo[Open-Meteo live weather] --> API
    API <--> DB[(PostgreSQL)]
    API <--> GNN[Rain GNN]
    API -- REST --> Dashboard[Dashboard, coming later]
```

1. The ESP32 sends temperature and humidity every minute over MQTT.
2. The bridge passes every message to the REST API, which saves it in PostgreSQL.
3. Every hour, the backend asks Open-Meteo for the last 48 hours of all cities. For Jakarta, the hourly average of our own sensor replaces Open-Meteo's temperature and humidity.
4. The GNN predicts the next 48 hours, and the forecast is saved for the dashboard.

The sensor cannot feed the model alone: the model needs many weather variables for every city.

## The graph

```mermaid
flowchart LR
    W["Last 48 hours<br>25 cities x weather variables"] --> G["GRU<br>one summary per city"]
    G --> A["Graph attention<br>messages between the cities"]
    E["Edges<br>closeness, wind, closeness x wind"] --> A
    G --> M["MLP"]
    A --> M
    C["Hour ahead + calendar"] --> M
    M --> O["4 rain classes<br>for each city and hour 1-48"]
```

- **Nodes:** the 25 cities. Each node carries its last 48 hours of weather.
- **Edges:** every city is connected to every other city, in both directions: 25 x 24 = 600 edges. A city has no edge to itself, because its own summary goes straight to the MLP.
- **Edge features:** closeness (`exp(-distance / 300 km)`), the 100 m wind from the sender towards the receiver, and both multiplied. Closeness never changes, the wind changes every hour.
- **Edge weights:** the attention, calculated again for every forecast. A city can also listen to "nobody", so the model is free to ignore useless neighbours.

So the connections are fixed, but their strength is learned. `graph_report` draws all of this.

![Map of the graph](results/figures/graph/city_map.png)

## Folders

| Folder | Content |
|---|---|
| `ml/src/config.py` | All settings of the model and the data |
| `ml/src/util/` | Download the history, fetch live weather, build the graph |
| `ml/src/models/` | The GNN, and saving/loading it |
| `ml/src/training/` | Tune, train, test and the metrics |
| `ml/src/analysis/` | Reports about the data, the graph and the links between cities |
| `ml/src/plots/` | All charts, one file per phase |
| `ml/src/inference/predictor.py` | Live forecast with a trained model |
| `backend/app/api/v1/` | The REST endpoints |
| `backend/app/services/` | The work behind the endpoints |
| `backend/app/db/`, `schemas/` | Database tables, and the format of requests and answers |
| `backend/app/jobs/` | The hourly forecast |
| `IoT/firmware/` | ESP32 program (PlatformIO) |
| `IoT/injest/` | Bridge from MQTT to the REST API |
| `IoT/mosquitto/`, `IoT/simulator/` | Broker settings, and a pretend ESP32 for testing |
| `results/nasa/` | The earlier model, trained on NASA data |

## Start the backend

You need Docker, and a trained model in `results/` (`gnn_seed42.pt`, where 42 is `SEED` in `ml/src/config.py`).

1. Copy `.env.example` to `.env` and replace every `change-me`.
2. Start everything:

   ```bash
   docker compose up --build -d
   ```

3. Open http://localhost:8000/docs to try the API. The first forecast is ready after a few seconds.

To try it without an ESP32, send invented readings:

```bash
python IoT/simulator/simulate_device.py --backfill-hours 3
```

## API

All addresses start with `/api/v1`. All times are in UTC (WIB is UTC+7).

| Endpoint | Answer |
|---|---|
| `GET /health` | Is the backend working, and when was the last forecast? |
| `GET /cities` | Names and coordinates, for the map |
| `GET /forecasts` | All cities: highest rain chance within 12, 24 and 48 hours |
| `GET /forecasts/{city}?hours=48` | One city, hour by hour |
| `POST /forecasts/refresh` | Make a new forecast now (needs the API key) |
| `GET /sensors/latest` | Newest sensor reading |
| `GET /sensors/readings?hours=24` | Sensor history |
| `POST /sensors/readings` | Save a reading (needs the API key) |

The API key goes in the `X-API-Key` header. Never put it in the frontend, because every visitor could read it there.

- `rain_class` is the most likely class. It is often `no_rain`, even on days with a real chance of rain.
- `rain_warning` is true when the rain chance is above a cut-off chosen on validation data. Use this one for alerts.
- `is_stale` is true when the newest forecast is more than 2 hours old.

## Set up the ESP32

Wiring of the DHT22: VCC to 3V3, GND to GND, DATA to GPIO 4. A bare sensor without a circuit board also needs a 10 kΩ resistor between DATA and 3V3.

1. In `IoT/firmware/include/`, copy `config.example.h` to `config.h` and fill it in.
2. Connect the ESP32, then run this in `IoT/firmware/`:

   ```bash
   pio run --target upload
   ```

Place the sensor **outdoors, in the shade and protected from rain**. An air-conditioned room looks like very strange weather to the model.

**Adding a sensor later:** send `pressure` (hPa) or `rainfall` (mm since the previous reading) from the ESP32. The backend already saves both. To let the model use one, enable its line in `SENSOR_VARIABLES` in `backend/app/core/config.py`. Compare it with Open-Meteo for a few days first, because a constant difference misleads the model.

## Train the model

Run everything from the project folder.

| Step | Command |
|---|---|
| 1. Download the history (ERA5) | `python -m ml.src.util.download` |
| 2. Find good hyperparameters | `python -m ml.src.training.gnn_tune --trials 60` |
| 3. Train | `python -m ml.src.training.gnn_train --params results/best_params.json` |
| 4. Train without the graph, to compare | `python -m ml.src.training.gnn_train --params results/best_params.json --no-graph` |
| 5. Test | `python -m ml.src.training.gnn_test` |
| 6. Look at the data | `python -m ml.src.analysis.data_report` |
| 7. Look at the graph and how the model uses it | `python -m ml.src.analysis.graph_report` |
| 8. Live forecast in the terminal | `python -m ml.src.inference.predictor` |

Every step prints its settings and results, and saves its charts in `results/figures/`:

| Folder | Charts |
|---|---|
| `data/` | Rain classes per city, rain per month and hour, distribution and correlation of the variables, cities with rain at the same time |
| `graph/` | Map, edge features, distance and neighbour distributions, attention, influence of each city and variable |
| `tuning/` | Search progress, every hyperparameter against the score, correlation heatmap |
| `<run>/training/` | Learning curve, learning rate, gradient size, overfitting gap |
| `<run>/test_<city>/` | Skill per hour and per city, confusion matrix, warnings, precision-recall, calibration, two example weeks |

The saved search used seed 0. To draw its charts again, or to add trials to it, run `gnn_tune --trials 60 --seed 0`. To start a new search with another seed or other data, rename `results/tuning.csv` first.

The download covers 1976 to 2026 with 15 variables (`FIRST_YEAR`, `LAST_DAY` and `OPEN_METEO_VARIABLES` in `ml/src/config.py`). Open-Meteo allows about 10,000 free calls per day, so the full download takes about 4 to 5 days. The script waits when the limit is reached, and continues where it stopped when you start it again. Train again after the download: a model only knows the variables it was trained with.

Before you add another variable, compare its ERA5 values with the live values for every city. For example, soil moisture is always 0 in Ambon in ERA5, but not in the live data.

Run the automatic tests with `python -m pytest`. They need no internet, Docker or trained model, only `httpx` and `paho-mqtt` next to the normal packages.

## Results

Rain skill compares the model with the usual rain chance for that month and hour: 0 = no better, 1 = perfect. These results are from the model with 10 variables, trained on ERA5 from 2010 to 2021 and tested on 2024 to 2026.

| Hours ahead | Jakarta, with graph | Jakarta, no graph | All cities, with graph | All cities, no graph |
|---|---|---|---|---|
| 1-3 | **0.308** | 0.287 | **0.304** | 0.296 |
| 4-12 | **0.123** | 0.090 | **0.132** | 0.109 |
| 13-24 | **0.066** | 0.042 | **0.088** | 0.065 |
| 25-48 | **0.022** | 0.016 | **0.048** | 0.033 |

- The forecast is useful for the first hours and only slightly better than the usual rain chance after one day.
- The graph helps at every range, but these are single runs (seed 42). Train with more seeds before drawing a strong conclusion.
- The rain chances are honest: when the model says 60-70%, it rains 65% of the time.
- Heavy rain is the weak point. For Jakarta, 1-3 hours ahead, the warnings catch 70% of all rain but only 18% of the heavy rain.

![Rain skill per hour ahead](results/figures/gnn_seed42/test_Jakarta/skill_by_hour.png)

**Live data.** Real use is harder than the test, because the live weather comes from another weather model than ERA5. Rain skill on 413 forecasts from December 2025 to February 2026, with live inputs and live rain:

| Hours ahead | Jakarta | All cities | Earlier NASA model, Jakarta | Earlier NASA model, all cities |
|---|---|---|---|---|
| 1-3 | 0.168 | 0.223 | -0.24 | -0.09 |
| 4-12 | 0.078 | 0.103 | | |
| 13-24 | 0.034 | 0.065 | | |
| 25-48 | 0.004 | 0.042 | | |

The NASA model scored higher on its own NASA test (0.62 for Jakarta, 1-3 hours), but worse than the usual rain chance on live data. That is why the project now trains on ERA5.

**More history helps.** The same model, trained on fewer years (average of 2 seeds, same test period):

| Training years | F1 | Skill 1-3 h | Skill 4-12 h | Skill 13-24 h | Skill 25-48 h |
|---|---|---|---|---|---|
| 3 (2019-2021) | 0.277 | 0.275 | 0.097 | 0.056 | 0.025 |
| 6 (2016-2021) | 0.286 | 0.285 | 0.110 | 0.068 | 0.032 |
| 12 (2010-2021) | 0.295 | 0.301 | 0.128 | 0.085 | 0.048 |

## Limitations

- This is a student project. For official warnings, use BMKG.
- MQTT is not encrypted here, so use it only inside your own network.
- The live weather is Open-Meteo's best estimate for a grid cell, not a measurement in the city.

## Data credits

Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0), containing modified Copernicus Climate Change Service information (ERA5). The earlier model used data from the NASA POWER project.

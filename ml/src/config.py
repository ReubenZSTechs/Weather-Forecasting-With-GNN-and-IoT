"""All settings of the project in one dictionary. Every script imports CONFIG from here."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

CONFIG = {
    # ---------- Cities: name -> (latitude, longitude). Every city is one node of the graph ----------
    "CITIES": {
        "Jakarta": (-6.20, 106.85),
        "Karawaci": (-6.22, 106.61),
        "Bogor": (-6.60, 106.80),
        "Serang": (-6.12, 106.15),
        "Karawang": (-6.32, 107.34),
        "Sukabumi": (-6.92, 106.93),
        "Bandung": (-6.91, 107.61),
        "Cirebon": (-6.73, 108.55),
        "Bandar Lampung": (-5.45, 105.26),
        "Palembang": (-2.99, 104.76),
        "Pangkal Pinang": (-2.13, 106.11),
        "Tanjung Pandan": (-2.74, 107.63),
        "Bengkulu": (-3.80, 102.27),
        "Semarang": (-6.97, 110.42),
        "Yogyakarta": (-7.80, 110.37),
        "Surabaya": (-7.26, 112.75),
        "Denpasar": (-8.65, 115.22),
        "Pontianak": (-0.03, 109.33),
        "Banjarmasin": (-3.32, 114.59),
        "Padang": (-0.95, 100.35),
        "Medan": (3.59, 98.67),
        "Makassar": (-5.15, 119.43),
        "Manado": (1.47, 124.84),
        "Ambon": (-3.70, 128.18),
        "Jayapura": (-2.53, 140.72),
    },
    "TARGET_CITY": "Jakarta",

    # ---------- Files ----------
    # The live API is also Open-Meteo, so training on "open-meteo" keeps training and live data alike.
    "DATA_SOURCE": "open-meteo",                 # "open-meteo" or "nasa"
    "CITY_DIR": PROJECT_DIR / "data" / "cities",  # one folder per source, one parquet per city
    "CACHE_DIR": PROJECT_DIR / "data" / "cache",  # one folder per source, one parquet per city and year
    "RESULT_DIR": PROJECT_DIR / "results",
    "FIGURE_DIR": PROJECT_DIR / "results" / "figures",   # every chart, one folder per phase

    # ---------- Rain classes (mm in one hour) ----------
    # < 0.5 no rain | 0.5-2.5 low (gerimis / hujan ringan) | 2.5-5 medium | >= 5 high (lebat)
    "RAIN_EDGES_MM": (0.5, 2.5, 5.0),
    "CLASS_NAMES": ("no_rain", "low", "medium", "high"),
    "RAIN_LEVELS": {"any rain": 1, "medium or high": 2, "high": 3},  # level name -> lowest class it includes

    # ---------- Forecasting ----------
    "LOOKBACK": 48,                                          # hours of history the model reads
    "MAX_HORIZON": 48,                                       # the model predicts every hour 1..48
    "MAX_GAP_HOURS": 3,                                      # longer gaps in the weather data are not filled
    "FRONTEND_HORIZONS": (12, 24, 48),
    "HOUR_BUCKETS": ((1, 3), (4, 12), (13, 24), (25, 48)),   # results are reported per group of lead hours

    # ---------- History to download (ERA5) ----------
    "FIRST_YEAR": 1976,
    "LAST_DAY": "2026-12-31",                                # fixed, so that every city ends on the same day

    # ---------- Chronological split (UTC) ----------
    "TRAIN_END": "2022-01-01",
    "VAL_END": "2024-01-01",
    "EVAL_STEP": 8,                                          # val/test: use one forecast every 8 hours

    # ---------- Training defaults ----------
    "SEED": 42,
    "BATCH_SIZE": 64,
    "DEFAULT_SAMPLES": 12000,                               # forecasts per epoch
    "DEFAULT_LR": 1e-3,
    "DEFAULT_WEIGHT_DECAY": 1e-3,
    "DEFAULT_MAX_EPOCHS": 20,
    "DEFAULT_PATIENCE": 4,
    "DEFAULT_WARMUP_FRACTION": 0.0,
    "DEFAULT_GRAD_CLIP": 1.0,

    # ---------- Open-Meteo ----------
    "OPEN_METEO_ARCHIVE_URL": "https://archive-api.open-meteo.com/v1/archive",
    "OPEN_METEO_LIVE_URL": "https://api.open-meteo.com/v1/forecast",
    # The last five were chosen because ERA5 and the live data agree on them. Left out on purpose:
    # soil moisture (always 0 in Ambon, which is sea in ERA5), low clouds and dew point (live data differs
    # too much), and CAPE (not in the ERA5 archive). Every 10 variables cost one more call of the daily limit.
    "OPEN_METEO_VARIABLES": [
        "precipitation", "temperature_2m", "relative_humidity_2m", "surface_pressure",
        "cloud_cover", "shortwave_radiation", "wind_speed_10m", "wind_direction_10m",
        "wind_speed_100m", "wind_direction_100m",
        "total_column_integrated_water_vapour", "boundary_layer_height", "wind_gusts_10m",
        "cloud_cover_mid", "cloud_cover_high",
    ],

    # ---------- NASA POWER: NASA name -> the name used everywhere else in this project ----------
    "NASA_URL": "https://power.larc.nasa.gov/api/temporal/hourly/point",
    "NASA_VARIABLES": {
        "PRECTOTCORR": "precipitation",
        "T2M": "temperature_2m",
        "RH2M": "relative_humidity_2m",
        "PS": "surface_pressure",
        "CLOUD_AMT": "cloud_cover",
        "ALLSKY_SFC_SW_DWN": "shortwave_radiation",
        "WS10M": "wind_speed_10m",
        "WD10M": "wind_direction_10m",
        "WS50M": "wind_speed_50m",
        "WD50M": "wind_direction_50m",
    },
}

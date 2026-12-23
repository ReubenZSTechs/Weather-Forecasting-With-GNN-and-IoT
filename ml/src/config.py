"""Shared settings for the rain GNN. Every script imports from here."""
from pathlib import Path

# Cities name and coordinate (lat, lon) --> Graph nodes
CITIES = {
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
}
TARGET_CITY = "Jakarta"

# Filepaths
DATA_DIR = Path("data")
CITY_DIR = DATA_DIR / "cities"          # one parquet per city
RESULTS_DIR = Path("results")

# Rain classes (mm in one hour)
#   < 0.5 no rain | 0.5-2.5 low (gerimis / hujan ringan) | 2.5-5 medium | >= 5 high (lebat)
RAIN_EDGES_MM = (0.5, 2.5, 5.0)
CLASS_NAMES = ("no_rain", "low", "medium", "high")

# Forecasting
LOOKBACK = 48 # hours of history the model reads
MAX_HORIZON = 48 # predicts every hour 1..48
FRONTEND_HORIZONS = (12, 24, 48)

# Chronological split (UTC)
TRAIN_END = "2022-01-01"
VAL_END = "2024-01-01"

# Datas
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_VARS = [  # keep this at 10 or fewer: more variables cost extra quota
    "precipitation", "temperature_2m", "relative_humidity_2m", "surface_pressure",
    "cloud_cover", "shortwave_radiation", "wind_speed_10m", "wind_direction_10m", 
    "wind_speed_100m", "wind_direction_100m",
]

NASA_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
NASA_VARS = {  # NASA name -> the name used everywhere else in this project
    "PRECTOTCORR": "precipitation", "T2M": "temperature_2m",
    "RH2M": "relative_humidity_2m",
    "PS": "surface_pressure", "CLOUD_AMT": "cloud_cover",
    "ALLSKY_SFC_SW_DWN": "shortwave_radiation",
    "WS10M": "wind_speed_10m", "WD10M": "wind_direction_10m",
    "WS50M": "wind_speed_50m", "WD50M": "wind_direction_50m",
}
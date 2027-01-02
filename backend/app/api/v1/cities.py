"""The cities of the graph, for the map on the dashboard."""
from fastapi import APIRouter

from backend.app.api.v1.dependencies import PredictorDep, SettingsDep
from backend.app.schemas.city import City
from ml.src.config import CONFIG

router = APIRouter(prefix="/cities", tags=["cities"])


@router.get("", response_model=list[City])
def read_cities(predictor: PredictorDep, settings: SettingsDep):
    cities = []
    for name in predictor.city_names:
        latitude, longitude = CONFIG["CITIES"][name]
        cities.append({
            "name": name,
            "latitude": latitude,
            "longitude": longitude,
            "has_sensor": name in settings.DEVICE_CITIES.values(),
        })
    return cities

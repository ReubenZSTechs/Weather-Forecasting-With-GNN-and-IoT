"""Readings of the IoT devices. IoT/injest/mqtt_to_api.py sends them to this API."""
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from backend.app.api.v1.dependencies import SessionDep, SettingsDep
from backend.app.core.security import require_api_key
from backend.app.schemas.sensor import SensorReadingCreate, SensorReadingResponse
from backend.app.services.sensor_service import get_latest_reading, get_readings, save_reading

router = APIRouter(prefix="/sensors", tags=["sensors"])

DEFAULT_DEVICE = "esp32-jakarta-01"


@router.post("/readings", response_model=SensorReadingResponse, status_code=status.HTTP_201_CREATED,
             dependencies=[Depends(require_api_key)])
def create_reading(reading: SensorReadingCreate, response: Response, session: SessionDep, settings: SettingsDep):
    """Save one reading. Answers 201 for a new reading and 200 for one that was already saved."""
    city = settings.DEVICE_CITIES.get(reading.device_id)
    if city is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND,
                            detail=f"Unknown device '{reading.device_id}'. Add it to DEVICE_CITIES")

    row, is_new = save_reading(session, reading, city=city)
    if not is_new:
        response.status_code = status.HTTP_200_OK
    return row


@router.get("/readings", response_model=list[SensorReadingResponse])
def read_readings(session: SessionDep, device_id: str | None = None,
                  hours: int = Query(default=24, ge=1, le=24 * 7),
                  limit: int = Query(default=1500, ge=1, le=10_000)):
    """Readings of the last hours, newest first."""
    return get_readings(session, hours=hours, limit=limit, device_id=device_id)


@router.get("/latest", response_model=SensorReadingResponse)
def read_latest_reading(session: SessionDep, device_id: str = DEFAULT_DEVICE):
    """The newest reading of one device."""
    reading = get_latest_reading(session, device_id)
    if reading is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"No readings from '{device_id}' yet")
    return reading

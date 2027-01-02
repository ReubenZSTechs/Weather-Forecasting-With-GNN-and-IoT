"""The rain forecasts."""
from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.app.api.v1.dependencies import CityDep, PredictorDep, SessionDep, SettingsDep
from backend.app.core.security import require_api_key
from backend.app.schemas.forecast import CityForecast, CityForecastSummary, RefreshResult
from backend.app.services.forecast_service import (
    describe_forecast,
    get_latest_forecast,
    get_latest_forecasts,
    run_forecast,
    summarise_periods,
)
from ml.src.config import CONFIG
from ml.src.inference.predictor import PredictionError
from ml.src.util.download import DownloadError

router = APIRouter(prefix="/forecasts", tags=["forecasts"])

NO_FORECAST_YET = HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="No forecast yet, try again in a minute")


@router.get("", response_model=list[CityForecastSummary])
def read_all_forecasts(session: SessionDep, settings: SettingsDep):
    """Short summary of every city: the highest rain chance within 12, 24 and 48 hours."""
    forecasts = get_latest_forecasts(session)
    if not forecasts:
        raise NO_FORECAST_YET

    return [
        {**describe_forecast(row, settings.STALE_AFTER_HOURS), "periods": summarise_periods(row.hours)}
        for row in forecasts
    ]


@router.get("/{city}", response_model=CityForecast)
def read_city_forecast(city: CityDep, session: SessionDep, settings: SettingsDep,
                       hours: int = Query(default=CONFIG["MAX_HORIZON"], ge=1, le=CONFIG["MAX_HORIZON"])):
    """Hourly forecast of one city."""
    forecast = get_latest_forecast(session, city)
    if forecast is None:
        raise NO_FORECAST_YET

    return {**describe_forecast(forecast, settings.STALE_AFTER_HOURS), "hours": forecast.hours[:hours]}


@router.post("/refresh", response_model=RefreshResult, dependencies=[Depends(require_api_key)])
def refresh_forecasts(session: SessionDep, predictor: PredictorDep, settings: SettingsDep):
    """Run the GNN now instead of waiting for the next hour."""
    try:
        issued_at = run_forecast(session, predictor, settings)
    except (DownloadError, PredictionError) as error:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error))

    return {"issued_at": issued_at, "cities": len(predictor.city_names)}

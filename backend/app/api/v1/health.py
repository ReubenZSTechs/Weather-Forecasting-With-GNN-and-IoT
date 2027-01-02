"""Is the backend working?"""
from fastapi import APIRouter, HTTPException, status
from sqlalchemy.exc import SQLAlchemyError

from backend.app.api.v1.dependencies import PredictorDep, SessionDep
from backend.app.schemas.city import Health
from backend.app.services.forecast_service import get_last_forecast_time

router = APIRouter(prefix="/health", tags=["health"])


@router.get("", response_model=Health)
def read_health(session: SessionDep, predictor: PredictorDep):
    try:
        last_forecast_at = get_last_forecast_time(session)
    except SQLAlchemyError:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="The database is not reachable")

    return {
        "status": "ok",
        "database": "ok",
        "model_name": predictor.model_name,
        "last_forecast_at": last_forecast_at,
    }

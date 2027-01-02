"""Shared building blocks of the endpoints."""
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.db.database import get_session
from ml.src.inference.predictor import RainPredictor


def get_predictor(request: Request) -> RainPredictor:
    """The model is loaded once when the backend starts (see main.py)."""
    return request.app.state.predictor


SessionDep = Annotated[Session, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
PredictorDep = Annotated[RainPredictor, Depends(get_predictor)]


def get_known_city(city: str, predictor: PredictorDep) -> str:
    """Accepts any capitalisation, for example 'bandar lampung'."""
    for name in predictor.city_names:
        if name.lower() == city.lower():
            return name
    raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"Unknown city '{city}'. See /api/v1/cities")


CityDep = Annotated[str, Depends(get_known_city)]

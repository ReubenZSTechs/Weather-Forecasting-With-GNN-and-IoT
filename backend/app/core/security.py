"""Protects the endpoints that change something."""
import secrets

from fastapi import Depends, HTTPException, status
from fastapi.security import APIKeyHeader

from backend.app.core.config import Settings, get_settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(api_key: str | None = Depends(api_key_header), settings: Settings = Depends(get_settings)):
    """Refuse the request unless it has the right X-API-Key header."""
    # compare_digest takes equally long for every wrong key, so the key cannot be guessed by timing
    if api_key is None or not secrets.compare_digest(api_key.encode(), settings.API_KEY.encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Missing or wrong X-API-Key header")

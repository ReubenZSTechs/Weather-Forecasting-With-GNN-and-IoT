"""Makes a new forecast when the backend starts and then once every hour."""
import logging
from datetime import datetime

from apscheduler.schedulers.background import BackgroundScheduler

from backend.app.core.config import Settings
from backend.app.db.database import open_session
from backend.app.services.forecast_service import run_forecast
from ml.src.inference.predictor import RainPredictor

logger = logging.getLogger("uvicorn.error")      # show our messages between the server's messages


def refresh_forecast(predictor: RainPredictor, settings: Settings):
    """One forecast. A problem is logged, and the next hour simply tries again."""
    try:
        with open_session() as session:
            issued_at = run_forecast(session, predictor, settings)
    except Exception:
        logger.exception("Could not refresh the forecast")
    else:
        logger.info(f"New forecast saved for {issued_at:%Y-%m-%d %H:%M} UTC")


def start_scheduler(predictor: RainPredictor, settings: Settings) -> BackgroundScheduler:
    scheduler = BackgroundScheduler(timezone="UTC")
    scheduler.add_job(
        refresh_forecast,
        trigger="cron",
        minute=settings.REFRESH_MINUTE,
        args=[predictor, settings],
        next_run_time=datetime.now().astimezone(),     # also run once right now
        max_instances=1,
        misfire_grace_time=600,
    )
    scheduler.start()
    return scheduler

"""Every time in the backend is in UTC. The frontend converts it to local time."""
from datetime import UTC, datetime
from typing import Annotated

from pydantic import AfterValidator


def to_utc(time: datetime) -> datetime:
    """A time without a timezone is read as UTC."""
    if time.tzinfo is None:
        return time.replace(tzinfo=UTC)
    return time.astimezone(UTC)


UtcDatetime = Annotated[datetime, AfterValidator(to_utc)]

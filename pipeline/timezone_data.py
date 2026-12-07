"""Use system IANA data when available and bundle the benchmark's default zone."""
from datetime import timezone
from importlib.resources import files
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def load_timezone(name):
    if name == "UTC":
        return timezone.utc
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        if name != "Asia/Shanghai":
            raise ZoneInfoNotFoundError(
                f"Time zone {name!r} is unavailable. Install IANA tzdata or select Asia/Shanghai or UTC."
            ) from None
        resource = files("pipeline").joinpath("tzdata").joinpath("Asia-Shanghai.tzif")
        with resource.open("rb") as stream:
            return ZoneInfo.from_file(stream, key=name)

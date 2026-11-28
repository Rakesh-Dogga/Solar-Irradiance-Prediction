
import numpy as np
import pandas as pd
from datetime import time
from math import isfinite


FEATURES = [
    "Temperature",
    "Pressure",
    "Humidity",
    "Speed",
    "WindDirection_sin",
    "WindDirection_cos",
    "TimeOfDay_sin",
    "TimeOfDay_cos",
    "DaylightPosition",
]


def _minutes_after_midnight(value, field_name):
    """Parse an HH:MM or HH:MM:SS clock value."""
    try:
        parsed_time = time.fromisoformat(str(value).strip())

        if parsed_time.tzinfo is not None:
            raise ValueError

        return (
            parsed_time.hour * 60
            + parsed_time.minute
            + parsed_time.second / 60.0
            + parsed_time.microsecond / 60_000_000
        )

    except (ValueError, TypeError):
        raise ValueError(
            f"{field_name} must be a valid local clock time "
            "in HH:MM or HH:MM:SS format."
        ) from None


def validate_pressure(pressure):
    """Return a finite, positive pressure as a float."""
    message = "Pressure must be greater than 0 inHg."
    if isinstance(pressure, bool):
        raise ValueError(message)
    try:
        pressure = float(pressure)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(message) from None
    if not isfinite(pressure) or pressure <= 0:
        raise ValueError(message)
    return pressure


def create_features(
    temperature,
    pressure,
    humidity,
    speed,
    wind_direction,
    local_time,
    sunrise_time,
    sunset_time,
):
    """
    Create the nine model inputs from raw measurements.

    Clock values must use the same local time zone and convention
    as the training dataset.
    """
    pressure = validate_pressure(pressure)
    try:
        temperature = float(temperature)
        humidity = float(humidity)
        speed = float(speed)
        wind_direction = float(wind_direction)
    except (ValueError, TypeError):
        raise ValueError(
            "Weather measurements must be numeric."
        )

    numeric_values = [
        temperature,
        humidity,
        speed,
        wind_direction,
    ]

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            "Weather measurements must be finite numbers."
        )

    if speed < 0:
        raise ValueError("Wind speed cannot be negative.")

    if not 0 <= humidity <= 100:
        raise ValueError("Humidity must be between 0 and 100 percent.")

    if not 0 <= wind_direction <= 360:
        raise ValueError(
            "Wind direction must be between 0 and 360 degrees."
        )

    time_minutes = _minutes_after_midnight(
        local_time, "Local time"
    )
    sunrise_minutes = _minutes_after_midnight(
        sunrise_time, "Sunrise time"
    )
    sunset_minutes = _minutes_after_midnight(
        sunset_time, "Sunset time"
    )

    daylight_duration = sunset_minutes - sunrise_minutes

    if daylight_duration <= 0:
        raise ValueError(
            "Sunset must be later than sunrise on the same day."
        )

    angle = np.deg2rad(wind_direction)
    time_angle = 2 * np.pi * time_minutes / 1440.0

    is_daylight = (
        sunrise_minutes <= time_minutes <= sunset_minutes
    )

    daylight_position = (
        (time_minutes - sunrise_minutes) / daylight_duration
        if is_daylight
        else -1.0
    )

    features = {
        "Temperature": temperature,
        "Pressure": pressure,
        "Humidity": humidity,
        "Speed": speed,
        "WindDirection_sin": np.sin(angle),
        "WindDirection_cos": np.cos(angle),
        "TimeOfDay_sin": np.sin(time_angle),
        "TimeOfDay_cos": np.cos(time_angle),
        "DaylightPosition": daylight_position,
    }

    return pd.DataFrame(
        [[features[name] for name in FEATURES]],
        columns=FEATURES,
    )

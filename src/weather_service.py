import requests
import math

from src.feature_engineering import validate_pressure

WEATHER_API_URL = "https://api.open-meteo.com/v1/forecast"
HPA_PER_INHG = 33.8638866667

def get_current_weather(latitude, longitude):

    """
    Fetch current weather and today's sunrise/sunset
    for the supplied coordinates.    
    """

    try:
        latitude = float(latitude)
        longitude = float(longitude)
    except (TypeError, ValueError):
        raise ValueError("Coordinates must be numberic.") from None

    if not math.isfinite(latitude) or not -90 <= latitude <= 90:
        raise ValueError("Latitude must be between -90 and 90.")

    if not math.isfinite(longitude) or not -180 <= longitude <= 180:
        raise ValueError("Longitude must be between -180 and 180.")

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "surface_pressure,"
            "wind_speed_10m,"
            "wind_direction_10m"
        ),
        "daily": "sunrise,sunset",
        "timezone": "auto",
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "forecast_days": 1,
    }

    try:
        response = requests.get(
            WEATHER_API_URL,
            params=params,
            timeout=15,
        )

        response.raise_for_status()
        

    except requests.RequestException as exc:
        raise RuntimeError(
            "Unable to retrieve weather data. Please try again."
        ) from exc

    try:
        data = response.json()

    except ValueError as exc:
        raise RuntimeError(
            "The weather service returned an invalid response."
        ) from exc

    try:
        current = data["current"]
        daily = data["daily"]
        result = {
            "latitude": data["latitude"],
            "longitude": data["longitude"],
            "timezone": data["timezone"],
            "time": current["time"],
            "temperature_f": current["temperature_2m"],
            "humidity_percent": current["relative_humidity_2m"],
            "pressure_hpa": current["surface_pressure"],
            "wind_speed_mph": current["wind_speed_10m"],
            "wind_direction_degrees": current["wind_direction_10m"],
            "sunrise": daily["sunrise"][0],
            "sunset": daily["sunset"][0],
        }

    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("The weather service returned incomplete data.") from exc

    try:
        validate_pressure(result["pressure_hpa"])
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc

    required_fields = (
        "temperature_f",
        "humidity_percent",
        "wind_speed_mph",
        "wind_direction_degrees",
        "sunrise",
        "sunset",
        "time",
    )

    for field in required_fields:
        value = result[field]

        if value is None:
            raise RuntimeError(
                f"Weather value '{field}' is unavailable."
            )

    for field in required_fields[:4]:
        try:
            value = float(result[field])
        except (TypeError, ValueError):
            raise RuntimeError(
                f"Weather value '{field}' is not numeric."
            ) from None

        if not math.isfinite(value):
            raise RuntimeError(
                f"Weather value '{field}' is not finite."
            )
    return result


def convert_weather_for_model(weather):
    """
    Convert API weather data into the units and time formats
    expected by the solar prediction feature-engineering code.
    """
    try:
        pressure_hpa = float(weather["pressure_hpa"])

        model_inputs = {
            "temperature": float(weather["temperature_f"]),
            "humidity": float(weather["humidity_percent"]),
            "speed": float(weather["wind_speed_mph"]),
            "wind_direction": float(weather["wind_direction_degrees"]),
            "pressure": pressure_hpa / HPA_PER_INHG,
            "local_time": weather["time"].split("T")[-1][:5],
            "sunrise_time": weather["sunrise"].split("T")[-1][:5],
            "sunset_time": weather["sunset"].split("T")[-1][:5],
        }

    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Weather data is missing required fields or contains invalid values."
        ) from exc

    return model_inputs

    

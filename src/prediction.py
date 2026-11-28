
from functools import lru_cache
from math import isfinite
from pathlib import Path

import joblib

from src.weather_service import (
    HPA_PER_INHG,
    get_current_weather,
    convert_weather_for_model,
)
from src.feature_engineering import create_features, validate_pressure



PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"

REGRESSION_MODEL_PATH = MODEL_DIR / "nasa_power" / "portfolio_2024" / "hist_gradient_boosting.joblib"


@lru_cache(maxsize=1)
def load_model():
    """Load the trained solar radiation regression model."""

    if not REGRESSION_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Required NASA POWER regression model file not found: {REGRESSION_MODEL_PATH}"
        )

    return joblib.load(REGRESSION_MODEL_PATH)


def predict_solar_radiation(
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
    Predict numerical solar radiation in W/m².
    """

    features = create_features(
        temperature=temperature,
        pressure=pressure,
        humidity=humidity,
        speed=speed,
        wind_direction=wind_direction,
        local_time=local_time,
        sunrise_time=sunrise_time,
        sunset_time=sunset_time,
    )
    # Both routes supply application units. Convert the validated values once for the model.
    features["Temperature"] = (features["Temperature"] - 32) * (5 / 9)
    features["Pressure"] = features["Pressure"] * (HPA_PER_INHG / 10)
    validate_pressure(features.at[0, "Pressure"])
    features["Speed"] = features["Speed"] * 0.44704

    regression_model = load_model()

    radiation_prediction = float(
        regression_model.predict(features)[0]
    )
    if not isfinite(radiation_prediction):
        raise ArithmeticError("The regression model returned a non-finite irradiance prediction.")

    return {
        "radiation_w_m2": round(max(0.0, radiation_prediction), 2),
    }


def predict_from_location(latitude, longitude):
    """
    Fetch current weather and predict solar radiation
    using the trained regression model.
    """

    weather = get_current_weather(latitude, longitude)

    model_inputs = convert_weather_for_model(weather)

    prediction = predict_solar_radiation(
        temperature=model_inputs["temperature"],
        pressure=model_inputs["pressure"],
        humidity=model_inputs["humidity"],
        speed=model_inputs["speed"],
        wind_direction=model_inputs["wind_direction"],
        local_time=model_inputs["local_time"],
        sunrise_time=model_inputs["sunrise_time"],
        sunset_time=model_inputs["sunset_time"],
    )

    return {
        "latitude": weather["latitude"],
        "longitude": weather["longitude"],
        "timezone": weather["timezone"],
        "weather": weather,
        "model_inputs": model_inputs,
        "radiation_w_m2": prediction["radiation_w_m2"],
    }

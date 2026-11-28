
# import sys
# print("Python version:", sys.version)
from flask import Flask, jsonify, render_template, request

from src.prediction import (
    predict_from_location,
    predict_solar_radiation,
)
from src.weather_service import get_current_weather

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Please provide your location coordinates."
        }), 400

    try:
        latitude = float(data["latitude"])
        longitude = float(data["longitude"])

        result = predict_from_location(latitude, longitude)

        return jsonify(result), 200

    except KeyError:
        return jsonify({
            "error": "Latitude and Longitude are required."
        }), 400

    except (ValueError, TypeError):
        return jsonify({
            "error": "Latitude and Longitude must be valid numbers."
        }), 400

    except RuntimeError as error:
        return jsonify({"error": str(error)}), 502

    except Exception:
        app.logger.exception("Unexpected location prediction error")
        return jsonify({
            "error": "Prediction failed due to an internal error."
        }), 500


@app.route("/predict-manual", methods=["POST"])
def predict_manual():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Please provide valid weather parameters."
        }), 400

    required_fields = [
        "temperature",
        "pressure",
        "humidity",
        "speed",
        "wind_direction",
        "local_time",
        "sunrise_time",
        "sunset_time",
    ]

    try:
        missing_fields = [
            field for field in required_fields
            if field not in data
        ]

        if missing_fields:
            return jsonify({
                "error": "Missing required fields: "
                + ", ".join(missing_fields)
            }), 400

        prediction = predict_solar_radiation(
            temperature=data["temperature"],
            pressure=data["pressure"],
            humidity=data["humidity"],
            speed=data["speed"],
            wind_direction=data["wind_direction"],
            local_time=data["local_time"],
            sunrise_time=data["sunrise_time"],
            sunset_time=data["sunset_time"],
        )

        return jsonify(prediction), 200

    except (ValueError, TypeError) as error:
        return jsonify({"error": str(error)}), 400

    except Exception:
        app.logger.exception("Unexpected manual prediction error")
        return jsonify({
            "error": "Manual prediction failed due to an internal error."
        }), 500

@app.route("/get-location-weather", methods=["POST"])
def get_location_weather():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "Please provide your location coordinates."}), 400

    try:
        latitude = float(data["latitude"])
        longitude = float(data["longitude"])

        weather = get_current_weather(latitude, longitude)

        return jsonify({
            "latitude": weather["latitude"],
            "longitude": weather["longitude"],
            "timezone": weather["timezone"],
            "weather": weather,
        }), 200

    except KeyError:
        return jsonify({"error": "Latitude and Longitude are required."}), 400

    except (ValueError, TypeError):
        return jsonify({"error": "Latitude and Longitude must be valid numbers."}), 400

    except RuntimeError as error:
        return jsonify({"error": str(error)}), 502

    except Exception:
        app.logger.exception("Unexpected weather retrieval error")
        return jsonify({"error": "Unable to retrieve current weather."}), 500

    
if __name__ == "__main__":
    app.run(debug=True)

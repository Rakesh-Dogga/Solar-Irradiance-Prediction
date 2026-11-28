# Solar Irradiance Prediction

A Flask project that estimates solar irradiance in W/m² from local weather and time of day. It demonstrates how to prepare weather data, compare two regression models, and serve the selected model in a web application.

https://github.com/user-attachments/assets/3ff4e949-1d3c-4d14-86e0-0ffe47c3252e


## Project Demonstration
The above video demonstrates manual solar irradiance
prediction, automatic weather retrieval, and the
interactive prediction dashboard.




## What this web-app does

- Accepts manual weather inputs and optional, editable latitude, longitude, and IANA timezone fields. Browser geolocation can fill the location, weather, and time fields with current Open-Meteo data.
- Displays estimated irradiance, a category, and suggestions based on whether the supplied time falls within daylight.
- Explains global horizontal irradiance (GHI), compares the trained models, and includes an attributed solar resource map of India.

The dashboard uses HTML, CSS, and vanilla JavaScript. The backend uses Python, Flask, and Requests. pandas and NumPy handle model inputs, scikit-learn provides the regressors, and Joblib stores the trained models.

## How it works

The browser submits weather and local times to Flask. The backend validates the inputs, converts the form's units, and builds nine weather and time features. Flask loads and caches the Histogram Gradient Boosting model. The prediction is clipped at zero and returned as `radiation_w_m2` for the dashboard to display. Coordinates support weather retrieval. Coordinates and timezone provide context and are excluded from the model inputs.

| Path | Purpose |
| --- | --- |
| `app.py` and `src/` | Flask routes, weather retrieval, feature engineering, and model inference |
| `templates/` and `static/` | Dashboard, styles, JavaScript, font, and educational image |
| [`data/`](data/README.md) | Dataset source, preparation, and feature definitions |
| [`models/`](models/README.md) | Saved models, evaluation, and model selection |
| [`scripts/`](scripts/README.md) | Preparation and training commands and historical utilities |
| [`tests/`](tests/README.md) | Coverage notes for the locally maintained test suite |

## Run locally

Use Python 3.12, the version used to train the saved model. From the project root, run these commands in an activated virtual environment.

```sh
python -m pip install -r requirements.txt
python -m flask --app app run
```

Open `http://127.0.0.1:5000`. Manual entry works offline. Automatic weather retrieval needs internet access and browser location permission.

## Evaluation and limitations

The training dataset contains **50,000 NASA POWER records from 2024**, with 5,000 hourly records from each of ten cities. [Dataset details](data/README.md)

The selected model achieved **43.30 W/m² mean absolute error** on 10,000 held-out hours from the ten training cities. This evaluates performance on later hours at known locations. Generalization to new locations has not been established for this model. [Full model comparison](models/README.md)

Training uses gridded NASA POWER hourly data, with time features computed at each interval midpoint. Live weather comes from Open-Meteo at the provider's current timestamp. These are estimates for learning and demonstration, and the app does not directly measure irradiance or estimate a solar panel's electricity output.

## Data credit

The prepared dataset adapts hourly data from NASA Langley Research Center's Prediction Of Worldwide Energy Resources (POWER) project under CC BY 4.0. The adaptation validates and samples source rows and derives model features. [Source credits and license](data/nasa_power/ATTRIBUTION.md)

Live weather comes from Open-Meteo. The India map is © 2019 The World Bank, prepared by Solargis for Global Solar Atlas 2.0 with ESMAP funding, and shown as published. The dashboard lists the full source credits. [Open-Meteo terms](https://open-meteo.com/en/terms) · [Map source](https://globalsolaratlas.info/download/india)

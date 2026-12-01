# Solar Irradiance Prediction Using Machine Learning

A Flask project that estimates solar irradiance in W/m² from local weather and time of day. It demonstrates how to prepare weather data, compare two regression models, and serve the selected model in a web application.

https://github.com/user-attachments/assets/3ff4e949-1d3c-4d14-86e0-0ffe47c3252e

The above video demonstrates manual solar irradiance
prediction, automatic weather retrieval, and the
interactive prediction dashboard.


A Flask project that estimates solar irradiance in W/m² from local weather and time of day. It demonstrates how to prepare weather data, compare two regression models, and serve the selected model in a web application.

## Project Objective

The main objective of this project is to develop a machine learning-based system that estimates solar irradiance using meteorological and temporal parameters.

The application demonstrates the integration of historical weather datasets, feature engineering, regression algorithms, external APIs, and web technologies to provide accessible solar irradiance estimates.

## Features

- **Manual Prediction:** Allows users to enter meteorological parameters manually to estimate solar irradiance.
- **Automatic Location Detection:** Retrieves the user's geographical coordinates using the browser Geolocation API.
- **Automatic Weather Retrieval:** Obtains current meteorological information using the Open-Meteo Weather API.
- **Input Validation:** Validates meteorological and geographical input parameters before prediction.
- **Measurement Unit Conversion:** Converts user-entered measurement units into the units required by the trained model.
- **Feature Engineering:** Transforms wind direction, time of day, and daylight information into numerical machine learning features.
- **Solar Irradiance Prediction:** Estimates Global Horizontal Irradiance using a trained regression model.
- **Irradiance Classification:** Categorizes predicted irradiance into different sunlight intensity levels.
- **Prediction Insights:** Provides interpretations and suggestions based on the estimated irradiance.
- **Model Performance:** Displays machine learning evaluation metrics and model comparison information.
- **Educational Information:** Provides information about solar irradiance, its components, and geographical solar resources.
- **Reset Functionality:** Allows users to clear input parameters and perform another prediction.
- **Responsive Interface:** Supports different screen sizes and devices.

## Technologies Used

### Programming Language

- **Python 3.12** — Used for backend development, dataset processing, feature engineering, machine learning model development, and prediction.

### Web Technologies

- **HTML** — Used to create the structure of the web application.
- **CSS** — Used to design and style the user interface.
- **JavaScript** — Used for client-side interactions, geolocation, API requests, and dynamic result presentation.
- **Flask** — Used as the Python web framework to connect the user interface with the machine learning functionality.
- **Jinja2** — Used for server-side HTML template rendering.

### Machine Learning

- **Scikit-learn** — Used to train and evaluate regression models.
- **Random Forest Regressor** — An ensemble learning algorithm used for solar irradiance estimation.
- **Histogram Gradient Boosting Regressor** — A gradient boosting algorithm used for efficient regression and prediction.

### Data Processing

- **Pandas** — Used for loading, cleaning, organizing, and preparing historical datasets.
- **NumPy** — Used for numerical operations and mathematical feature transformations.
- **SciPy** — Provides scientific and numerical computing support.

### Model Storage

- **Joblib** — Used to serialize, store, and load trained machine learning models.

### External APIs and Data Sources

- **NASA POWER API** — Provides historical meteorological and solar irradiance data for model development.
- **Open-Meteo API** — Provides current meteorological information based on geographical coordinates.
- **Browser Geolocation API** — Retrieves the user's geographical coordinates with permission.
- **Global Solar Atlas** — Provides geographical solar resource visualization for educational purposes.

### Development Environment

- **Visual Studio Code** — Used for developing and managing project files.
- **Git** — Used for source code version control.
- **GitHub** — Used for repository hosting and project documentation.

## Project Structure

```text
Solar-Irradiance-Prediction/
│
├── data/
│   └── nasa_power/
│       └── prepared/
│           └── solar_irradiance_2024_50k.csv
│
├── models/
│   └── nasa_power/
│       └── portfolio_2024/
│           ├── hist_gradient_boosting.joblib
│           ├── random_forest.joblib
│           └── training_report.json
│
├── scripts/
│
├── src/
│   ├── feature_engineering.py
│   ├── prediction.py
│   └── weather_service.py
│
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── script.js
│
├── templates/
│   └── index.html
│
├── tests/
│
├── .gitignore
├── app.py
├── requirements.txt
└── README.md
```

### File and Folder Description

| File / Folder | Purpose |
|---|---|
| `data/` | Contains dataset-related files and documentation. |
| `solar_irradiance_2024_50k.csv` | Contains the prepared dataset of 50,000 historical observations. |
| `models/` | Contains trained machine learning models and model development information. |
| `hist_gradient_boosting.joblib` | Serialized Histogram Gradient Boosting regression model used for application predictions. |
| `random_forest.joblib` | Serialized Random Forest regression model used for model comparison. |
| `training_report.json` | Stores model training configurations and evaluation information. |
| `scripts/` | Contains scripts for dataset acquisition, preprocessing, and machine learning model development. |
| `src/` | Contains reusable backend application modules. |
| `feature_engineering.py` | Contains functions for transforming meteorological and temporal parameters into model input features. |
| `prediction.py` | Handles model loading, input preparation, and solar irradiance prediction. |
| `weather_service.py` | Handles external weather API communication and response processing. |
| `static/` | Contains frontend resources such as stylesheets, JavaScript, fonts, and images. |
| `style.css` | Defines the visual appearance and responsive layout of the application. |
| `script.js` | Handles user interactions, location detection, API requests, and result presentation. |
| `templates/index.html` | Contains the main web application interface. |
| `tests/` | Contains testing-related documentation. |
| `app.py` | Main Flask application responsible for request handling and backend coordination. |
| `requirements.txt` | Specifies the Python dependencies required to run the application. |
| `.gitignore` | Specifies files and directories excluded from version control. |
| `README.md` | Provides the project overview, technical information, and installation instructions. |

## Dataset

The project uses historical meteorological and solar irradiance data obtained from the **NASA Prediction of Worldwide Energy Resources (POWER)** platform.

The dataset contains hourly observations from ten geographical locations across seven countries, covering different climatic conditions and solar irradiance patterns.

### Dataset Overview

| Parameter | Description |
|---|---|
| Data Source | NASA POWER |
| Dataset Period | January–December 2024 |
| Temporal Resolution | Hourly |
| Time Reference | UTC |
| Total Records | 50,000 |
| Geographical Locations | 10 |
| Countries | 7 |
| Records per Location | 5,000 |
| Training Records | 40,000 |
| Testing Records | 10,000 |
| Input Features | 9 |
| Target Variable | Global Horizontal Irradiance (GHI) |
| Target Unit | W/m² |
| File Format | CSV |

Dataset source: https://power.larc.nasa.gov/

### Geographical Locations

| Location | Country | Records |
|---|---|---:|
| Hyderabad | India | 5,000 |
| Mumbai | India | 5,000 |
| Jaisalmer | India | 5,000 |
| Dubai | United Arab Emirates | 5,000 |
| Phoenix | United States | 5,000 |
| Honolulu | United States | 5,000 |
| Sydney | Australia | 5,000 |
| Cape Town | South Africa | 5,000 |
| London | United Kingdom | 5,000 |
| Singapore | Singapore | 5,000 |
| **Total** | **7 Countries** | **50,000** |

### NASA POWER Parameters

| Parameter | Description | Unit |
|---|---|---|
| `T2M` | Air temperature at 2 metres | °C |
| `PS` | Surface atmospheric pressure | kPa |
| `RH2M` | Relative humidity at 2 metres | % |
| `WS10M` | Wind speed at 10 metres | m/s |
| `WD10M` | Wind direction at 10 metres | Degrees |
| `ALLSKY_SFC_SW_DWN` | All-sky surface shortwave downward solar irradiation | Wh/m² per hourly interval |

### Dataset Processing

The historical dataset undergoes several processing stages before being used for machine learning model development.

- Identification of missing and invalid observations.
- Validation of meteorological parameters.
- Standardization of measurement units.
- Geographical and temporal stratified sampling.
- Wind direction encoding.
- Time-of-day encoding.
- Daylight position calculation.
- Target variable preparation.
- Chronological training and testing dataset partitioning.

The final prepared dataset contains 50,000 records, with 40,000 records used for training and 10,000 records used for testing.

The chronological partition is performed separately for each geographical location to evaluate prediction performance on later observations from known locations.

### Feature Engineering

The machine learning models use the following nine numerical input features:

| Feature | Description |
|---|---|
| `Temperature` | Atmospheric temperature in degrees Celsius. |
| `Pressure` | Surface atmospheric pressure in kilopascals. |
| `Humidity` | Relative humidity expressed as a percentage. |
| `Speed` | Wind speed in metres per second. |
| `WindDirection_sin` | Sine transformation of wind direction. |
| `WindDirection_cos` | Cosine transformation of wind direction. |
| `TimeOfDay_sin` | Sine transformation of time of day. |
| `TimeOfDay_cos` | Cosine transformation of time of day. |
| `DaylightPosition` | Relative progression of daylight between sunrise and sunset. |

Cyclic encoding is used to represent periodic variables such as wind direction and time of day without introducing artificial discontinuities at their boundaries.

Daylight position represents the relative progression of daylight, ranging from 0 at sunrise to 1 at sunset. A value of −1 represents time outside the daylight period.

### Target Variable

The target variable is `ghi_mean_w_m2`, which represents the mean Global Horizontal Irradiance over an hourly observation interval.

Global Horizontal Irradiance is the total solar radiant power received per unit area on a horizontal surface, including direct and diffuse components.

The predicted value is expressed in **watts per square metre (W/m²)**.

> **Note:** The prepared dataset is included in the repository. Original raw NASA POWER exports are excluded from version control.

## Installation and Setup

### 1. Clone the Repository

Clone the project repository to your local system:

```bash
git clone https://github.com/Rakesh-Dogga/Solar-Irradiance-Prediction.git
```

Navigate to the project directory:

```bash
cd Solar-Irradiance-Prediction
```

### 2. Create a Virtual Environment

Create a Python virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```bash
venv\Scripts\activate
```

For macOS or Linux:

```bash
source venv/bin/activate
```

### 3. Install Required Libraries

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

Python 3.12 is recommended for compatibility with the project's development environment.

### 4. Run the Application

Start the Flask application:

```bash
python app.py
```

Open the local application URL displayed in the terminal, typically:

```text
http://127.0.0.1:5000
```

### 5. Use the Application

The application supports two methods of solar irradiance prediction.

#### Manual Prediction

1. Enter the required meteorological parameters.
2. Provide the relevant location and time information where applicable.
3. Submit the prediction request.
4. View the estimated solar irradiance, category, and interpretation.

#### Automatic Prediction

1. Use the automatic location and weather retrieval functionality.
2. Allow geographical location access when requested by the browser.
3. Retrieve current meteorological information.
4. Generate the solar irradiance prediction.
5. View the estimated irradiance and associated insights.

> Automatic weather retrieval requires an internet connection and appropriate browser location permissions when using device geolocation.

## How It Works

The system follows a sequence of processing steps to estimate solar irradiance using meteorological and temporal information.

### Model Development Workflow

1. **Dataset Acquisition:** Historical hourly observations are collected from NASA POWER.
2. **Data Preprocessing:** Missing and invalid observations are identified, and the dataset is standardized.
3. **Data Sampling:** Records are selected from ten geographical locations.
4. **Feature Engineering:** Meteorological and temporal parameters are transformed into nine numerical features.
5. **Dataset Partitioning:** The dataset is divided into chronological training and testing subsets.
6. **Model Training:** Random Forest and Histogram Gradient Boosting regressors are trained.
7. **Model Evaluation:** The trained models are evaluated using regression performance metrics.
8. **Model Selection:** A suitable model is selected based on predictive performance and resource efficiency.
9. **Model Serialization:** The trained models are saved using Joblib.

### Application Prediction Workflow

1. **Input Acquisition:** Meteorological parameters are entered manually or retrieved automatically.
2. **Input Validation:** The system checks the submitted parameters.
3. **Unit Conversion:** Input measurements are converted into the required model units.
4. **Feature Engineering:** The required nine numerical features are generated.
5. **Model Inference:** The processed features are supplied to the trained regression model.
6. **Prediction Processing:** Non-finite predictions are rejected, and negative predictions are clipped to zero.
7. **Result Presentation:** The estimated irradiance is displayed in W/m² along with its category and interpretation.

### Overall Process

```mermaid
flowchart TD
    A[User Opens Application] --> B{Input Method}
    B -->|Manual| C[Enter Meteorological Parameters]
    B -->|Automatic| D[Obtain Geographical Coordinates]
    D --> E[Retrieve Open-Meteo Weather Data]
    C --> F[Input Validation]
    E --> F
    F --> G[Unit Conversion]
    G --> H[Feature Engineering]
    H --> I[Trained Regression Model]
    I --> J[Prediction Processing]
    J --> K[Display Solar Irradiance]
    K --> L[Category and Insights]
```

## Machine Learning Models

The project uses two supervised machine learning regression algorithms to estimate Global Horizontal Irradiance.

### 1. Random Forest Regressor

Random Forest is an ensemble machine learning algorithm that combines multiple decision trees to generate predictions.

Each tree produces an individual prediction, and the predictions are averaged to obtain the final estimated value. This approach helps reduce the variability associated with individual decision trees.

The Random Forest model is stored in:

```text
models/nasa_power/portfolio_2024/random_forest.joblib
```

### 2. Histogram Gradient Boosting Regressor

Histogram Gradient Boosting is an ensemble regression algorithm that constructs decision trees sequentially, with each successive tree attempting to improve the existing model's predictions.

The algorithm uses histogram-based feature binning to improve computational efficiency.

The Histogram Gradient Boosting model is stored in:

```text
models/nasa_power/portfolio_2024/hist_gradient_boosting.joblib
```

### Model Selection

Histogram Gradient Boosting is selected as the primary prediction model because it provides slightly better regression performance while requiring significantly less model storage space than Random Forest.

Both models are retained for evaluation and comparison.

## Model Performance

The trained machine learning models are evaluated using multiple regression performance metrics.

### Evaluation Metrics

| Metric | Description |
|---|---|
| **Mean Absolute Error (MAE)** | Measures the average absolute difference between actual and predicted values. |
| **Root Mean Squared Error (RMSE)** | Measures prediction error while assigning greater weight to larger errors. |
| **Coefficient of Determination (R²)** | Measures model performance relative to a mean-based prediction baseline. |
| **Mean Bias** | Measures systematic overestimation or underestimation. |
| **Model Size** | Measures the storage requirements of the serialized model. |

### Model Comparison

| Metric | Random Forest | Histogram Gradient Boosting |
|---|---:|---:|
| MAE (W/m²) | 43.78 | 43.30 |
| RMSE (W/m²) | 92.35 | 89.99 |
| R² | 0.8878 | 0.8935 |
| Mean Bias (W/m²) | +5.86 | +5.01 |
| Model Size | 8.93 MiB | 0.60 MiB |

Histogram Gradient Boosting achieves lower MAE and RMSE, a higher R² score, and a serialized model size approximately 15 times smaller than Random Forest.

These results are based on the chronological testing dataset containing later observations from the ten geographical locations represented during training.

> **Note:** R² is a regression evaluation metric, not classification accuracy. These results do not establish prediction performance at unseen geographical locations.

## Solar Irradiance Classification

The application categorizes predicted solar irradiance values to help users interpret the numerical results.

| Irradiance Range (W/m²) | Category |
|---|---|
| 0 | No Sunlight |
| Above 0 and below 200 | Poor |
| 200 to below 500 | Low |
| 500 to below 800 | Moderate |
| 800 to below 1,000 | Very Good |
| 1,000 and above | Optimal |

These categories are application-defined interpretations intended for educational purposes and are not universal solar resource assessment standards.

## External API Integration

### NASA POWER API

NASA POWER provides historical meteorological and solar irradiation data used for dataset preparation and machine learning model development.

The API is used during offline data acquisition rather than during every application prediction.

Documentation: https://power.larc.nasa.gov/

### Open-Meteo Weather API

Open-Meteo provides current meteorological information based on geographical coordinates.

The application retrieves weather parameters such as temperature, atmospheric pressure, relative humidity, wind speed, and wind direction for automatic prediction.

Documentation: https://open-meteo.com/en/docs

### Browser Geolocation API

The browser Geolocation API retrieves the user's geographical coordinates after obtaining permission.

These coordinates support weather data retrieval and temporal feature preparation.

Documentation: https://developer.mozilla.org/en-US/docs/Web/API/Geolocation_API

## Software Testing

The application is evaluated through automated testing covering the following areas:

- Input validation.
- Measurement unit conversion.
- Feature engineering.
- Prediction processing.
- Weather API response handling.
- Application integration.
- Error handling.

The project passed 105 automated tests during local validation.

Testing-related documentation is available in the `tests/` directory.

## Project Documentation

The project documentation follows the Software Development Life Cycle (SDLC) approach.

| Document | Description | Status |
|---|---|---|
| Software Requirements Specification (SRS) | Defines the functional and non-functional requirements of the system. | Completed |
| Software Design Document (SDD) | Describes system architecture, module design, datasets, feature engineering, API integration, and UML diagrams. | In progress |
| Software Test Report | Documents testing methodology, test cases, and evaluation results. | Planned |
| References | Contains research papers, dataset sources, and technical resources. | Planned |

## Limitations

The current system has the following limitations:

- The dataset covers only one calendar year and ten geographical locations.
- Prediction performance at geographical locations not represented during training is not guaranteed.
- NASA POWER data consists of grid-based estimates rather than direct ground-level measurements at every location.
- Cloud cover, aerosol concentration, and solar elevation angle are not included as direct machine learning input features.
- Current Open-Meteo weather data may differ from historical NASA POWER data in temporal and spatial resolution.
- The model estimates hourly mean GHI and does not directly measure instantaneous solar irradiance.
- Automatic weather retrieval depends on external API availability and internet connectivity.
- The application does not calculate photovoltaic electricity generation or solar panel installation requirements.

## Future Enhancements

The project can be further enhanced with the following features:

- **Expanded Geographical Coverage:** Include additional geographical locations to improve dataset diversity.
- **Multi-Year Datasets:** Incorporate historical observations from multiple years to represent long-term climatic variations.
- **Additional Meteorological Features:** Investigate cloud cover and other atmospheric parameters.
- **Solar Geometry Features:** Explore solar elevation angle, solar zenith angle, and seasonal encoding.
- **Geographical Generalization:** Evaluate and improve prediction performance at independently selected geographical locations.
- **Advanced Regression Models:** Explore additional machine learning algorithms and model optimization techniques.
- **Solar Energy Estimation:** Investigate the integration of photovoltaic electricity generation estimation.

## References and Resources

- [NASA POWER](https://power.larc.nasa.gov/)
- [Open-Meteo Weather API](https://open-meteo.com/en/docs)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [Python Documentation](https://docs.python.org/3/)
- [MDN Geolocation API](https://developer.mozilla.org/en-US/docs/Web/API/Geolocation_API)
- [Global Solar Atlas](https://globalsolaratlas.info/)
- [Predicting Solar Irradiance Using Machine Learning Techniques — IEEE, 2019](https://doi.org/10.1109/IWCMC.2019.8766480)

## Project Purpose

This project is developed for academic, educational, and research purposes. It demonstrates the practical application of machine learning, meteorological data processing, external API integration, and web application development.
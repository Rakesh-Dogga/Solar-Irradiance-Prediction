# Models and evaluation

The project compares two scikit-learn regressors. **Random Forest** averages predictions from 100 decision trees. **Histogram Gradient Boosting** groups feature values into bins and adds trees in stages to correct earlier prediction errors.

Both models used the same chronological split. For each city, the earliest 4,000 sampled hours went into training and the latest 1,000 went into testing, for **40,000 training rows and 10,000 test rows**. The test measures performance on later time periods in the ten known cities. It does not measure performance on unseen cities. Negative predictions were clipped to zero before scoring, as they are in Flask.

| Saved model | MAE (W/m²) | RMSE (W/m²) | R² | Mean bias (W/m²) | File size |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Random Forest](nasa_power/portfolio_2024/random_forest.joblib) | 43.78 | 92.35 | 0.8878 | +5.86 | 8.93 MiB |
| [Histogram Gradient Boosting](nasa_power/portfolio_2024/hist_gradient_boosting.joblib) | 43.30 | 89.99 | 0.8935 | +5.01 | 0.60 MiB |

- **MAE** is the average absolute error. **RMSE** gives larger errors more weight.
- **R²** is the coefficient of determination. A score of 1 means a perfect fit on the evaluated data, and 0 means the same squared error as predicting the test-set mean.
- **Mean bias** is the average prediction minus the target. Positive values indicate overprediction.

Flask uses **Histogram Gradient Boosting** because it had lower error and bias on this test set and its saved file is about **15× smaller**. Random Forest stays in the project as a comparison model. The [training report](nasa_power/portfolio_2024/training_report.json) records the parameters, split boundaries, checksums, and verification that reloading each model reproduced its test predictions.

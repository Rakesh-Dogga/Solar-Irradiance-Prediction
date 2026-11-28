# Dataset

The [prepared CSV](nasa_power/prepared/solar_irradiance_2024_50k.csv) contains **50,000 hourly records from UTC year 2024**, with **5,000 records per city**. The source is NASA POWER Hourly, Renewable Energy community. The exports represent grid cells, so the city names describe the requested locations. [Attribution and license](nasa_power/ATTRIBUTION.md) · [Source manifest](nasa_power/metadata/acquisition_manifest.json)

| Country | Locations |
| --- | --- |
| India | Hyderabad, Jaisalmer, Mumbai |
| United Arab Emirates | Dubai |
| United States | Honolulu, Phoenix |
| Australia | Sydney |
| South Africa | Cape Town |
| United Kingdom | London |
| Singapore | Singapore |

## Preprocessing

The preparation script checks raw file hashes against the manifest and validates timestamps and measurements. It rejects invalid or missing inputs and duplicate location-hour keys. Each city had 8,784 valid source hours. Sampling uses seed `42`, with groups based on UTC month, UTC hour, and whether the local midpoint falls in daylight. Each city's sample covers all 12 months, all 24 UTC hours, and both daylight and nighttime.

The CSV retains `location_id` and `interval_start_utc` as metadata for chronological splitting. The model receives the following columns in order.

| Feature | Meaning |
| --- | --- |
| `Temperature` | Air temperature in °C |
| `Pressure` | Surface pressure in kPa |
| `Humidity` | Relative humidity in percent |
| `Speed` | Wind speed in m/s |
| `WindDirection_sin` | Sine of wind direction |
| `WindDirection_cos` | Cosine of wind direction |
| `TimeOfDay_sin` | Sine of the local midpoint on a 24-hour clock |
| `TimeOfDay_cos` | Cosine of the local midpoint on a 24-hour clock |
| `DaylightPosition` | Fraction from sunrise (0) to sunset (1), or −1 outside daylight |

The target `ghi_mean_w_m2` is **hourly mean global horizontal irradiance**, in W/m². It comes from `ALLSKY_SFC_SW_DWN`, converted from hourly energy in Wh/m² by dividing by the interval duration in hours. The target and the two metadata columns are excluded from the model inputs.

Original NASA POWER exports stay local. The manifest records source URLs and checksums. [Reproduction instructions](../scripts/README.md)

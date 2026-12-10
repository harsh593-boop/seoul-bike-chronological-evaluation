# Seoul bike demand on a later time period

This exercise extends earlier regression practice with a different evaluation question. Can an hourly demand model beat a calendar baseline on a later period? The tutorial is credited as learning background. This version uses a date-based split and reports errors separately for weekends and weekdays.

## Run

Use Python 3.12 and run `python -m pip install -r requirements.txt`. Download SeoulBikeData.csv from the [UCI dataset page](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand) and run `python evaluate.py path/to/SeoulBikeData.csv`.

The first 80% of operating dates form the training period. The baseline is the median demand by hour and weekend status on the training dates. The second model uses time, holiday status, and measured weather. The script prints hold-out MAE and training/hold-out dates. Non-operating hours are excluded because the question is demand when the service runs.

In a checked run, the hold-out comprised 1,697 operating-hour rows from 11 September to 30 November 2018. MAE was 352.8 rentals for the baseline and 242.1 rentals for the weather-conditioned model.

Measured same-hour weather makes this a conditional prediction comparison. It does not demonstrate performance for advance forecasts, which would need weather forecasts available at prediction time. It also does not establish performance over multiple years.

## Sources

- Sathishkumar et al., [Seoul Bike Sharing Demand](https://doi.org/10.24432/C5F62R), UCI Machine Learning Repository, CC BY 4.0. The dataset is not bundled.
- [freeCodeCamp, Machine Learning for Everybody](https://www.youtube.com/watch?v=i_LwzRVP7bg), background for the earlier regression practice.

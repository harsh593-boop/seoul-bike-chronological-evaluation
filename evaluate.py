import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

TARGET = "Rented Bike Count"
WEATHER_COLUMNS = [
    "Temperature(°C)",
    "Humidity(%)",
    "Wind speed (m/s)",
    "Visibility (10m)",
    "Dew point temperature(°C)",
    "Solar Radiation (MJ/m2)",
    "Rainfall(mm)",
    "Snowfall (cm)",
]


def main(data_path):
    data = pd.read_csv(data_path, encoding="latin1")
    data = data.loc[data["Functioning Day"].eq("Yes")].copy()
    data["date"] = pd.to_datetime(data["Date"], format="%d/%m/%Y")
    data = data.sort_values(["date", "Hour"])
    if data.duplicated(["date", "Hour"]).any():
        raise ValueError("Expected one observation per operating date and hour.")
    data["weekend"] = data["date"].dt.dayofweek.ge(5).astype(int)
    data["holiday"] = data["Holiday"].eq("Holiday").astype(int)
    dates = data["date"].drop_duplicates().sort_values()
    if len(dates) < 10:
        raise ValueError("Expected at least ten operating days for a time-based split.")
    cutoff = dates.iloc[int(0.8 * len(dates))]
    train = data.loc[data["date"].lt(cutoff)]
    test = data.loc[data["date"].ge(cutoff)].copy()
    assert train["date"].max() < test["date"].min()

    baseline = train.groupby(["Hour", "weekend"])[TARGET].median().rename("baseline")
    test = test.join(baseline, on=["Hour", "weekend"])
    test["baseline"] = test["baseline"].fillna(train[TARGET].median())
    features = ["Hour", "weekend", "holiday", *WEATHER_COLUMNS]
    model = HistGradientBoostingRegressor(
        max_iter=100, max_leaf_nodes=15, early_stopping=False, random_state=69
    )
    model.fit(train[features], train[TARGET])
    test["model"] = np.maximum(0, model.predict(test[features]))
    print(f"Training: {train['date'].min().date()} to {train['date'].max().date()}")
    print(f"Hold-out: {test['date'].min().date()} to {test['date'].max().date()}")
    print("Segment    Rows  Baseline MAE  Model MAE")
    for label, sample in (
        ("All", test),
        ("Weekdays", test[test["weekend"].eq(0)]),
        ("Weekends", test[test["weekend"].eq(1)]),
    ):
        if sample.empty:
            continue
        baseline_mae = mean_absolute_error(sample[TARGET], sample["baseline"])
        model_mae = mean_absolute_error(sample[TARGET], sample["model"])
        print(f"{label:<10} {len(sample):>4} {baseline_mae:>13.1f} {model_mae:>10.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_path", type=Path, help="Path to the UCI SeoulBikeData.csv file")
    main(parser.parse_args().data_path)

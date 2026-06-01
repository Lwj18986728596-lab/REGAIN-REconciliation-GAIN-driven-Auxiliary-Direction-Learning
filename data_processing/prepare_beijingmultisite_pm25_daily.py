#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd


BEIJINGMULTISITE_STATIONS = [
    "Aotizhongxin",
    "Changping",
    "Dingling",
    "Dongsi",
    "Guanyuan",
    "Gucheng",
    "Huairou",
    "Nongzhanguan",
    "Shunyi",
    "Tiantan",
    "Wanliu",
    "Wanshouxigong",
]


def _load_station_daily_pm25(csv_path):
    required_columns = ["year", "month", "day", "PM2.5", "station"]
    frame = pd.read_csv(csv_path, usecols=required_columns)
    if frame.empty:
        raise ValueError(f"{csv_path} is empty.")

    station_values = sorted({str(value) for value in frame["station"].dropna().unique()})
    if len(station_values) != 1:
        raise ValueError(f"{csv_path} must contain exactly one station value; got {station_values}.")

    station_name = station_values[0]
    frame = frame.copy()
    frame["PM2.5"] = pd.to_numeric(frame["PM2.5"], errors="coerce")
    daily = frame.groupby(["year", "month", "day"], sort=True)["PM2.5"].mean().reset_index()
    daily["date"] = pd.to_datetime(daily[["year", "month", "day"]], errors="raise")
    return station_name, daily.set_index("date")["PM2.5"].rename(station_name)


def prepare_beijingmultisite_pm25_daily(
    input_dir="data/beijing+multi+site+air+quality+data/PRSA_Data_20130301-20170228",
    output_path="data/BeijingMultisitePM25Daily.csv",
):
    input_dir = Path(input_dir)
    output_path = Path(output_path)
    csv_paths = sorted(input_dir.glob("PRSA_Data_*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No station CSV files found under {input_dir}.")

    daily_series = {}
    for csv_path in csv_paths:
        station_name, station_daily = _load_station_daily_pm25(csv_path)
        if station_name in daily_series:
            raise ValueError(f"Duplicate station encountered: {station_name}.")
        daily_series[station_name] = station_daily

    actual_stations = sorted(daily_series)
    if actual_stations != BEIJINGMULTISITE_STATIONS:
        raise ValueError(
            "BeijingMultisite raw directory must contain exactly the 12 expected stations; "
            f"got {actual_stations}."
        )

    wide = pd.concat([daily_series[name] for name in BEIJINGMULTISITE_STATIONS], axis=1, join="outer")
    wide = wide.sort_index()
    wide.index.name = "date"
    wide = wide.reset_index()
    wide["date"] = pd.to_datetime(wide["date"]).dt.strftime("%Y-%m-%d")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(output_path, index=False)

    missing_counts = {
        station: int(pd.isna(wide[station]).sum())
        for station in BEIJINGMULTISITE_STATIONS
    }
    return {
        "output_path": str(output_path),
        "n_days": int(len(wide)),
        "missing_counts": missing_counts,
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare daily PM2.5 wide table for the BeijingMultisite dataset.")
    parser.add_argument(
        "--input_dir",
        default="data/beijing+multi+site+air+quality+data/PRSA_Data_20130301-20170228",
        help="Directory containing the 12 raw hourly station CSV files.",
    )
    parser.add_argument(
        "--output_path",
        default="data/BeijingMultisitePM25Daily.csv",
        help="Destination CSV path for the daily PM2.5 wide table.",
    )
    args = parser.parse_args()

    result = prepare_beijingmultisite_pm25_daily(input_dir=args.input_dir, output_path=args.output_path)
    print(f"Output path: {result['output_path']}")
    print(f"Total days: {result['n_days']}")
    print("Missing days per station:")
    for station_name in BEIJINGMULTISITE_STATIONS:
        print(f"  {station_name}: {result['missing_counts'][station_name]}")


if __name__ == "__main__":
    main()

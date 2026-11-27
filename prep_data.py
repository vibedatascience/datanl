"""python3 prep_data.py → data/flights.csv: NYC flights 2013 (nycflights13) with airline names, hourly weather and a late flag."""
import numpy as np
import nycflights13 as f
import pandas as pd

fl = f.flights.copy()
w = f.weather[["origin", "time_hour", "temp", "wind_speed", "precip", "visib"]].drop_duplicates(["origin", "time_hour"])
fl = fl.merge(w, on=["origin", "time_hour"], how="left")
names = dict(zip(f.airlines.carrier, f.airlines.name.str.replace(r"\s+(Inc\.|Co\.|Corporation)$", "", regex=True)
                 .str.replace(" Air Lines", " Airlines")))
fl["airline"] = fl.carrier.map(names)
fl["date"] = pd.to_datetime(fl[["year", "month", "day"]])
fl["weekday"] = fl.date.dt.day_name()
fl["late"] = np.where(fl.arr_delay.isna(), np.nan, (fl.arr_delay > 15).astype(float))
cols = ["date", "month", "weekday", "hour", "airline", "origin", "dest", "dep_delay", "arr_delay", "late", "distance",
        "air_time", "temp", "wind_speed", "precip", "visib"]
fl[cols].to_csv("data/flights.csv", index=False)
print(fl[cols].shape)

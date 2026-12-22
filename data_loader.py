"""Module 1: load the NASA POWER CSV and report missing values."""
import pandas as pd

COLUMNS = {"ALLSKY_SFC_SW_DWN": "irradiance", "T2M": "temperature"}


def load_data(path):
    # NASA puts a text header above the table; find where it ends
    skip = 0
    with open(path) as f:
        for i, line in enumerate(f):
            if line.startswith("-END HEADER-"):
                skip = i + 1
                break

    df = pd.read_csv(path, skiprows=skip)

    # The date comes either as YEAR,MO,DY or as YEAR,DOY
    if "DOY" in df.columns:
        text = df["YEAR"].astype(str) + df["DOY"].astype(str).str.zfill(3)
        df["date"] = pd.to_datetime(text, format="%Y%j")
    else:
        parts = df[["YEAR", "MO", "DY"]]
        parts.columns = ["year", "month", "day"]
        df["date"] = pd.to_datetime(parts)

    df = df.set_index("date").rename(columns=COLUMNS)[list(COLUMNS.values())]
    return df.mask(df == -999)  # -999 means missing


def split_data(df, first_test_year=2024):
    train = df[df.index.year < first_test_year]
    test = df[df.index.year >= first_test_year]
    return train, test


if __name__ == "__main__":
    df = load_data("data/karachi.csv")
    train, test = split_data(df)
    print(df.head())
    print("\nDays:", len(df), "| Train:", len(train), "| Test:", len(test))
    print("\nMissing values:\n", df.isna().sum(), sep="")
    print("\nSummary:\n", df.describe(), sep="")
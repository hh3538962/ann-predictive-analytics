"""Convert Investing.com "Karachi 100 Historical Data" CSV export(s) into data/KSE100_merged.csv,
the file notebooks 00 and 01 load. Several exports (e.g. one per few years) can be passed at once.

    python src/prepare_kse_data.py "Karachi 100 Historical Data.csv" [more.csv ...]
    python src/prepare_kse_data.py --selftest

Investing.com columns: Date (MM/DD/YYYY), Price, Open, High, Low, Vol. (e.g. 149.85M), Change %
Output columns:        Index, Date (DD/MM/YYYY), Open, High, Low, Close, Volume  -- oldest first
"""
import sys
import pandas as pd

OUT = "data/KSE100_merged.csv"
UNITS = {"K": 1e3, "M": 1e6, "B": 1e9}


def volume(v):
    v = str(v).strip().replace(",", "")
    if v in ("", "-", "nan"):
        return float("nan")
    return float(v[:-1]) * UNITS[v[-1].upper()] if v[-1].upper() in UNITS else float(v)


def convert(paths):
    raw = pd.concat([pd.read_csv(p, dtype=str) for p in paths], ignore_index=True)
    raw.columns = [c.strip().strip('"').lstrip("﻿") for c in raw.columns]
    missing = {"Date", "Price", "Open", "High", "Low"} - set(raw.columns)
    if missing:
        sys.exit(f"Not an Investing.com historical-data export: missing columns {sorted(missing)}")
    num = lambda s: pd.to_numeric(s.str.replace(",", ""), errors="coerce")
    out = pd.DataFrame({"Index": "KSE100",
                        "Date": pd.to_datetime(raw["Date"], format="%m/%d/%Y"),
                        "Open": num(raw["Open"]), "High": num(raw["High"]), "Low": num(raw["Low"]),
                        "Close": num(raw["Price"]),
                        "Volume": raw["Vol."].map(volume) if "Vol." in raw else float("nan")})
    out = out.drop_duplicates("Date", keep="last").sort_values("Date").reset_index(drop=True)
    out["Date"] = out["Date"].dt.strftime("%d/%m/%Y")
    return out


def selftest():
    import os, tempfile
    orig = pd.read_csv(OUT)                                       # needs the real file once
    d = pd.to_datetime(orig["Date"], format="%d/%m/%Y")
    fake = pd.DataFrame({"Date": d.dt.strftime("%m/%d/%Y"), "Price": orig["Close"].map("{:,.2f}".format),
                         "Open": orig["Open"].map("{:,.2f}".format), "High": orig["High"].map("{:,.2f}".format),
                         "Low": orig["Low"].map("{:,.2f}".format),
                         "Vol.": (orig["Volume"] / 1e6).map(lambda v: "-" if pd.isna(v) else f"{v:.2f}M"),
                         "Change %": "0.00%"}).iloc[::-1]               # Investing.com lists newest first
    with tempfile.TemporaryDirectory() as t:
        a, b = os.path.join(t, "a.csv"), os.path.join(t, "b.csv")
        fake.iloc[: len(fake) // 2 + 10].to_csv(a, index=False)      # two overlapping exports
        fake.iloc[len(fake) // 2 - 10:].to_csv(b, index=False)
        got = convert([a, b])
    assert len(got) == len(orig) and (got["Date"] == orig["Date"]).all(), "dates differ"
    assert ((got["Close"] - orig["Close"]).abs() < 0.006).all(), "Close differs"
    print(f"selftest OK: {len(got)} rows round-trip, dates and Close identical")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    elif len(sys.argv) < 2:
        sys.exit(__doc__)
    else:
        df = convert(sys.argv[1:])
        df.to_csv(OUT, index=False)
        print(f"wrote {OUT}: {len(df)} rows, {df['Date'].iloc[0]} -> {df['Date'].iloc[-1]}")

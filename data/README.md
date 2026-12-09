# Data

| File | In git? | Used by |
|---|---|---|
| `Telco_customer_churn.xlsx` | yes | notebooks 00 and 02 |
| `KSE100_merged.csv` | **no**: download it yourself (below) | notebooks 00 and 01, `src/make_slides_assets.py` |

## KSE-100 daily history

The KSE-100 prices come from Investing.com and are not redistributed here. To recreate the file:

1. Open the [Karachi 100 historical data page](https://www.investing.com/indices/karachi-100-historical-data) on Investing.com. A free account may be needed to download.
2. Set the time frame to **Daily** and the date range to **01/01/2004 – 10/02/2026**. These are Investing.com's month/day dates: 1 January 2004 to 2 October 2026.
   If the site limits how much one download can hold, download several ranges. They may overlap, because the converter removes duplicate dates.
3. Click **Download Data**. You get a file like `Karachi 100 Historical Data.csv` with the columns
   `Date, Price, Open, High, Low, Vol., Change %`.
4. From the repo root, convert the download(s) into the format the notebooks expect:
   ```bash
   python src/prepare_kse_data.py "Karachi 100 Historical Data.csv" [more exports ...]
   ```
   This writes **`data/KSE100_merged.csv`**.

The notebooks load exactly that path. If the file is missing, they stop with a message pointing here.

### Expected format of `data/KSE100_merged.csv`

| Column | Example | Note |
|---|---|---|
| `Index` | `KSE100` | constant |
| `Date` | `02/01/2004` | **day/month/year** (2 January 2004), oldest first |
| `Open`, `High`, `Low` | `4487.7` | not used by the models |
| `Close` | `4474.2` | the only price the models use |
| `Volume` | `259535488` | not used by the models |

The original run had **5,633 rows** from 01/01/2004 to 02/10/2026: Close from 4,473.57 to 189,166.83, and one Sunday row (07/01/2024), which notebook 01 drops.

A newer download may include later days, or values that Investing.com has since revised. In that case the numbers in `results/` will not match exactly.

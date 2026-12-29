"""Algo trading hackathon: strategy skeleton.

Put this file in the same folder as evaluation.py, train.csv and open_validation.csv, then run:

    pip install polars numpy matplotlib
    python strategy.py
"""

import polars as pl
import numpy as np
import evaluation as ev

DATE = ev.DATE  # "AsOfDate"


def load_prices(path: str) -> pl.DataFrame:
    """Reads a long csv (date, asset, open, high, low, close, volume) and returns
    the format evaluation.py wants: AsOfDate + one close-price column per asset."""
    bars = pl.read_csv(path, try_parse_dates=True)
    prices = bars.pivot(on="asset", index="date", values="close").rename({"date": DATE})
    return prices.with_columns(pl.col(DATE).cast(pl.Date)).sort(DATE)


def my_strategy(prices: pl.DataFrame) -> pl.DataFrame:
    """Marknadsneutral Cross-Sectional Momentum (CSMOM) ."""
    prices = prices.with_columns(pl.col(DATE).cast(pl.Date)).sort(DATE)
    assets = [c for c in prices.columns if c != DATE]

    lookbacks = (60, 120, 200)
    vol_window = 60
    smooth_span = 10

    # Förbered priser, log-priser och dagliga log-avkastningar
    px = prices.select(pl.col(assets).cast(pl.Float64).fill_nan(None))
    log_p = px.select(pl.all().log())
    log_r = log_p.select(pl.all().diff())

    # 1. Daglig dollar-volatilitet per enhet (matchar evaluation.py)
    dollar_vol = px.select(
        pl.all().diff().rolling_std(vol_window, min_samples=20).clip(lower_bound=1e-8)
    )

    # 2. Riskjusterat momentum över 60, 120 och 200 dagar
    mom_list = []
    for w in lookbacks:
        ret_w = log_p.select(pl.all().diff(w))
        vol_w = log_r.select(
            (pl.all().rolling_std(w, min_samples=20) * (w ** 0.5)).clip(lower_bound=1e-8)
        )
        mom_list.append(ret_w / vol_w)

    # Medelvärde över de tre tidshorisonterna
    raw_mom = mom_list[0]
    for df in mom_list[1:]:
        raw_mom = raw_mom + df
    raw_mom = raw_mom / len(lookbacks)

    # 3. Cross-sectional z-score: jämför alla 15 tillgångar varje dag
    sig_cs = (
        raw_mom
        .with_columns(pl.mean_horizontal(pl.all()).alias("_mean"))
        .with_columns(
            pl.mean_horizontal([(pl.col(a) - pl.col("_mean")).pow(2) for a in assets])
            .sqrt()
            .clip(lower_bound=1e-8)
            .alias("_std")
        )
        .select([((pl.col(a) - pl.col("_mean")) / pl.col("_std")).tanh().alias(a) for a in assets])
    )

    # 4. Mjuka upp signalen med Polars inbyggda EMA (minskar omsättning och slippage)
    smooth_sig = sig_cs.select(pl.all().ewm_mean(span=smooth_span))

    # 5. Skala till antal enheter (signal / dollar-vol) och fyll uppstartsdagar med 0
    positions = (smooth_sig / dollar_vol).select(
        pl.all().fill_null(0.0).fill_nan(0.0)
    )

    return prices.select(DATE).hstack(positions)


if __name__ == "__main__":
    train = load_prices("train.csv")
    val = load_prices("open_validation.csv")
    full = pl.concat([train, val])  # train is history for the rolling windows in validation
    val_start = val[DATE][0]
    # print(load_prices("train.csv").head(5))

    print("Train:", ev.calc_key_figures(my_strategy(train), train))

    val_positions = my_strategy(full).filter(pl.col(DATE) >= val_start)
    print("Open validation:", ev.calc_key_figures(val_positions, full))

    # TODO (optional): save the evaluation dashboard
    # ev.plot_key_figures(val_positions, full).savefig("dashboard.png")

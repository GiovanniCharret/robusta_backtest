import pandas as pd
from robusta_ml.data import normalize_ohlcv

def test_normalize_orders_and_selects_ohlcv():
    idx = pd.to_datetime(["2020-01-03", "2020-01-01", "2020-01-02"])
    df = pd.DataFrame({
        "Open": [3, 1, 2], "High": [3, 1, 2], "Low": [3, 1, 2],
        "Close": [3, 1, 2], "Volume": [3, 1, 2], "Extra": [9, 9, 9],
    }, index=idx)
    out = normalize_ohlcv(df)
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert out.index.is_monotonic_increasing
    assert out["Close"].tolist() == [1, 2, 3]

import numpy as np
import pandas as pd
from robusta_ml.target import add_forward_returns


def test_forward_return_and_nan_tail():
    df = pd.DataFrame({"Close": [10.0, 11.0, 12.0, 13.0]})
    out = add_forward_returns(df, horizons=[2])
    assert np.isclose(out["ret_2d"].iloc[0], 12 / 10 - 1)
    assert np.isclose(out["ret_2d"].iloc[1], 13 / 11 - 1)
    assert out["ret_2d"].iloc[2:].isna().all()

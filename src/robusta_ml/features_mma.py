import pandas as pd


def _add_trigger_columns(df: pd.DataFrame, window: int, tol: float, persists: list[int]) -> pd.DataFrame:
    """
    Add MMA (Simple Moving Average) trigger columns to a DataFrame.

    Why: Ports leakage-safe trigger logic (state/signal/persist) from the legacy indicator
    to the ML pipeline. Triggers must respect a tolerance threshold and cannot emit phantom
    onsets in warm-up (signal must see a valid reference at t−1).

    Phases:
    1. Compute the SMA value (mma_w{window}) as a rolling mean of Close.
    2. Determine state: boolean above = Close > mma * (1 + tol), cast to Int8.
    3. Detect genuine signal: crossing up requires above AND NOT above[t-1] AND valid reference at t-1.
    4. Calculate streak: count consecutive days in state from each regime change.
    5. For each k in persists: fire on k-th day after onset (one-shot), using streak and shifted signal.
    """
    # Phase 1: Compute the SMA value column.
    vcol = f"mma_w{window}"
    df[vcol] = df["Close"].rolling(window).mean()

    # Phase 2: Determine state (above threshold tolerance).
    above = df["Close"] > df[vcol] * (1 + tol)
    df[f"mma_state_w{window}_t{tol}"] = above.astype("Int8")

    # Phase 3: Detect genuine signal (crossing up with valid reference at t-1, no warm-up phantom).
    cross = above & ~above.shift(1, fill_value=False) & df[vcol].notna().shift(1, fill_value=False)
    df[f"mma_signal_w{window}_t{tol}"] = cross.astype("Int8")

    # Phase 4: Calculate streak (count consecutive days in state).
    streak = above.groupby((above != above.shift()).cumsum()).cumcount() + 1

    # Phase 5: Fire persist on k-th day after onset (one-shot).
    for k in persists:
        # Skip non-positive k values.
        if k <= 0:
            continue
        # Fire when: still in state, streak is k+1 (k days after the onset), and onset happened k days ago.
        fires = above & (streak == k + 1) & cross.shift(k, fill_value=False)
        df[f"mma_persist_w{window}_t{tol}_k{k}"] = fires.astype("Int8")

    # Saída: df-fundação enriquecido com as colunas de gatilho.
    return df

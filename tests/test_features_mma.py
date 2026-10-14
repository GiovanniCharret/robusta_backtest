import numpy as np
import pandas as pd
from robusta_ml.features_mma import _add_trigger_columns, _add_continuous_columns, build_features

def test_state_signal_respect_tol_and_no_warmup_phantom():
    # window=2, tol=0: above só em t2 (20>15), cruzamento genuíno em t2.
    df = pd.DataFrame({"Close": [10.0, 10.0, 20.0, 20.0, 10.0]})
    out = df.assign(**_add_trigger_columns(df, window=2, tol=0.0, persists=[0]))
    assert out["mma_state_w2_t0.0"].tolist() == [0, 0, 1, 0, 0]
    assert out["mma_signal_w2_t0.0"].tolist() == [0, 0, 1, 0, 0]

def test_persist_fires_on_kth_day_after_onset():
    # window=2: above em t2,t3,t4 (sequência); onset em t2.
    df = pd.DataFrame({"Close": [10.0, 10.0, 20.0, 30.0, 40.0, 10.0]})
    out = df.assign(**_add_trigger_columns(df, window=2, tol=0.0, persists=[1, 2]))
    assert out["mma_persist_w2_t0.0_k1"].tolist() == [0, 0, 0, 1, 0, 0]
    assert out["mma_persist_w2_t0.0_k2"].tolist() == [0, 0, 0, 0, 1, 0]

def test_signal_no_phantom_onset_on_first_valid_day():
    # window=2: mma[1] é o 1º valor válido; Close[1]=20 > mma[1]=15 → above[1] True.
    # SEM a trava notna(t-1), signal[1] seria 1 (onset fantasma no warm-up). COM a trava, 0.
    df = pd.DataFrame({"Close": [10.0, 20.0, 20.0, 10.0]})
    out = df.assign(**_add_trigger_columns(df, window=2, tol=0.0, persists=[0]))
    assert out["mma_signal_w2_t0.0"].iloc[1] == 0

def test_state_respects_nonzero_tol_band():
    # tol=0.1: Close precisa exceder mma*1.1, não só mma.
    # Close=[10,10,10.5]: mma_w2=[nan,10,10.25]; 10.5 > 10.25 mas 10.5 < 11.275 (=10.25*1.1) → state=0.
    df = pd.DataFrame({"Close": [10.0, 10.0, 10.5]})
    out = df.assign(**_add_trigger_columns(df, window=2, tol=0.1, persists=[0]))
    assert out["mma_state_w2_t0.1"].iloc[2] == 0

def test_dist_and_slope():
    # Continuous features: mma_dist and mma_slope by window.
    df = pd.DataFrame({"Close": [10.0, 10.0, 20.0]})
    out = df.assign(**_add_continuous_columns(df, window=2, slope_lag=1))
    # mma_w2 = [nan, 10, 15]; dist = Close/mma - 1
    assert np.isnan(out["mma_dist_w2"].iloc[0])
    assert np.isclose(out["mma_dist_w2"].iloc[2], 20/15 - 1)
    # slope(lag1) = mma/mma.shift(1) - 1 = [nan, nan, 15/10 - 1]
    assert np.isclose(out["mma_slope_w2"].iloc[2], 15/10 - 1)

def test_build_features_names_and_count():
    # Testa que build_features retorna df enriquecido e lista correta de feature names.
    df = pd.DataFrame({"Close": [10.0, 11, 12, 13, 14, 13, 12, 11, 12, 13]})
    out, feats = build_features(df, windows=[2, 3], tols=[0.0, 0.02], persists=[0, 1, 2], slope_lag=1)
    # por (window×tol): state + signal + persist{1,2} = 4; ×2 janelas ×2 tols = 16 dummies
    # + contínuas dist/slope por janela = 4  → 20 features
    assert len(feats) == 20
    assert "mma_state_w2_t0.0" in feats
    assert "mma_persist_w3_t0.02_k2" in feats
    assert "mma_dist_w2" in feats and "mma_slope_w3" in feats
    # valor e Close NÃO são features
    assert "mma_w2" not in feats and "Close" not in feats
    # todas as colunas de feature existem no df
    assert all(c in out.columns for c in feats)


def test_nao_fragmenta_o_dataframe_com_muitas_janelas():
    # A regressão que motivou a reforma (07/09/2026): com `df[coluna] = valor` num laço, 145 janelas
    # produziam quase 600 inserções e o pandas passava a emitir `PerformanceWarning: DataFrame is
    # highly fragmented`. O aviso não era cosmético — a varredura dos 61 papéis pagava por ele.
    import warnings
    rng = np.random.default_rng(7)
    df = pd.DataFrame({"Close": 30 * np.exp(np.cumsum(rng.normal(0, 0.01, 400)))})
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        out, feats = build_features(df, windows=list(range(3, 60)), tols=[0.0], persists=[1],
                                    slope_lag=5)
    # E o resultado continua completo: por janela, dist e slope mais state, signal e persist.
    assert len(feats) == 57 * 5
    assert all(c in out.columns for c in feats)


def test_a_media_movel_de_cada_janela_e_calculada_uma_vez_so():
    # Antes, `_add_continuous_columns` e `_add_trigger_columns` chamavam `rolling(w).mean()` cada um
    # por sua conta: 145 janelas viravam 290 médias móveis por papel.
    df = pd.DataFrame({"Close": [10.0, 11, 12, 13, 14, 13, 12, 11, 12, 13]})
    chamadas = []
    rolling_original = pd.Series.rolling

    def rolling_espiao(self, *a, **k):
        chamadas.append(a[0] if a else k.get("window"))
        return rolling_original(self, *a, **k)

    pd.Series.rolling = rolling_espiao
    try:
        build_features(df, windows=[2, 3, 4], tols=[0.0], persists=[1], slope_lag=1)
    finally:
        pd.Series.rolling = rolling_original
    # Uma média móvel por janela pedida, e nenhuma a mais.
    assert sorted(chamadas) == [2, 3, 4]

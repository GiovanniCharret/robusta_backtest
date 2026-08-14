import numpy as np
import pandas as pd
from robusta_ml.binning import fit_dist_bins, apply_bins


def test_fit_dist_bins_finds_threshold_separating_direction():
    # direção separa em ~0: dist negativo → desce (0), positivo → sobe (1).
    x = np.array([-2.0, -1.0, 1.0, 2.0])
    y = np.array([0, 0, 1, 1])
    edges = fit_dist_bins(x, y, max_leaf_nodes=2, min_samples_leaf=1)
    assert len(edges) == 1
    assert -1.0 < edges[0] < 1.0


def test_fit_dist_bins_no_split_when_target_constant():
    # alvo com uma única classe → não há corte possível.
    x = np.array([-2.0, -1.0, 1.0, 2.0])
    y = np.array([1, 1, 1, 1])
    assert fit_dist_bins(x, y, max_leaf_nodes=2, min_samples_leaf=1) == []


def test_apply_bins_one_hot_membership():
    x = pd.Series([-1.0, 0.0, 1.0], name="mma_dist_w2")
    out = apply_bins(x, edges=[0.0], prefix="mma_dist_w2")
    assert list(out.columns) == ["mma_dist_w2_bin0", "mma_dist_w2_bin1"]
    # -1 → bin0; 0.0 e 1.0 → bin1 (borda pertence ao bin superior).
    assert out["mma_dist_w2_bin0"].tolist() == [1, 0, 0]
    assert out["mma_dist_w2_bin1"].tolist() == [0, 1, 1]
    # exatamente um bin ativo por linha.
    assert (out.sum(axis=1) == 1).all()


def test_transform_dist_bins_replaces_dist_keeps_others():
    from robusta_ml.binning import transform_dist_bins
    n = 40
    # dist separa a direção em ~0; slope é irrelevante (não-dist, deve permanecer intacta).
    dist = np.concatenate([np.linspace(-0.1, -0.01, 20), np.linspace(0.01, 0.1, 20)])
    X = pd.DataFrame({"mma_dist_w26": dist, "mma_slope_w26": np.zeros(n)})
    train_idx = np.arange(n)
    y_dir = (dist >= 0).astype(int)
    Xn, feats, edges = transform_dist_bins(X, train_idx, y_dir, ["mma_dist_w26", "mma_slope_w26"],
                                           max_leaf_nodes=2, min_samples_leaf=1)
    assert "mma_dist_w26" not in feats                       # contínua substituída
    assert any(f.startswith("mma_dist_w26_bin") for f in feats)
    assert "mma_slope_w26" in feats                          # não-dist intacta
    assert list(Xn.columns) == feats
    # as bordas achadas são devolvidas para inspeção.
    assert "mma_dist_w26" in edges and len(edges["mma_dist_w26"]) >= 1


def test_bin_labels_maps_value_to_faixa_and_keeps_nan():
    from robusta_ml.binning import bin_labels
    x = pd.Series([-1.0, 0.0, 1.0, np.nan])
    lab = bin_labels(x, edges=[0.0])
    # -1 → 0; 0.0 e 1.0 → 1 (borda no bin de cima); NaN → NaN.
    assert lab.iloc[0] == 0 and lab.iloc[1] == 1 and lab.iloc[2] == 1
    assert np.isnan(lab.iloc[3])

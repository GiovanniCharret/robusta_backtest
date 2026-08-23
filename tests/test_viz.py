import numpy as np
import pandas as pd
from robusta_ml.viz import surrogate_tree, render_tree


def test_surrogate_tree_fits_and_respects_depth():
    # Árvore substituta ajusta e respeita a profundidade máxima pedida.
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    X = pd.DataFrame({"a": x, "b": rng.normal(size=200)})
    y = pd.Series(2.0 * x)
    tree = surrogate_tree(X, y, max_depth=2)
    assert hasattr(tree, "feature_importances_")
    assert tree.get_depth() <= 2


def test_render_tree_writes_png_and_dot(tmp_path):
    # render_tree grava .dot e .png mesmo sem o binário Graphviz (cai no fallback matplotlib).
    rng = np.random.default_rng(1)
    x = rng.normal(size=120)
    X = pd.DataFrame({"a": x})
    y = pd.Series(2.0 * x)
    tree = surrogate_tree(X, y, max_depth=2)
    stem = tmp_path / "tree_test"
    png = render_tree(tree, ["a"], stem)
    assert png.exists() and png.suffix == ".png"
    assert stem.with_suffix(".dot").exists()

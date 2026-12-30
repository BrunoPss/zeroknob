import importlib.util

import numpy as np
import pytest

from zeroknob.config import ROOT, load_config
from zeroknob.data import nested_subset
from zeroknob.decoder import Knn, MeanPredictor, r2_per_parameter, train_mlp
from zeroknob.synth import parameters, surge_values

K = len(load_config()["parameters"])


def test_surge_values_ranges():
    lo, hi = surge_values(np.zeros(K)), surge_values(np.ones(K))
    for spec in parameters():
        if spec.kind == "param":
            assert lo[spec.surge] == pytest.approx(spec.lo)
            assert hi[spec.surge] == pytest.approx(spec.hi)
        else:  # db: the Surge value is the amplitude
            assert lo[spec.surge] == pytest.approx(10 ** (spec.lo / 20))
            assert hi[spec.surge] == pytest.approx(10 ** (spec.hi / 20))


def test_surge_values_rejects_out_of_range():
    with pytest.raises(ValueError):
        surge_values(np.full(K, 1.5))


@pytest.mark.skipif(importlib.util.find_spec("surgepy") is None
                    or not (ROOT / load_config()["render"]["patch"]).exists(),
                    reason="needs surgepy and the patch (./zk patch)")
def test_render_is_deterministic():
    from zeroknob.synth import render

    p = np.random.default_rng(0).random(K)
    a, b = render(p), render(p)
    assert a.shape == (round(4.0 * 48000),) and np.array_equal(a, b)


def test_r2_and_references():
    rng = np.random.default_rng(0)
    params = rng.random((100, K)).astype(np.float32)
    emb = rng.normal(size=(100, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    assert np.allclose(r2_per_parameter(params, params), 1)
    assert np.allclose(r2_per_parameter(params, MeanPredictor(params).predict(emb)), 0)
    assert np.allclose(Knn(emb, params, k=1).predict(emb), params)


def test_mlp_trains_and_predicts_in_range():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(64, 16)).astype(np.float32)
    params = rng.random((64, K)).astype(np.float32)
    model = train_mlp(emb, params, emb, params, seed=0, noise_sigma=0.1, device="cpu",
                      log=lambda _: None)
    pred = model.predict(emb)
    assert pred.shape == (64, K) and pred.min() >= 0 and pred.max() <= 1


def test_nested_subsets():
    sizes = [0.1, 0.25, 0.5, 1.0]
    subsets = [nested_subset(1000, f, seed=3) for f in sizes]
    assert [s.size for s in subsets] == [100, 250, 500, 1000]
    for small, large in zip(subsets, subsets[1:], strict=False):
        assert set(small) <= set(large)
    assert np.array_equal(subsets[-1], np.arange(1000))
    assert np.array_equal(nested_subset(1000, 0.1, seed=3), subsets[0])  # same seed, same rows

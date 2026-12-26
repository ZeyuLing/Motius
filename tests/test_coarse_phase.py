import numpy as np
import pytest

from motius.coarse.phase import agreement, clock, correspondence, observable, sample_at


def test_recover_time_warp_distinct_knots():
    u = np.linspace(0, 1, 48)
    orig = np.stack([np.sin(5 * u), u], -1)
    warp = u + 0.07 * np.sin(np.pi * 2 * u)
    late = sample_at(orig, warp * 47)
    path = correspondence(np.stack([orig, late, late]), np.stack([orig, orig, late]))
    np.testing.assert_allclose(path[[0, 2]], np.stack([u, u]) * 47)
    assert np.max(np.abs(path[1] - warp * 47)) < 1.2
    assert set(np.unique(np.diff(path))) <= {0.5, 1, 2}
    t = clock(path[1], 73, 156)
    assert t[0] == 0 and t[-1] == 155 and (np.diff(t) > 0).all()
    linear = correspondence(late[None], orig[None], band=0)
    np.testing.assert_allclose(linear[0], u * 47)


def test_no_unobserved_input_channels():
    c = np.zeros((36, 83))
    c[:, [5, 9, 11, 15]] = 1
    c[:, 17] = np.linspace(-1, 1, len(c))
    c[:, 29] = 1.2
    d = c.copy()
    d[:, 41:] = 125
    np.testing.assert_array_equal(observable(c), observable(d))
    a = agreement(c, d)
    np.testing.assert_allclose(a.time, np.arange(len(c)), atol=1e-7)
    assert a.matches().all()
    d[:, 17] += 0.3
    b = agreement(c, d, np.arange(48))
    assert not b.matches()[:, 0].any() and b.matches()[:, 1:].all()
    np.testing.assert_allclose(b.endpoints[:, 0], 0.3)


def test_bad_alignment_input():
    with pytest.raises(ValueError):
        clock([0, 1, 1, 3], 8, 8)
    with pytest.raises(ValueError):
        correspondence(np.ones((1, 8, 2)), np.ones((1, 7, 2)))
    with pytest.raises(ValueError):
        observable(np.zeros((2, 40)))


def test_source_disjoint_negative_control_and_velocity():
    from motius.coarse.join import negative_pairs, scores

    domains = np.array(["swim"] * 6 + ["run"] * 4)
    assets = np.array([2, 2, 3, 3, 2, 5, 3, 4, 3, 4])
    for seed in range(10):
        ids = negative_pairs(domains, assets, np.random.default_rng(seed))
        assert set(ids) == set(range(len(ids)))
        assert np.array_equal(domains, domains[ids])
        assert not (assets == assets[ids]).any()
    with pytest.raises(ValueError):
        negative_pairs(domains, np.ones(len(domains)), np.random.default_rng(5))
    c = np.zeros((2, 11, 41))
    c[:, :, [5, 9, 11, 15]] = 1
    c[:, :, 17] = np.linspace(-1, 1, 11)
    c[:, :, 29] = 1.6
    p = np.broadcast_to(np.arange(11), (2, 11))
    v = scores(c, c, np.ones(2), p)
    np.testing.assert_allclose(v[:, :6], 0)
    np.testing.assert_allclose(v[:, 6:9], 1)
    v = scores(c, c, np.array([1, 2]), p)
    np.testing.assert_allclose(v[:, 6], [1, 0.75])

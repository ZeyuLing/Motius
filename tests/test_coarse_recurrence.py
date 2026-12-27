"""Check conditional Gaussian coupling and incremental generation."""

import numpy as np
import pytest
import torch
from test_coarse_flow import sample

from motius.coarse.flow import STATE
from motius.coarse.program import CONDITION
from motius.coarse.recurrence import Recurrence


@pytest.fixture(autouse=True)
def threads():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def test_causal_cache_overlap_parity_and_eviction():
    rng = np.random.default_rng(383)
    ctrl = rng.normal(size=(71, CONDITION)).astype("f")
    x = np.concatenate([ctrl, np.tile(ctrl[:16], (11, 1)), ctrl, ctrl])
    w = 19
    cache = Recurrence(w, capacity=36)
    slots = []
    for chunk in np.array_split(x, 36):
        i, r = cache._slots(chunk)
        for j, weight in zip(i, r, strict=True):
            assert j not in slots[-(w - 1) :]
            if weight > 0:
                assert j in slots
                assert (1 + slots[::-1].index(j)) % 2 == 0
            slots.append(j)
    assert cache.matches > 10 and cache.used == 36
    assert len(cache.last) == 36 and cache.tail.shape == (12, CONDITION)


def test_phase_is_not_advanced_when_period_is_shorter_than_window():
    g = torch.Generator().manual_seed(23)
    x = torch.randn(120, CONDITION, generator=g).repeat((5, 1))
    noise = torch.randn(600, 16, generator=g)
    m = Recurrence(128, strength=1)
    y = m.apply(x, noise)
    torch.testing.assert_close(y[:240], noise[:240])
    torch.testing.assert_close(y[15:118], y[255:358], rtol=0.01, atol=0.018)
    assert not torch.allclose(y[15:118], y[135:238])
    assert m.count == len(x)
    other = Recurrence(128, strength=1)
    z = torch.cat(
        [other.apply(c, q) for c, q in zip(x.split(23), noise.split(23), strict=True)]
    )
    torch.testing.assert_close(y, z, rtol=0.0, atol=0.0)


def test_no_correlation_inside_window_but_distant_matching_phrases_share_a_draw():
    g = torch.Generator().manual_seed(31)
    x = torch.zeros(58, CONDITION)
    z = torch.randn(len(x), 8192, generator=g)
    m = Recurrence(16, strength=0.8, capacity=16)
    out = m.apply(x, z)
    cov = (out @ out.T) / out.shape[1]
    i, j = np.triu_indices(len(x), 1)
    assert torch.max(abs(cov.diag() - 1)) < 0.06
    assert torch.max(abs(cov[i, j][j - i < 16])) < 0.06
    assert torch.max(abs(cov.diagonal(16)[:16] - 0.8)) < 0.06
    assert torch.max(abs(cov.diagonal(16)[16:] - 0.64)) < 0.06
    assert torch.equal(Recurrence(16, strength=0.0).apply(x, z), z)


@pytest.mark.parametrize("mode", ["buffered", "cached"])
@pytest.mark.parametrize(
    "n,w,o", [(1, 16, 6), (92, 15, 0), (151, 25, 17), (237, 32, 12)]
)
def test_equivalence_with_arbitrary_splits_and_overlap(mode, n, w, o):
    m, p = sample(9)
    x = np.tile(p.execute().astype("f"), (n, 1))[:n].copy()
    z = torch.randn(n, STATE, generator=torch.Generator().manual_seed(42))
    kw = {"mode": mode, "steps": 2, "window": w, "overlap": o, "recurrence": 0.97}
    offline = m.generate(x, **kw)
    frames = np.concatenate(
        list(m.stream((x[i : i + 11] for i in range(0, n, 11)), noise=z, **kw))
    )
    np.testing.assert_allclose(frames, offline, rtol=1e-6, atol=1e-6)
    if n == 1:
        np.testing.assert_array_equal(
            offline, m.generate(x, **dict(kw, recurrence=0.0))
        )
    if n > 100:
        assert (
            np.abs(offline - m.generate(x, **dict(kw, recurrence=0.0))).max() > 1.0e-4
        )


def test_bad_arguments_and_no_read_ahead():
    for opts in [{"radius": 0}, {"strength": 1.1}, {"capacity": 15}, {"patch": 0}]:
        with pytest.raises(ValueError):
            Recurrence(16, **opts)
    m, p = sample(39)

    def blocks():
        yield p.execute()[:17]
        raise AssertionError("Read past a completed block")

    assert (
        next(m.stream(blocks(), steps=2, window=16, overlap=6, recurrence=1.0)).shape[0]
        == 13
    )
    memory = Recurrence(16)
    with pytest.raises(ValueError):
        memory.apply(torch.ones(5, CONDITION), torch.ones(6, STATE))
    with pytest.raises(ValueError):
        memory.apply(torch.full((6, CONDITION), torch.nan), torch.ones(6, STATE))
    assert memory.count == 0


def test_equal_slots_rotate_after_a_different_gesture():
    # The first two passes need different slots because the period is < W.
    # At a return after a long gap both are eligible. Prefer the older one.
    rng = np.random.default_rng(491)
    motif = rng.normal(size=(60, CONDITION)).astype("f")
    gap = rng.normal(size=(240, CONDITION)).astype("f")
    x = np.concatenate([motif, motif, motif, gap, motif])
    memory = Recurrence(64, capacity=512)
    slot, rho = map(
        np.concatenate, zip(*(memory._slots(u) for u in np.split(x, 8)), strict=True)
    )
    # Ignore twelve observations transported from the preceding block.
    np.testing.assert_array_equal(slot[135:175], slot[15:55])
    np.testing.assert_array_equal(slot[435:475], slot[75:115])
    assert np.min(rho[435:475]) > 0.94

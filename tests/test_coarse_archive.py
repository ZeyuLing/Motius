"""Noise addresses, causal partition invariance and streaming of generated tracks."""

import numpy as np
import pytest
import torch
from motius.coarse.archive import Archive
from motius.coarse.flow import STATE
from motius.coarse.program import CONDITION
from test_coarse_flow import sample


@pytest.fixture(autouse=True)
def limit_threads():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def test_ring_boundaries_and_future_queries():
    g = torch.Generator().manual_seed(110)
    w = 23
    a = torch.randn(55, CONDITION, generator=g).clamp(-5.0, 5.0)
    hold = torch.zeros(71, CONDITION)
    b = torch.randn(86, CONDITION, generator=g)
    x = torch.cat((a, a + 0.005, hold, a, b, a, hold, a))
    z = torch.randn(len(x), 19, generator=g)

    def compute(c, size):
        cache = Archive(w, capacity=61, seed=-12)
        result = torch.cat(
            [
                cache.apply(u, v)
                for u, v in zip(c.split(size), z.split(size), strict=True)
            ]
        )
        assert len(cache.recent) == len(cache.resident) == w
        assert cache.tail.shape == (12, CONDITION) and cache.centers.dtype == np.int8
        assert len(cache.addresses) == len(cache.last) == cache.used == 61
        assert cache.buffer is None and cache.count == len(x)
        assert cache.matches >= len(a) - 12
        return result

    # Twelve causal context frames must elapse before all descriptors of
    # the second phrase have a near-identical counterpart.
    probe = Archive(w, capacity=61, seed=-12)
    codes = []
    for q in x[: 2 * len(a)].split(w):
        codes.extend(probe._plan(q.numpy())[0])
    assert codes[12 : len(a)] == codes[len(a) + 12 : 2 * len(a)]
    bulk = compute(x, len(x))
    for size in (1, 9, 22, 57, 62, 114):
        torch.testing.assert_close(compute(x, size), bulk, rtol=0, atol=0)
    y = x.clone()
    y[214:] = 3.7
    torch.testing.assert_close(compute(y, 20)[:214], bulk[:214], rtol=0, atol=0)


def test_cooldown_and_long_distance_exact_return():
    seed = 81
    rng = np.random.default_rng(seed)
    motif = rng.normal(size=(43, CONDITION)).astype("f")
    gap = np.zeros((111, CONDITION), np.float32)
    x = np.concatenate((motif, gap, motif))
    cache = Archive(16, capacity=33, seed=seed)
    keys = []
    for i in range(0, len(x), 13):
        code, weights = cache._plan(x[i : i + 13])
        assert np.all(weights <= 1.0)
        for k in code:
            assert k not in keys[-15:]
            keys.append(k)
    assert keys[-31:] == keys[12:43]
    assert len(set(keys[62:85])) == 16


def test_gaussian_law_inside_and_between_windows():
    w = 17
    x = torch.zeros(4 * w, CONDITION)
    g = torch.Generator().manual_seed(84)
    z = torch.randn(len(x), 8192, generator=g)
    y = Archive(w, seed=18, strength=0.8, capacity=w).apply(x, z)
    cov = (y @ y.T) / y.shape[1]
    i, j = np.triu_indices(len(x), 1)
    assert torch.max(torch.abs(cov.diag() - 1.0)) < 0.06
    assert torch.max(torch.abs(cov[i, j][j - i < w])) < 0.06
    for k in (1, 2, 3):
        assert torch.max(torch.abs(cov.diagonal(k * w) - 0.8)) < 0.06
    assert torch.equal(z, Archive(w, strength=0).apply(x, z))
    assert not torch.equal(y, Archive(w, seed=19, strength=0.8, capacity=w).apply(x, z))


@pytest.mark.parametrize("mode", ["cached", "buffered"])
@pytest.mark.parametrize(
    "n,w,o", [(1, 16, 6), (92, 15, 0), (151, 25, 17), (237, 32, 12)]
)
def test_sampler_splits(mode, n, w, o):
    m, p = sample(9)
    x = np.tile(p.execute().astype("f"), (n, 1))[:n].copy()
    seed = 7762
    z = torch.randn(n, STATE, generator=torch.Generator().manual_seed(seed))
    kw = {
        "mode": mode,
        "steps": 2,
        "window": w,
        "overlap": o,
        "recurrence": 0.989,
        "seed": seed,
        "noise_memory": "archive",
    }
    offline = m.generate(x, **kw)
    streamed = np.concatenate(
        list(m.stream((x[i : i + 11] for i in range(0, n, 11)), noise=z, **kw))
    )
    np.testing.assert_allclose(offline, streamed, rtol=1.0e-6, atol=1.0e-6)
    first, second = m.generate_pair(x, **kw)
    np.testing.assert_array_equal(offline, first)
    np.testing.assert_array_equal(offline, second)
    kw["recurrence"] = 0.0
    bypass = m.generate(x, **kw)
    kw.pop("noise_memory")
    np.testing.assert_array_equal(bypass, m.generate(x, **kw))


def test_validation_and_partial_input():
    m, p = sample(19)

    def blocks():
        yield p.execute()[:17]
        raise AssertionError("Excessive look-ahead")

    assert (
        len(
            next(
                m.stream(
                    blocks(),
                    window=16,
                    overlap=6,
                    recurrence=0.989,
                    noise_memory="archive",
                )
            )
        )
        == 13
    )
    with pytest.raises(ValueError):
        m.generate(p.execute(), noise_memory="missing")
    with pytest.raises(TypeError):
        Archive(17, seed=True)
    with pytest.raises(ValueError):
        Archive(17, capacity=16)
    with pytest.raises(ValueError):
        Archive(17, strength=1.21)
    a = Archive(19)
    c = torch.zeros(2, CONDITION)
    z = torch.randn(2, 12)
    for x, y in [
        (c, z[:1]),
        (c, z[:, :0]),
        (c, z.long()),
        (c + 8.1, z),
        (c + torch.nan, z),
    ]:
        with pytest.raises(ValueError):
            a.apply(x, y)
        assert not a.count
    a.apply(c, z)
    with pytest.raises(ValueError):
        a.apply(c, z.double())
    with pytest.raises(ValueError):
        a.apply(c, z[:, :9])
    assert a.count == 2

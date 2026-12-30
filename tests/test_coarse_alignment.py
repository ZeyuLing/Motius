"""Causal realignment of the denoising windows on delayed returns."""

import numpy as np
import pytest
import torch
from motius.coarse.archive import WindowAlignment
from motius.coarse.flow import STATE
from test_coarse_flow import sample


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def starts(x, w=128, overlap=48):
    schedule = WindowAlignment(w, overlap)
    result = [0]
    while result[-1] + w < len(x):
        stop = result[-1] + w
        result.append(schedule.advance(x[schedule.pos : stop]))
        assert schedule.minimum <= result[-1] - result[-2] <= w - overlap
        assert len(schedule.last) <= len(schedule.entries) <= schedule.capacity + 1
    return np.array(result)


def test_every_phase_and_short_cycles():
    for phase in range(80):
        first = 800 + phase
        x = np.r_[np.arange(first), np.arange(640)]
        steps = starts(x)
        mid = steps[(steps >= first + 230) & (steps < first + 600)]
        assert mid.size and np.all((mid - first) % 80 == 0)
        k = first + 201
        altered = x.copy()
        altered[k:] += 10000
        before = np.flatnonzero(steps + 128 <= k)
        np.testing.assert_array_equal(
            starts(altered)[: len(before) + 1], steps[: len(before) + 1]
        )
    for cycle in (128, 129, 173, 255):
        assert np.all(np.diff(starts(np.arange(18000) % cycle)) == 80)
    # Distinct frames far outside the horizon should not retain stale votes.
    assert np.all(np.diff(starts(np.r_[np.arange(10001), np.arange(600)])) == 80)


def test_bad_inputs():
    for w, o in [(7, 4), (9, 3), (64, 52), (16, 5.5)]:
        with pytest.raises(ValueError):
            WindowAlignment(w, o)
    with pytest.raises(ValueError):
        starts(np.zeros(200))
    with pytest.raises(ValueError):
        WindowAlignment(24, 10).advance(range(22))
    model, prog = sample(18)
    for mode in ("joint", "history", "buffered"):
        with pytest.raises(ValueError):
            model.generate(
                prog.execute(), mode=mode, recurrence=0.989, noise_memory="aligned"
            )
    with pytest.raises(ValueError):
        next(
            model.stream(
                [prog.execute()],
                mode="buffered",
                recurrence=0.989,
                noise_memory="aligned",
            )
        )


def clip(p, lag=167):
    x = np.resize(p.execute().astype("f"), (lag, 63))
    # Distinguish the middle of the phrase from very similar adjacent frames.
    rng = np.random.default_rng(347)
    x[:, 17:29] += rng.normal(size=(lag, 12)).astype("f") * 0.07
    return np.concatenate([x, x[:146]], axis=0)


@pytest.mark.parametrize("w,o,steps", [(24, 10, 1), (32, 12, 2), (35, 15, 3)])
def test_retained_outputs_and_partitioning(monkeypatch, w, o, steps):
    m, p = sample(9)
    x = clip(p)
    seed = 7762
    kw = {
        "seed": seed,
        "mode": "cached",
        "steps": steps,
        "window": w,
        "overlap": o,
        "recurrence": 0.989,
        "noise_memory": "aligned",
    }
    tracked = []
    prev = WindowAlignment.advance

    def trace(self, addresses):
        start = self.start
        end = prev(self, addresses)
        tracked.append(end - start)
        return end

    monkeypatch.setattr(WindowAlignment, "advance", trace)
    offline = m.generate(x, **kw)
    assert set(tracked) - {w - o}
    hops = tracked.copy()
    tracked.clear()
    q, ref = m.generate_pair(x, **kw)
    assert tracked == hops
    np.testing.assert_array_equal(q, offline)
    np.testing.assert_array_equal(ref, offline)
    z = torch.randn(len(x), STATE, generator=torch.Generator().manual_seed(seed))
    for psize in (1, 11, len(x)):
        tracked.clear()
        chunks = (x[i : i + psize] for i in range(0, len(x), psize))
        blocks = list(m.stream(chunks, noise=z, **kw))
        assert tracked == hops
        assert len(blocks[0]) == w - o // 2
        assert [len(v) for v in blocks[1:-1]] == hops[:-1]
        np.testing.assert_allclose(
            offline, np.concatenate(blocks), rtol=1.0e-6, atol=1.0e-6
        )
    normal = m.generate(x, **{**kw, "noise_memory": "archive"})
    assert not np.array_equal(offline, normal)
    kw["recurrence"] = 0.0
    np.testing.assert_array_equal(
        m.generate(x, **kw), m.generate(x, **{**kw, "noise_memory": "archive"})
    )


def test_bounded_lookahead_and_end_of_input():
    m, p = sample(19)
    x = clip(p)
    kw = {
        "window": 32,
        "overlap": 12,
        "steps": 2,
        "mode": "cached",
        "noise_memory": "aligned",
        "recurrence": 0.989,
    }

    def packets():
        yield x[:33]
        raise AssertionError("Read ahead beyond a window plus the velocity stencil")

    first = next(m.stream(packets(), **kw))
    assert len(first) == 26
    y = x.copy()
    y[33:] = y[0]
    np.testing.assert_array_equal(first, next(m.stream([y], **kw)))
    for length in [1, 31, 32, 33, 52, 53, 179, 201, 222, 246, 247, 248]:
        z = torch.randn(length, STATE, generator=torch.Generator().manual_seed(42))
        out = np.concatenate(list(m.stream([x[:length]], noise=z, **kw)))
        assert len(out) == length
        np.testing.assert_allclose(
            m.generate(x[:length], **kw), out, rtol=1.0e-6, atol=1.0e-6
        )

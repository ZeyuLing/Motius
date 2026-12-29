"""Lossless draft shards and their deployed sampling paths."""

import gzip
import hashlib
import json

import numpy as np
import pytest
import torch
from motius.coarse import compact
from motius.coarse.couple import UpperPairs
from motius.coarse.pack import file_hash
from motius.coarse.weak import DraftBank
from motius.coarse.windows import WindowPairs


def make(root, prefix, *, writer="test", split="train", bad=None, sizes=(3, 19, 73)):
    root.mkdir()
    n = sum(sizes)
    recipe = {"writer": writer, "notation": "keyframes"}
    keys = [prefix + str(i) for i in range(len(sizes))]
    if bad == "duplicates":
        keys[-1] = keys[0]
    x = np.zeros((n, 83), dtype=np.float32)
    x[:, :41] = np.random.default_rng(171).normal(size=(n, 41))
    if bad == "detail":
        x[-1, 73] = 1.0
    if bad == "minus":
        x[2, 42] = -0.0
    if bad == "nan":
        x[4, 16] = np.nan
    plane = np.zeros((n, 4), np.float32)
    plane[:, 2] = 1.0
    if bad == "ground":
        plane[10, 2] = 0.4
    a = root / "train.npz"
    np.savez(
        a,
        observations=x,
        keys=keys,
        ground=plane,
        sizes=sizes,
        knots=np.ones(len(keys), int),
        split=split,
        recipe=json.dumps(recipe),
    )
    z = root / "programs.jsonl.gz"
    with gzip.open(z, "wt") as f:
        for name, part in zip(keys, np.split(x, np.cumsum(sizes)[:-1]), strict=True):
            print(
                json.dumps(
                    {
                        "key": name,
                        "asset": "asset-" + name,
                        "observation_sha": hashlib.sha256(part).hexdigest()
                        if bad != "stamp"
                        else "?",
                    }
                ),
                file=f,
            )
    info = {
        "recipe": recipe,
        "clips": len(keys),
        "frames": n,
        "split": split,
        "hashes": {p.name: file_hash(p) for p in [a, z]},
    }
    (root / "receipt.json").write_text(json.dumps(info))
    return a


def same(a, b):
    if isinstance(a, tuple):
        assert len(a) == len(b)
        for first, second in zip(a, b):
            same(first, second)
    else:
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_order_and_exact_replay(tmp_path):
    a = make(tmp_path / "a", "xx")
    b = make(tmp_path / "b", "yy", sizes=(14, 23))
    path = tmp_path / "short.npz"
    info = compact.build([a.parent, b.parent], path)
    assert (
        info["frames"] == 132
        and info["clips"] == 5
        and info["sha256"] == file_hash(path)
    )
    bank = DraftBank(path, "cpu")
    assert bank.keys.tolist() == ["xx0", "xx1", "xx2", "yy0", "yy1"]
    assert bank.x.shape == (132, 41)
    with np.load(a) as u, np.load(b) as v:
        x = np.concatenate([u["observations"], v["observations"]])
    assert compact.rows(bank.x, slice(None)).numpy().tobytes() == x.tobytes()
    with pytest.raises(FileExistsError):
        compact.build([a.parent], path)
    assert info["sha256"] == file_hash(path)


@pytest.mark.parametrize("mode", ["batch", "at", "upper", "window", "mixed"])
@pytest.mark.parametrize("ground", [False, True])
def test_sampled_controls_identical(tmp_path, mode, ground):
    a = make(tmp_path / "a", "item")
    path = tmp_path / "short.npz"
    compact.build([a.parent], path)

    def draw(p):
        bank = DraftBank(p, "cpu", a if mode in ("upper", "mixed") else None)
        torch.manual_seed(624)
        if mode == "at":
            return bank.at(torch.tensor([1, 2, 0, 2]), 24, ground=ground)
        if mode == "upper":
            return UpperPairs(bank).sample(32, 24, ground=ground)
        if mode == "window":
            return WindowPairs(bank, 24, 8).draw(32, 24, ground=ground)
        return bank.batch(32, 24, ground=ground)

    same(draw(path), draw(a))


@pytest.mark.parametrize(
    "bad",
    [
        "detail",
        "minus",
        "nan",
        "ground",
        "duplicates",
        "stamp",
        "checksum",
        "recipe",
        "split",
        "cross",
    ],
)
def test_checks_fail_before_install(tmp_path, bad):
    a = make(tmp_path / "a", "a")
    b = make(
        tmp_path / "b",
        "a" if bad == "cross" else "b",
        bad=bad,
        writer="changed" if bad == "recipe" else "test",
        split="test" if bad == "split" else "train",
    )
    if bad == "checksum":
        with b.open("ab") as f:
            f.write(b"!")
    path = tmp_path / "short.npz"
    with pytest.raises(ValueError):
        compact.build([a.parent, b.parent], path)
    assert not path.exists()


@pytest.mark.parametrize(
    "bad",
    ["layout", "width", "dtype", "missing", "ambiguous", "test", "length", "empty"],
)
def test_unrecognized_input(tmp_path, bad):
    path = tmp_path / "bad.npz"
    item = {
        "shared": np.ones((4, 41), np.float32),
        "ground": np.asarray([[0, 0, 1, 0]] * 4, dtype=np.float32),
        "split": "train",
        "keys": ["k"],
        "sizes": [4],
        "layout": compact.LAYOUT,
    }
    if bad == "layout":
        item.pop("layout")
    if bad == "width":
        item["shared"] = np.zeros((4, 83), np.float32)
    if bad == "missing":
        item.pop("split")
    if bad == "test":
        item["split"] = "valid"
    if bad == "dtype":
        item["shared"] = item["shared"].astype(float)
    if bad == "ambiguous":
        item["observations"] = np.ones((4, 83), np.float32)
    if bad == "length":
        item["sizes"] = [3]
    if bad == "empty":
        item["sizes"] = []
    np.savez(path, **item)
    with pytest.raises(ValueError):
        DraftBank(path, "cpu")

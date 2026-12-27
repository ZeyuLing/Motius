"""Exercise the native author update, checkpoint guard and the mixed update."""

import json
import sys
from dataclasses import asdict

import pytest
import torch
from test_coarse_flow import sample

from motius.coarse import train
from motius.coarse.flow import STATE
from motius.coarse.program import condition
from motius.coarse.weak import collect


@pytest.fixture
def setup_training(tmp_path, monkeypatch):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)
    m, p = sample(20)
    collect([("motion", p)], tmp_path / "drafts.npz")
    manifest = {"rig": m.rig.as_dict(), "summary": {}}
    index = tmp_path / "index.json"
    index.write_text(json.dumps(manifest))
    torch.save(
        {
            "config": asdict(m.net.cfg),
            "rig": m.rig.as_dict(),
            "stats": m.stats,
            "ema": m.net.state_dict(),
        },
        tmp_path / "ref.pt",
    )
    opens = []

    class Frames:
        def __init__(self, _, device, split="train", **kw):
            opens.append(split)

        def moments(self, coord):
            return m.stats

        def sample(self, n, frames, views=True):
            c = torch.tensor(condition(p.execute()))[None, :frames].repeat(n, 1, 1)
            return (
                c,
                torch.randn(n, frames, STATE),
                torch.ones(n, frames, dtype=torch.bool),
                torch.ones(n, dtype=torch.bool),
                torch.zeros(n, dtype=torch.long),
            )

    monkeypatch.setattr(train, "FrameBank", Frames)
    monkeypatch.setattr(train, "validate", lambda *args, **kw: manifest)
    monkeypatch.setattr(train, "report", lambda *args, **kw: {"test": 1.0})

    def run(name, *extra, resume=False, reference="ref.pt"):
        out = tmp_path / name
        mode = (
            ["--resume", str(out / "resume.pt")]
            if resume
            else ["--init", str(tmp_path / reference)]
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train",
                str(index),
                str(out),
                "--drafts",
                str(tmp_path / "drafts.npz"),
                "--steps",
                "4",
                "--frames",
                "12",
                "--batch",
                "2",
                "--draft-batch",
                "2",
                "--device",
                "cpu",
                "--warmup",
                "1",
                "--moving-frames",
                "--width",
                "64",
                "--depth",
                "2",
                "--head",
                "32",
                "--save-every",
                "2",
                "--log-every",
                "1",
                "--val-every",
                "0",
                *mode,
                *extra,
            ],
        )
        train.cli()
        return torch.load(out / "resume.pt", weights_only=True)

    yield run, opens, m
    torch.set_num_threads(old)


def test_native_training_never_draws_paired_targets(setup_training, tmp_path):
    run, opens, m = setup_training
    a = run("a", "--draft-only")
    run("b", "--draft-only", "--stop-at", "2")
    b = run("b", "--draft-only", resume=True)
    assert opens == ["valid"] * 3
    assert a["inputs_sha"]["mode"] == "draft-only-v1"
    assert a["step"] == b["step"] == 4
    for field in ("model", "ema", "teacher", "stats"):
        torch.testing.assert_close(a[field], b[field], rtol=0, atol=0)
    torch.testing.assert_close(a["teacher"], m.net.state_dict(), rtol=0, atol=0)
    assert any(not torch.equal(a["model"][k], v) for k, v in a["teacher"].items())
    trace = [
        json.loads(line)
        for line in (tmp_path / "b" / "train.jsonl").read_text().splitlines()
    ]
    assert len(trace) == 4
    assert all(x["grad"] > 0 and "pose" not in x and x["endpoint"] > 0 for x in trace)
    assert {"derivative", "axis", "prior"} <= trace[-1].keys()


def test_native_mixed_and_resume_guards(setup_training, tmp_path):
    run, opens, _m = setup_training
    run("a", "--stop-at", "2")
    assert opens == ["train", "valid"]
    row = json.loads((tmp_path / "a" / "train.jsonl").read_text().splitlines()[0])
    assert {"pose", "weak", "endpoint", "derivative", "prior"} <= row.keys()
    metadata = (tmp_path / "a" / "run.json").read_bytes()
    with pytest.raises(ValueError, match="Changing training data"):
        run("a", "--draft-only", resume=True)
    assert (tmp_path / "a" / "run.json").read_bytes() == metadata
    with pytest.raises(ValueError, match="positive weak weight"):
        run("bad", "--draft-only", "--weak", "0")
    with pytest.raises(ValueError, match="Paired sampling"):
        run("bad", "--draft-only", "--mixture", ".1")
    ref = torch.load(tmp_path / "ref.pt", weights_only=True)
    ref["rig"]["offsets"][5][1] += 0.01
    torch.save(ref, tmp_path / "mismatch.pt")
    with pytest.raises(ValueError, match="different rigs"):
        run("bad", "--draft-only", reference="mismatch.pt")


def test_replay_resume_and_new_configuration_guard(setup_training):
    run, _, _ = setup_training
    flags = ("--stream-batch", "1", "--stream-overlap", "4", "--roll-steps", "2")
    uninterrupted = run("entire", *flags)
    run("split", *flags, "--stop-at", "2")
    with pytest.raises(ValueError, match="Changing training data"):
        run("split", *flags, "--roll-steps", "3", resume=True)
    out = run("split", *flags, resume=True)
    for name in ("model", "ema", "teacher"):
        torch.testing.assert_close(uninterrupted[name], out[name], rtol=0, atol=0)
    with pytest.raises(ValueError, match="Streaming replay"):
        run("no_pairs", *flags, "--draft-only")
    with pytest.raises(ValueError, match="patch-aligned"):
        run("overlap", *flags, "--stream-overlap", "3")
    solo = run("draft", "--draft-only", "--roll-steps", "2")
    assert solo["step"] == 4


def test_async_mixed_restart_matches_serial(setup_training):
    run, _, _ = setup_training
    ref = run("serial")
    train2 = run("overlap", "--async-save", "--stop-at", "2")
    assert train2["step"] == 2
    v = run("overlap", "--async-save", resume=True)
    u = run("once", "--async-save")
    for field in ("model", "ema", "optimizer", "teacher", "rng", "stats"):
        for snapshot in (v, u):
            torch.testing.assert_close(ref[field], snapshot[field], atol=0, rtol=0)


def test_coherence_training_and_resume_guard(setup_training, tmp_path):
    run, _, _ = setup_training
    folder = tmp_path
    with pytest.raises(ValueError, match="Coherence"):
        run("invalid", "--draft-only", "--coherence", "0.5")
    run("shared", "--coherence", "0.5", "--stop-at", "2")
    assert (folder / "shared" / "coherence.json").is_file()
    row = json.loads((folder / "shared" / "train.jsonl").read_text().splitlines()[0])
    assert "coherence" in row
    with pytest.raises(ValueError, match="Changing training data"):
        run("shared", "--coherence", "0.3", resume=True)
    split = run("shared", "--coherence", "0.5", resume=True)
    whole = run("whole", "--coherence", "0.5")
    assert split["step"] == 4
    for k in ("model", "coherence_table", "ema", "rng"):
        torch.testing.assert_close(split[k], whole[k], atol=0, rtol=0)

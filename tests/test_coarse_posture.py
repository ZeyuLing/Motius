"""Replay and train-only provenance checks for population calibration."""

import json

import numpy as np
import pytest
from test_coarse_keyframes import phrase
from test_coarse_motion import synthetic

from motius.coarse.kinematics import BODY73, six, to_global
from motius.coarse.native import Recipe, build, digest, jobs
from motius.coarse.pack import file_hash
from motius.coarse.posture import fit, main
from motius.coarse.program import CONDITION
from motius.coarse.stance import StanceMap


def inputs(path):
    rig, local, _, _ = synthetic()
    n = 73
    # Static facing and near-level ankles. Different clip and program lengths.
    q = six(to_global(local[:1, BODY73])).reshape(1, -1)
    views = np.zeros((n, 1, CONDITION + 144), np.float16)
    views[:, 0, CONDITION:] = q
    routes = np.zeros((n, 7), np.float32)
    routes[:, -2] = 0.87 + 0.01 * np.sin(np.linspace(0, 6, n))
    shard = path / "motion.npz"
    np.savez(shard, views=views, paths=routes, offsets=rig.body[None])
    a = {"key": "clip", "asset": "one", "split": "train", "caption": "swing"}
    clip = dict(**a, start=0, size=n, skip="")
    block = {"path": str(shard), "sha256": file_hash(shard), "clips": [clip]}
    index = path / "index.json"
    index.write_text(json.dumps({"rig": rig.as_dict(), "shards": [block]}))
    recipe = Recipe("test", notation="keyframes")
    row = next(jobs([a], "test", "train", "keyframes"))
    response = json.dumps(phrase())
    row.update(response=response, response_sha=digest(response))
    bank = path / "native"
    build([row], bank, rig, recipe)
    return bank, index


def test_fit_from_train_only(tmp_path, monkeypatch):
    bank, index = inputs(tmp_path)
    destination = tmp_path / "map.json"
    monkeypatch.setattr(
        "sys.argv", ["posture", str(bank), str(index), str(destination)]
    )
    main()
    with pytest.raises(SystemExit):
        main()
    model, report = fit(bank, index, limit=None)
    assert StanceMap.load(destination) == model
    assert model.version == 2 and report["shards"] == report["clips"] == 1
    assert report["index"] == file_hash(index)
    with pytest.raises(ValueError, match="positive"):
        fit(bank, index, limit=0)


@pytest.mark.parametrize("error", ["asset", "leak", "repeat", "missing", "hash", "rig"])
def test_validate_training_provenance(tmp_path, error):
    bank, index = inputs(tmp_path)
    obj = json.loads(index.read_bytes())
    shard = obj["shards"][0]
    clips = shard["clips"]
    if error == "asset":
        clips[0]["asset"] = "another"
    elif error == "leak":
        clips.append(dict(clips[0], split="valid", key="also"))
    elif error == "repeat":
        clips.append(clips[0])
    elif error == "missing":
        clips[0]["skip"] = "short"
    elif error == "rig":
        obj["rig"]["offsets"][1][2] += 0.1
    else:
        shard["sha256"] = "invalid"
    index.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        fit(bank, index)


def test_bad_receipt(tmp_path):
    bank, index = inputs(tmp_path)
    receipt = bank / "receipt.json"
    info = json.loads(receipt.read_bytes())
    receipt.write_text(json.dumps(dict(info, split="valid")))
    with pytest.raises(ValueError, match="raw training"):
        fit(bank, index)
    info["recipe"]["stance"] = {"version": 2}
    receipt.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="raw training"):
        fit(bank, index)
    del info["recipe"]["stance"]
    info["hashes"]["train.npz"] = "modified"
    receipt.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="bank hash"):
        fit(bank, index)


@pytest.mark.parametrize("delta", [0.0, 5e-6, 0.01])
def test_portable_replay_keeps_archive_verification(tmp_path, delta):
    import gzip
    import hashlib

    bank, index = inputs(tmp_path)
    receipt = bank / "receipt.json"
    info = json.loads(receipt.read_bytes())
    archive = bank / "programs.jsonl.gz"
    data = bank / "train.npz"
    with np.load(data, allow_pickle=False) as z:
        fields = dict(z)
    fields["observations"][0, 2] += 0.001 if not delta else delta
    np.savez_compressed(data, **fields)
    info["hashes"]["train.npz"] = file_hash(data)
    if delta:
        row = json.loads(gzip.decompress(archive.read_bytes()))
        row["observation_sha"] = hashlib.sha256(fields["observations"]).hexdigest()
        archive.write_bytes(gzip.compress(json.dumps(row).encode()))
        info["hashes"][archive.name] = file_hash(archive)
    receipt.write_text(json.dumps(info))
    if delta == 5e-6:
        _, report = fit(bank, index)
        assert 0 < report["replay"]["max_error"] < 1e-5
        assert report["replay"]["exact"] == 0
    else:
        message = "Unexpected observations" if not delta else "Program replay differs"
        with pytest.raises(ValueError, match=message):
            fit(bank, index)

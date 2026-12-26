import json

import pytest

from motius.coarse.pack import digest
from motius.coarse.replica import export, restore


def test_replica_resume_corruption_and_rebase(tmp_path):
    files = tmp_path / "bank"
    files.mkdir()
    shards = []
    for k in range(5):
        p = files / f"x{k}.npz"
        b = bytes([k]) * 103
        p.write_bytes(b)
        shards.append({"path": str(p), "sha256": digest(b)})
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"shards": shards}))
    remote = tmp_path / "remote"
    sha = export(index, files, remote, 211)
    assert len(list(remote.glob("*.bin"))) == 3
    assert export(index, files, remote, 211) == sha
    local = tmp_path / "new"
    target = tmp_path / "new.index.json"
    with pytest.raises(ValueError):
        restore(remote, target, local, "bad")
    restore(remote, target, local, sha)
    assert all(
        (local / s.name).read_bytes() == s.read_bytes() for s in files.glob("*.npz")
    )
    assert json.loads(target.read_text())["shards"][0]["path"] == str(local / "x0.npz")
    (local / "x1.npz").write_bytes(b"bad")
    restore(remote, target, local, sha)
    assert (local / "x1.npz").read_bytes() == (files / "x1.npz").read_bytes()
    part = next(remote.glob("000000-*.bin"))
    part.write_bytes(b"bad")
    with pytest.raises(OSError):
        restore(remote, tmp_path / "broken.json", tmp_path / "broken", sha)
    assert not (tmp_path / "broken.json").exists()
    assert export(index, files, remote, 211) == sha
    restore(remote, tmp_path / "broken.json", tmp_path / "broken", sha)


def test_replica_reject_outside(tmp_path):
    files = tmp_path / "bank"
    files.mkdir()
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"shards": [{"path": str(files / "../file.npz")}]}))
    with pytest.raises(ValueError):
        export(index, files, tmp_path / "remote")

"""Replicate a verified frame bank from local disk to mounted object storage and back.

Only the authoring node needs the original shards. Large sequential parts reduce
object-store round trips. Part manifests bind a byte range to a specific shard.
No archive paths, links or Python objects are extracted during restore.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .pack import atomic, digest, encode, file_hash

SCHEMA = "program-frame-bank-v1"


def _load(raw, root, sizes=None):
    files = {}
    for s in json.loads(raw)["shards"]:
        file = Path(s["path"])
        relative = file.relative_to(root)
        name = str(relative)
        if ".." in relative.parts or name in files or relative.suffix != ".npz":
            raise ValueError(f"Unsafe bank path {name}")
        size = file.stat().st_size if sizes is None else sizes[name]
        if size <= 0:
            raise ValueError(f"Empty file {name}")
        files[name] = (size, s["sha256"])
    if not files:
        raise ValueError("Bank has no shards")
    return files


def _parts(files, part_size):
    size = 0
    part = []
    for name, (n, sha) in files.items():
        if part and size + n > part_size:
            yield part
            size = 0
            part = []
        part.append(name)
        size += n
    if part:
        yield part


def _publish(path, data):
    if (
        not path.is_file()
        or path.stat().st_size != len(data)
        or file_hash(path) != digest(data)
    ):
        if path.is_file() and path.name in ("plan.json", "ready.json", "index.json"):
            raise FileExistsError(path)
        path.write_bytes(data)
        if file_hash(path) != digest(data):
            raise OSError(f"Failed to verify {path}")


def _run(fn, groups, jobs):
    start = time.monotonic()
    count = 0
    records = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for i, (bytes_copied, record) in enumerate(pool.map(fn, enumerate(groups)), 1):
            count += bytes_copied
            records.append(record)
            if i % 16 == 0 or i == len(groups):
                print(
                    f"{i}/{len(groups)} copied={count} elapsed={time.monotonic() - start:.1f}s",
                    flush=True,
                )
    return records


def export(index, root, remote, part_size=256 << 20, jobs=6):
    root = Path(root).resolve(strict=True)
    index = Path(index)
    raw = index.read_bytes()
    remote = Path(remote)
    remote.mkdir(exist_ok=True, parents=True)
    files = _load(raw, root)
    groups = list(_parts(files, part_size))
    plan = encode(
        {
            "schema": SCHEMA,
            "index": digest(raw),
            "source": str(root),
            "part_size": part_size,
            "shards": len(files),
            "bytes": sum(n for n, _ in files.values()),
            "destination": str(remote),
        }
    )
    print(plan.decode(), flush=True)
    _publish(remote / "plan.json", plan)
    _publish(remote / "index.json", raw)

    def upload(task):
        i, names = task
        chunk = bytearray()
        for name in names:
            file = (root / name).resolve(strict=True)
            if not file.is_relative_to(root):
                raise ValueError(name)
            value = file.read_bytes()
            if (len(value), digest(value)) != files[name]:
                raise ValueError(f"Source corrupted {name}")
            chunk.extend(value)
        sha = digest(chunk)
        path = remote / f"{i:06d}-{sha}.bin"
        reuse = path.is_file()
        _publish(path, chunk)
        return (0 if reuse else len(chunk)), sha

    hashes = _run(upload, groups, jobs)
    ready = encode(
        {
            "plan": digest(plan),
            "hashes": hashes,
            "sizes": {k: v[0] for k, v in files.items()},
        }
    )
    _publish(remote / "ready.json", ready)
    print("uploaded_ready", digest(ready), flush=True)
    return digest(ready)


def restore(remote, index, root, expected, jobs=8):
    remote = Path(remote)
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    root = root.resolve(strict=True)
    index = Path(index)
    receipt = (remote / "ready.json").read_bytes()
    if digest(receipt) != expected:
        raise ValueError("Unexpected bank receipt")
    receipt = json.loads(receipt)
    plan = (remote / "plan.json").read_bytes()
    if digest(plan) != receipt["plan"]:
        raise ValueError("Wrong bank plan")
    plan = json.loads(plan)
    raw = (remote / "index.json").read_bytes()
    if digest(raw) != plan["index"] or plan["schema"] != SCHEMA:
        raise ValueError("Wrong bank index")
    files = _load(raw, Path(plan["source"]), receipt["sizes"])
    groups = list(_parts(files, plan["part_size"]))
    if (
        len(groups) != len(receipt["hashes"])
        or len(files) != plan["shards"]
        or sum(v[0] for v in files.values()) != plan["bytes"]
    ):
        raise ValueError("Bad bank layout")
    if root != Path(plan["source"]):
        obj = json.loads(raw)
        for s, name in zip(obj["shards"], files, strict=True):
            s["path"] = str(root / name)
        raw = encode(obj)
    if index.exists() and file_hash(index) != digest(raw):
        raise FileExistsError(index)
    subprocess.run(
        ["findmnt", "-n", "-o", "TARGET,SOURCE,FSTYPE", "-T", str(root)], check=True
    )
    subprocess.run(["df", "-B1", str(root)], check=True)
    existing = set()

    def good(name):
        path = root / name
        if not path.resolve().is_relative_to(root) or path.is_symlink():
            raise ValueError(f"Unsafe path {path}")
        return (
            path.is_file()
            and path.stat().st_size == files[name][0]
            and file_hash(path) == files[name][1]
        )

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for name, ok in zip(files, pool.map(good, files), strict=True):
            if ok:
                existing.add(name)
    required = sum(v[0] for k, v in files.items() if k not in existing)
    print(
        f"restore {expected} to {root}, reusing {len(existing)} of {len(files)}, missing bytes {required}",
        flush=True,
    )
    if shutil.disk_usage(root).free < required:
        raise OSError("Insufficient disk space")

    def download(task):
        i, names = task
        if all(name in existing for name in names):
            return 0, None
        sha = receipt["hashes"][i]
        path = remote / f"{i:06d}-{sha}.bin"
        h = hashlib.sha256()
        with path.open("rb") as f:
            for name in names:
                size, expected_hash = files[name]
                data = f.read(size)
                if len(data) != size or digest(data) != expected_hash:
                    raise OSError(f"Corrupt replica {path} at {name}")
                h.update(data)
                if name not in existing:
                    atomic(root / name, data)
                    if not good(name):
                        raise OSError(f"Corrupt local file {name}")
            if f.read(1) or h.hexdigest() != sha:
                raise OSError(f"Unexpected part {path}")
            return f.tell(), None

    _run(download, groups, jobs)
    atomic(index, raw)
    print("local_ready", digest(raw), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("operation", choices=["export", "restore"])
    p.add_argument("index")
    p.add_argument("root")
    p.add_argument("remote")
    p.add_argument("--receipt")
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    if args.operation == "export":
        export(args.index, args.root, args.remote, jobs=args.jobs)
    else:
        if not args.receipt:
            p.error("--receipt is required for restore")
        restore(args.remote, args.index, args.root, args.receipt, args.jobs)


if __name__ == "__main__":
    main()

"""Stream motion shards once, keeping only numeric kinematics and captions.

The input is a JSON list of {name, path, split, limit, seed?}. A path points
at a directory with metadata.json and WIDS-style tar shards. limit=0 means all.
Run "plan" first to record exact input sizes and a deterministic selection.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import time
import traceback
from concurrent import futures
from pathlib import Path

import numpy as np

SCHEMA = "motion-stream-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
        return h.hexdigest()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".partial.{os.getpid()}")
    tmp.write_bytes(data)
    tmp.replace(path)


def encode(data):
    return json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def fingerprint(name):
    return digest(name.encode())[:32]


def choose(recipe):
    root = Path(recipe["path"]).resolve(strict=True)
    meta = (root / "metadata.json").read_bytes()
    shards = json.loads(meta)["shardlist"]
    seed = str(recipe.get("seed", 202612))
    selected = sorted(shards, key=lambda s: fingerprint(seed + s["url"]))
    if recipe["limit"] < 0:
        raise ValueError("Negative limit")
    out = []
    sha = digest(meta)
    for s in selected[: recipe["limit"] or None]:
        rel = Path(s["url"])
        if rel.is_absolute() or ".." in rel.parts or rel.suffix != ".tar":
            raise ValueError(f"Unexpected path {rel}")
        out.append(
            {
                "dataset": recipe["name"],
                "split": recipe["split"],
                "source": str(root / rel),
                "clips": int(s["nsamples"]),
                "frames": int(s["sum_num_frames"]),
                "metadata_sha256": sha,
            }
        )
    return out


def with_size(row):
    stat = Path(row["source"]).stat()
    row = dict(row, bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    row["id"] = fingerprint(SCHEMA + encode(row).decode())
    return row


def plan(recipe_file, output, workers):
    recipe = json.loads(Path(recipe_file).read_text())
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        selected = [x for group in pool.map(choose, recipe) for x in group]
        if not selected or len({v["source"] for v in selected}) != len(selected):
            raise ValueError("Empty or duplicate input")
        rows = list(pool.map(with_size, selected))
    for tag in sorted({(v["dataset"], v["split"]) for v in rows}):
        subset = [v for v in rows if (v["dataset"], v["split"]) == tag]
        print(
            *tag,
            len(subset),
            *(sum(v[k] for v in subset) for k in ("clips", "frames", "bytes")),
            flush=True,
        )
    atomic(output, encode({"schema": SCHEMA, "recipe": recipe, "rows": rows}))
    print("plan", output, file_hash(output), flush=True)


def read_clip(item, name):
    with np.load(io.BytesIO(item), allow_pickle=False) as z:
        names = z["skeleton.joint_names"].astype(str)
        parents = z["skeleton.parents"].astype(np.int32)
        q = z["local_rot"].astype(np.float32)
        pos = z["local_pos"]
        b = z["skeleton.offsets"] * 0.01
        frame_time = float(z["frame_time"].item())
        if abs(frame_time - 1 / 30) > 1e-5:
            raise ValueError(f"Unexpected frame duration {frame_time}")
        if (
            q.shape != (len(q), len(names), 4)
            or not len(q)
            or pos.shape != q.shape[:-1] + (3,)
        ):
            raise ValueError(f"Unexpected motion dimensions {q.shape} {pos.shape}")
        if b.shape != (len(names), 3) or parents.shape != (len(names),):
            raise ValueError("Invalid skeleton")
        if (
            not np.isfinite(q).all()
            or not np.isfinite(pos).all()
            or not np.isfinite(b).all()
        ):
            raise ValueError("Non-finite transforms")
        # Some exports round the stored rest offsets while FK uses local_pos.
        b[1:] = pos[0, 1:] * 0.01
        if np.max(np.abs(pos[:, 1:] * 0.01 - b[1:])) > 0.0001:
            raise ValueError("Non-rigid offsets")
        if np.max(abs(np.sum(q * q, axis=-1) - 1)) > 0.01:
            raise ValueError("Unexpected quaternion norm")
        root = pos[:, 0].astype(np.float32) * 0.01
        text = {
            k.removeprefix("detailed_desc."): str(z[k].item())
            for k in z.files
            if k.startswith("detailed_desc.") and z[k].size == 1
        }
        if not text and "metadata.action" in z:
            text["action"] = str(z["metadata.action"].item())
        asset = str(z["asset_id"].item())
        project = str(z["project"].item())
        record = {
            "key": fingerprint(name),
            "asset": fingerprint(asset),
            "project": fingerprint(project),
            "text": text,
        }
    return q.astype(np.float16), root, b.astype(np.float32), names, parents, record


def read_source(row):
    # Read a single shard per worker. Avoid random reads and decompressing
    # embedded language features, which can dominate the size of the tar.
    path = Path(row["source"])
    if (
        with_size(
            {k: v for k, v in row.items() if k not in {"id", "bytes", "mtime_ns"}}
        )["id"]
        != row["id"]
    ):
        raise ValueError("Source changed after planning")
    with open(path, "rb") as f:
        data = f.read()
    if len(data) != row["bytes"]:
        raise OSError(f"Short read {path}")
    records, q, root, offsets = [], [], [], []
    skeleton = topology = None
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
        for obj in tar:
            if not obj.isfile() or not obj.name.endswith(".anim_data"):
                continue
            rot, x, b, names, parents, meta = read_clip(
                tar.extractfile(obj).read(), obj.name
            )
            if records:
                if not np.array_equal(names, skeleton) or not np.array_equal(
                    parents, topology
                ):
                    raise ValueError("Multiple rigs in one shard")
            else:
                skeleton, topology = names, parents
            records.append(meta)
            q.append(rot)
            root.append(x)
            offsets.append(b)
    if not records:
        raise ValueError(f"No motion records {path}")
    sizes = np.array([len(x) for x in q], dtype=np.int32)
    if len(records) != row["clips"] or sizes.sum() != row["frames"]:
        raise ValueError(f"Unexpected counts {len(records)}, {sizes.sum()} for {path}")
    arrays = {
        "sizes": sizes,
        "q": np.concatenate(q),
        "root": np.concatenate(root),
        "offsets": np.stack(offsets),
        "names": skeleton,
        "parents": topology,
        "records": np.frombuffer(encode(records), dtype=np.uint8),
    }
    return arrays, digest(data)


def shard_path(cache, row):
    return Path(cache) / SCHEMA / row["id"][:2] / (row["id"] + ".npz")


def verify_shard(cache, row):
    path = shard_path(cache, row)
    receipt = path.with_suffix(".json")
    if not path.is_file() or not receipt.is_file():
        return None
    try:
        info = json.loads(receipt.read_text())
        if (
            info["id"] == row["id"]
            and info["bytes"] == path.stat().st_size
            and info["sha256"] == file_hash(path)
        ):
            return info
    except (KeyError, ValueError, OSError):
        pass
    return None


def convert(task):
    cache, row, check_only = task
    result = verify_shard(cache, row)
    if result is not None:
        return result, True
    if check_only:
        raise OSError("Missing or damaged cache " + row["id"])
    for attempt in range(3):
        try:
            arrays, raw_sha = read_source(row)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    f = io.BytesIO()
    np.savez(f, **arrays)
    payload = f.getvalue()
    path = shard_path(cache, row)
    atomic(path, payload)
    info = {
        "id": row["id"],
        "bytes": len(payload),
        "sha256": digest(payload),
        "source_sha256": raw_sha,
        "joints": len(arrays["names"]),
        "text_count": sum(
            bool(v["text"]) for v in json.loads(arrays["records"].tobytes())
        ),
    }
    atomic(path.with_suffix(".json"), encode(info))
    if not verify_shard(cache, row):
        raise OSError("Published file checksum mismatch")
    return info, False


def check_space(cache, plan_rows, workers, read_only):
    cache.mkdir(parents=True, exist_ok=True)
    if shutil.which("findmnt"):
        subprocess.run(
            ["findmnt", "-n", "-o", "TARGET,SOURCE,FSTYPE", "-T", str(cache)],
            check=True,
        )
    subprocess.run(["df", "-B1", str(cache)], check=True)
    free = shutil.disk_usage(cache).free
    reserve = sum(
        1024 * v["frames"] + 32768 * v["clips"]
        for v in plan_rows
        if not shard_path(cache, v).exists()
    ) + (1 << 30)
    if not read_only and reserve > free:
        raise OSError(f"Need {reserve} bytes, have {free}")
    print(
        "source_bytes",
        sum(x["bytes"] for x in plan_rows),
        "cache_budget",
        reserve,
        "workers",
        workers,
        "max_shard",
        max(x["bytes"] for x in plan_rows),
        flush=True,
    )


def sync(plan_file, cache, ready, workers, read_only=False):
    start = time.monotonic()
    config = Path(plan_file).read_bytes()
    data = json.loads(config)
    if data["schema"] != SCHEMA or not data["rows"]:
        raise ValueError("Unknown schema or empty plan")
    cache = Path(cache).resolve()
    rows = data["rows"]
    check_space(cache, rows, workers, read_only)
    done, total, errors, reused = {}, 0, [], 0
    with futures.ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(convert, (cache, r, read_only)): r for r in rows}
        for index, future in enumerate(futures.as_completed(pending), 1):
            row = pending[future]
            try:
                info, reused_shard = future.result()
            # Record independent shard failures. The run fails below and
            # never publishes a ready receipt when any worker fails.
            except Exception as exc:  # noqa: BLE001
                errors.append((row["id"], str(exc)))
                if len(errors) < 6:
                    print(traceback.format_exc()[-1500:], flush=True)
                continue
            done[row["id"]] = dict(
                **row, cache=str(shard_path(cache, row)), receipt=info
            )
            reused += int(reused_shard)
            total += row["bytes"] * int(not reused_shard)
            if index % 50 == 0 or index < 8 or index == len(rows):
                elapsed = time.monotonic() - start
                print(
                    f"sync={index}/{len(rows)} cached={reused} errors={len(errors)} "
                    f"elapsed={elapsed:.1f}s source_MBps={total / elapsed / 1e6:.1f}",
                    flush=True,
                )
    if errors or len(done) != len(rows):
        atomic(str(ready) + ".errors", encode(errors))
        raise RuntimeError(f"{len(errors)} shard failures, no ready manifest published")
    manifest = {
        "schema": SCHEMA,
        "plan_sha256": digest(config),
        "elapsed_s": time.monotonic() - start,
        "cache": str(cache),
        "rows": [done[r["id"]] for r in rows],
    }
    atomic(ready, encode(manifest))
    print(
        "ready",
        ready,
        file_hash(ready),
        "seconds",
        round(manifest["elapsed_s"], 3),
        flush=True,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("plan")
    p.add_argument("recipe")
    p.add_argument("output")
    p.add_argument("--workers", type=int, default=16)
    for stage in ("sync", "verify"):
        p = sub.add_parser(stage)
        p.add_argument("plan")
        p.add_argument("cache")
        p.add_argument("ready")
        p.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    if args.stage == "plan":
        plan(args.recipe, args.output, args.workers)
    else:
        sync(args.plan, args.cache, args.ready, args.workers, args.stage == "verify")


if __name__ == "__main__":
    main()

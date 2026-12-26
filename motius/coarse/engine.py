"""Shared training schedule for both flows, with optional single-rank CUDA graphs."""

from __future__ import annotations

import json
import math
import time

import torch
from torch import distributed as dist


def rate(step, steps, base, warmup):
    if step <= warmup:
        return base * step / warmup
    progress = (step - warmup) / max(steps - warmup, 1)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def save_file(output, contents):
    tmp = output.with_suffix(".partial")
    torch.save(contents, tmp)
    tmp.replace(output)


def optimize(
    opts,
    net,
    ema,
    opt,
    start,
    step_loss,
    evaluate,
    write_checkpoint,
    out,
    fields,
    world=1,
    primary=True,
):
    device = next(net.parameters()).device
    gpu = device.type == "cuda"
    if (
        min(opts.steps, opts.save_every, opts.log_every, opts.batch) < 1
        or start >= opts.steps
    ):
        raise ValueError("Invalid optimizer schedule")
    stop_at = getattr(opts, "stop_at", None) or opts.steps
    if not start < stop_at <= opts.steps:
        raise ValueError(
            "Checkpoint boundary must follow the current step within the schedule"
        )
    graph, captured = None, None
    if gpu:
        torch.cuda.synchronize()
    begin = last = time.perf_counter()
    previous = start
    totals = torch.zeros(len(fields) + 1, device=device)
    eparams, current = list(ema.parameters()), [p.detach() for p in net.parameters()]
    for step in range(start + 1, stop_at + 1):
        lr = rate(step, opts.steps, opts.lr, opts.warmup)
        opt.param_groups[0]["lr"] = lr
        if gpu and opts.graph and step == start + 11:
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            opt.zero_grad(set_to_none=True)
            with torch.cuda.graph(graph):
                captured = step_loss()
        if graph is not None:
            graph.replay()
            logged = captured
        else:
            opt.zero_grad(set_to_none=True)
            logged = step_loss()
        grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=True)
        opt.step()
        torch._foreach_lerp_(eparams, current, max(1 - opts.ema, 2 / (step + 2)))
        totals[:-1].add_(logged)
        totals[-1].add_(grad_norm)
        final = step == stop_at
        if step % opts.log_every == 0 or step in (start + 1, start + 12) or final:
            if world > 1:
                dist.all_reduce(totals)
                totals /= world
            scores = (totals / (step - previous)).tolist()
            now = time.perf_counter()
            if not all(map(math.isfinite, scores)):
                raise FloatingPointError(f"Nonfinite training statistic at step {step}")
            record = dict(
                step=step,
                lr=lr,
                steps_s=(step - previous) / (now - last),
                elapsed=now - begin,
                peak_gb=torch.cuda.max_memory_allocated() / 1e9 if gpu else 0,
                **dict(zip((*fields, "grad"), scores)),
            )
            totals.zero_()
            previous, last = step, now
            if primary:
                trace = " ".join(f"{k}_loss={record[k]:.6f}" for k in fields[1:3])
                print(
                    f"step={step} loss={scores[0]:.6f} {trace}"
                    f" lr={lr:.7g} grad={scores[-1]:.4f} steps_s={record['steps_s']:.3f}"
                    f" peak_gb={record['peak_gb']:.2f}",
                    flush=True,
                )
                with (out / "train.jsonl").open("a") as f:
                    f.write(json.dumps(record) + "\n")
        measure = (opts.val_every > 0 and step % opts.val_every == 0) or final
        save = (step % opts.save_every == 0) or final or step in opts.archive
        if primary and measure:
            metrics = evaluate()
            print(f"validation step={step}", metrics, flush=True)
            with (out / "validation.jsonl").open("a") as f:
                f.write(json.dumps(dict(step=step, **metrics)) + "\n")
        if save:
            write_checkpoint(step, final=final)
        if world > 1 and (save or measure):
            dist.barrier()

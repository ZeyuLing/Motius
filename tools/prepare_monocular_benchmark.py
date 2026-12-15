#!/usr/bin/env python3
"""Register a private monocular track index under Motius' immutable layout."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_source(name: str, relative: str):
    # Keep this command usable on CPU-only data staging nodes.
    module = importlib.util.spec_from_file_location(name, ROOT / relative)
    obj = importlib.util.module_from_spec(module)
    sys.modules[name] = obj
    module.loader.exec_module(obj)
    return obj


rgb = load_source('motius_rgb_manifest', 'motius/evaluation/protocols/monocular_rgb.py')
Layout = load_source('motius_artifact_layout', 'motius/evaluation/artifacts.py').EvaluationArtifactLayout


def registry():
    catalog = json.loads((ROOT / 'docs/tasks/taxonomy.json').read_text())
    return {p['protocol_id']: p for p in catalog['benchmark_protocols'] if p['task'] == rgb.TASK}


def main():
    protocols = registry()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', choices=protocols)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--root', type=Path, default=Path('outputs/evaluation'))
    p.add_argument('--rgb-root', type=Path)
    p.add_argument('--reference-root', type=Path)
    p.add_argument('--index-only', action='store_true')
    args = p.parse_args()
    if not args.protocol:
        for key, spec in protocols.items():
            print(key, spec['artifact_root'])
        return
    if args.manifest is None:
        p.error('Choose a private --manifest')
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    spec = protocols[args.protocol]
    rgb.check_rows(args.protocol, rows)
    if not args.index_only:
        if not args.rgb_root or not args.reference_root:
            p.error('Supply --rgb-root and --reference-root or use --index-only')
        rgb.check_files(rows, args.rgb_root, args.reference_root)
    layout = Layout(rgb.TASK, spec['id'], args.protocol, args.root)
    print(rgb.install(layout, spec, rows, verified_files=not args.index_only))


if __name__ == '__main__':
    main()

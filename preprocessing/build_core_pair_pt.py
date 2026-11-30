#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch

WINDOW = 20
MAX_NODES = 40
FEATURE_DIM = 11
EPS = 1e-6

def looks_like_sequence(obj):
    return isinstance(obj, dict) and all(k in obj for k in [
        "sequence_id","scenario_type","collision_frame","vehicle_A","vehicle_B"
    ])

def extract_sequences(obj):
    if looks_like_sequence(obj):
        return [obj]
    if isinstance(obj, list):
        return [x for x in obj if looks_like_sequence(x)]
    if isinstance(obj, dict):
        for key in ("sequences","data","items"):
            if isinstance(obj.get(key), list):
                return [x for x in obj[key] if looks_like_sequence(x)]
    return []

def load_all_sequences(input_dir):
    input_dir = Path(input_dir)
    json_files = sorted(input_dir.rglob("*.json"))
    loaded, bad_files = [], []
    for fp in json_files:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                obj = json.load(f)
            seqs = extract_sequences(obj)
            if not seqs:
                bad_files.append((str(fp), "no trajectory sequence objects found"))
                continue
            for seq in seqs:
                loaded.append((fp, seq))
        except Exception as e:
            bad_files.append((str(fp), f"{type(e).__name__}: {e}"))
    return json_files, loaded, bad_files

def validate_sequence(seq):
    errors = []
    cf = seq.get("collision_frame")
    if not isinstance(cf, int) or not (0 <= cf < WINDOW):
        errors.append("invalid collision_frame")
    for vehicle_name in ("vehicle_A","vehicle_B"):
        vehicle = seq.get(vehicle_name)
        if not isinstance(vehicle, list):
            errors.append(f"{vehicle_name} is not a list")
            continue
        if len(vehicle) != WINDOW:
            errors.append(f"{vehicle_name} has {len(vehicle)} frames, expected {WINDOW}")
            continue
        if [f.get("t") for f in vehicle] != list(range(WINDOW)):
            errors.append(f"{vehicle_name} t indices are not 0..19")
        for i, frame in enumerate(vehicle):
            if not all(k in frame for k in ("x","y","w","h")):
                errors.append(f"{vehicle_name} frame {i} missing x/y/w/h")
                continue
            x,y,w,h = map(float, (frame["x"],frame["y"],frame["w"],frame["h"]))
            if not np.isfinite([x,y,w,h]).all():
                errors.append(f"{vehicle_name} frame {i} non-finite")
            if not (0 <= x <= 1 and 0 <= y <= 1):
                errors.append(f"{vehicle_name} frame {i} center out of range")
            if not (w > 0 and h > 0):
                errors.append(f"{vehicle_name} frame {i} invalid w/h")
    return errors

def trajectory_to_feature(vehicle):
    data = np.zeros((WINDOW, FEATURE_DIM), dtype=np.float32)
    positions = []
    for i, item in enumerate(vehicle):
        cx, cy, w, h = map(float, (item["x"], item["y"], item["w"], item["h"]))
        area = w * h
        aspect = w / (h + EPS)
        positions.append([cx, cy])
        data[i,0] = cx
        data[i,1] = cy
        data[i,2] = w
        data[i,3] = h
        data[i,4] = area
        data[i,5] = aspect
    for i in range(1, WINDOW):
        vx = positions[i][0] - positions[i-1][0]
        vy = positions[i][1] - positions[i-1][1]
        data[i,6] = vx
        data[i,7] = vy
        data[i,8] = np.sqrt(vx*vx + vy*vy)
    for i in range(2, WINDOW):
        data[i,9] = data[i,6] - data[i-1,6]
        data[i,10] = data[i,7] - data[i-1,7]
    return data

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", required=True)
    p.add_argument("--output_pt", default="./generated_300_train.pt")
    p.add_argument("--metadata_json", default="./generated_300_metadata.json")
    args = p.parse_args()

    json_files, loaded, bad_files = load_all_sequences(args.input_dir)
    print("="*80)
    print("GPT JSON -> FINAL SOTAD-COMPATIBLE TRAINING PT")
    print("="*80)
    print("JSON files found:", len(json_files))
    print("Sequence objects loaded before dedup:", len(loaded))

    seen, unique, duplicates = set(), [], []
    for fp, seq in loaded:
        sid = str(seq.get("sequence_id",""))
        if sid in seen:
            duplicates.append((sid, str(fp)))
            continue
        seen.add(sid)
        unique.append((fp, seq))

    invalid = []
    for fp, seq in unique:
        errs = validate_sequence(seq)
        if errs:
            invalid.append((seq.get("sequence_id"), str(fp), errs))
    if invalid:
        for row in invalid[:20]:
            print(row)
        raise RuntimeError(f"{len(invalid)} invalid sequences found")

    n = len(unique)
    X = np.zeros((n, WINDOW, MAX_NODES, FEATURE_DIM), dtype=np.float32)
    Y = np.ones((n,), dtype=np.int64)
    metadata = []

    for i, (fp, seq) in enumerate(unique):
        X[i,:,0,:] = trajectory_to_feature(seq["vehicle_A"])
        X[i,:,1,:] = trajectory_to_feature(seq["vehicle_B"])
        metadata.append({
            "index": i,
            "sequence_id": seq["sequence_id"],
            "scenario_type": seq["scenario_type"],
            "collision_frame": int(seq["collision_frame"]),
            "source_file": str(fp),
            "node_A": 0,
            "node_B": 1
        })

    X_t = torch.tensor(X, dtype=torch.float32)
    Y_t = torch.tensor(Y, dtype=torch.long)

    output_pt = Path(args.output_pt)
    output_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"x": X_t, "y": Y_t}, output_pt)

    meta_path = Path(args.metadata_json)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    scenario_counts = Counter(m["scenario_type"] for m in metadata)

    print("Saved PT:", output_pt)
    print("x shape:", tuple(X_t.shape))
    print("y shape:", tuple(Y_t.shape))
    print("label distribution:", torch.bincount(Y_t).tolist())
    print("scenario counts:", dict(scenario_counts))
    print("Zero-padding nodes 2..39:", bool(torch.all(X_t[:,:,2:,:] == 0)))
    print("Feature order: [cx,cy,w,h,area,aspect,vx,vy,speed,ax,ay]")
    if n == 300:
        print("PASS: exactly 300 unique generated accident sequences.")
    else:
        print(f"WARNING: expected 300 sequences, got {n}.")
    print("Duplicate IDs skipped:", len(duplicates))
    print("Bad JSON files:", len(bad_files))

if __name__ == "__main__":
    main()

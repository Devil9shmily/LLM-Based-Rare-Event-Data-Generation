#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
import torch

WINDOW = 20
MAX_NODES = 40
FEATURE_DIM = 11
EPS = 1e-6

DEFAULT_JSON_FILES = [
    'MNS_100_multivehicle.json',
    'MNS_400_new_multivehicle.json',
    'SDC_100_multivehicle.json',
    'SDC_400_new_multivehicle.json',
    'CC_100_multivehicle.json',
    'CC_400_new_multivehicle.json',
]


def looks_like_sequence(obj):
    return isinstance(obj, dict) and all(
        k in obj for k in ('sequence_id', 'scenario_type', 'collision_frame', 'vehicle_A', 'vehicle_B')
    )


def extract_sequences(obj):
    if looks_like_sequence(obj):
        return [obj]
    if isinstance(obj, list):
        return [x for x in obj if looks_like_sequence(x)]
    if isinstance(obj, dict):
        for key in ('sequences', 'data', 'items'):
            if isinstance(obj.get(key), list):
                return [x for x in obj[key] if looks_like_sequence(x)]
    return []


def vehicle_key_sort(key):
    if key == 'vehicle_A':
        return (0, 0, key)
    if key == 'vehicle_B':
        return (0, 1, key)
    suffix = key[len('vehicle_'):] if key.startswith('vehicle_') else key
    if re.fullmatch(r'[A-Za-z]+', suffix):
        val = 0
        for c in suffix.upper():
            val = val * 26 + (ord(c) - ord('A') + 1)
        return (1, val, key)
    m = re.search(r'(\d+)$', suffix)
    if m:
        return (2, int(m.group(1)), key)
    return (3, 0, key)


def get_vehicle_keys(seq):
    keys = [k for k, v in seq.items() if k.startswith('vehicle_') and isinstance(v, list)]
    return sorted(keys, key=vehicle_key_sort)


def load_selected_sequences(input_dir):
    input_dir = Path(input_dir)
    loaded, bad_files, json_files = [], [], []
    for name in DEFAULT_JSON_FILES:
        fp = input_dir / name
        json_files.append(fp)
        if not fp.exists():
            bad_files.append((str(fp), 'file not found'))
            continue
        try:
            with open(fp, 'r', encoding='utf-8') as f:
                obj = json.load(f)
            seqs = extract_sequences(obj)
            if not seqs:
                bad_files.append((str(fp), 'no trajectory sequence objects found'))
                continue
            for seq in seqs:
                loaded.append((fp, seq))
        except Exception as e:
            bad_files.append((str(fp), f'{type(e).__name__}: {e}'))
    return json_files, loaded, bad_files


def validate_vehicle(vehicle_name, vehicle):
    errors = []
    if not isinstance(vehicle, list) or len(vehicle) == 0:
        return [f'{vehicle_name} is empty or not a list']

    frames = []
    for idx, frame in enumerate(vehicle):
        if not isinstance(frame, dict):
            errors.append(f'{vehicle_name} item {idx} is not a dict')
            continue
        if not all(k in frame for k in ('t', 'x', 'y', 'w', 'h')):
            errors.append(f'{vehicle_name} item {idx} missing t/x/y/w/h')
            continue
        try:
            t = int(frame['t'])
            x, y, w, h = map(float, (frame['x'], frame['y'], frame['w'], frame['h']))
        except Exception:
            errors.append(f'{vehicle_name} item {idx} contains non-numeric values')
            continue

        if not (0 <= t < WINDOW):
            errors.append(f'{vehicle_name} frame t={t} outside 0..19')
        if not np.isfinite([x, y, w, h]).all():
            errors.append(f'{vehicle_name} frame t={t} non-finite')
        if not (0 <= x <= 1 and 0 <= y <= 1):
            errors.append(f'{vehicle_name} frame t={t} center out of range')
        if not (w > 0 and h > 0):
            errors.append(f'{vehicle_name} frame t={t} invalid w/h')
        if x - w / 2 < -1e-6 or x + w / 2 > 1 + 1e-6:
            errors.append(f'{vehicle_name} frame t={t} bbox x out of image')
        if y - h / 2 < -1e-6 or y + h / 2 > 1 + 1e-6:
            errors.append(f'{vehicle_name} frame t={t} bbox y out of image')
        frames.append(t)

    if len(frames) != len(set(frames)):
        errors.append(f'{vehicle_name} contains duplicate t')

    frames_sorted = sorted(frames)
    if frames_sorted:
        expected = list(range(frames_sorted[0], frames_sorted[-1] + 1))
        if frames_sorted != expected:
            errors.append(f'{vehicle_name} has non-contiguous visible frames')
    return errors


def validate_sequence(seq):
    errors = []
    sid = str(seq.get('sequence_id', '')).strip()
    if not sid:
        errors.append('missing sequence_id')

    cf = seq.get('collision_frame')
    if not isinstance(cf, int) or not (0 <= cf < WINDOW):
        errors.append('invalid collision_frame')

    vehicle_keys = get_vehicle_keys(seq)
    if 'vehicle_A' not in vehicle_keys or 'vehicle_B' not in vehicle_keys:
        errors.append('missing vehicle_A or vehicle_B')
    if not (3 <= len(vehicle_keys) <= MAX_NODES):
        errors.append(f'vehicle count {len(vehicle_keys)} outside 3..{MAX_NODES}')

    for key in vehicle_keys:
        errors.extend(validate_vehicle(key, seq[key]))

    for key in ('vehicle_A', 'vehicle_B'):
        vehicle = seq.get(key)
        if isinstance(vehicle, list):
            ts = sorted(int(f['t']) for f in vehicle if isinstance(f, dict) and 't' in f)
            if ts != list(range(WINDOW)):
                errors.append(f'{key} must cover exactly t=0..19')
    return errors


def trajectory_to_feature(vehicle):
    data = np.zeros((WINDOW, FEATURE_DIM), dtype=np.float32)
    frames = sorted(vehicle, key=lambda x: int(x['t']))
    if not frames:
        return data

    pos_by_t = {}
    for item in frames:
        t = int(item['t'])
        cx, cy, w, h = map(float, (item['x'], item['y'], item['w'], item['h']))
        data[t, 0] = cx
        data[t, 1] = cy
        data[t, 2] = w
        data[t, 3] = h
        data[t, 4] = w * h
        data[t, 5] = w / (h + EPS)
        pos_by_t[t] = np.array([cx, cy], dtype=np.float64)

    visible_ts = sorted(pos_by_t.keys())
    for t in visible_ts:
        if (t - 1) not in pos_by_t:
            continue
        delta = pos_by_t[t] - pos_by_t[t - 1]
        vx, vy = float(delta[0]), float(delta[1])
        data[t, 6] = vx
        data[t, 7] = vy
        data[t, 8] = float(np.hypot(vx, vy))

    for t in visible_ts:
        if (t - 1) not in pos_by_t or (t - 2) not in pos_by_t:
            continue
        data[t, 9] = data[t, 6] - data[t - 1, 6]
        data[t, 10] = data[t, 7] - data[t - 1, 7]
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input_dir', default='data/generated')
    p.add_argument('--output_pt', default='outputs/generated_1500_train.pt')
    p.add_argument('--metadata_json', default='outputs/generated_1500_metadata.json')
    args = p.parse_args()

    json_files, loaded, bad_files = load_selected_sequences(args.input_dir)
    print('=' * 90)
    print('1500 MULTI-VEHICLE GPT JSON -> SOTAD-COMPATIBLE TRAINING PT')
    print('=' * 90)
    print('Expected JSON files:')
    for fp in json_files:
        print('  ', fp)
    print('Sequence objects loaded before dedup:', len(loaded))

    if bad_files:
        print('\nBad/missing JSON files:')
        for row in bad_files:
            print('  ', row)
        raise RuntimeError('Input JSON files are incomplete or unreadable.')

    seen, unique, duplicates = set(), [], []
    for fp, seq in loaded:
        sid = str(seq.get('sequence_id', ''))
        if sid in seen:
            duplicates.append((sid, str(fp)))
            continue
        seen.add(sid)
        unique.append((fp, seq))

    if duplicates:
        for row in duplicates[:20]:
            print('Duplicate:', row)
        raise RuntimeError(f'{len(duplicates)} duplicate sequence IDs found.')

    invalid = []
    for fp, seq in unique:
        errs = validate_sequence(seq)
        if errs:
            invalid.append((seq.get('sequence_id'), str(fp), errs))

    if invalid:
        print('\nInvalid sequences (first 20):')
        for row in invalid[:20]:
            print(row)
        raise RuntimeError(f'{len(invalid)} invalid sequences found.')

    n = len(unique)
    if n != 1500:
        raise RuntimeError(f'Expected exactly 1500 unique sequences, got {n}')

    X = np.zeros((n, WINDOW, MAX_NODES, FEATURE_DIM), dtype=np.float32)
    Y = np.ones((n,), dtype=np.int64)
    metadata = []
    scenario_counts = Counter()
    node_count_hist = Counter()

    for i, (fp, seq) in enumerate(unique):
        vehicle_keys = get_vehicle_keys(seq)
        for node_idx, key in enumerate(vehicle_keys):
            X[i, :, node_idx, :] = trajectory_to_feature(seq[key])

        scenario = str(seq['scenario_type'])
        scenario_counts[scenario] += 1
        node_count_hist[len(vehicle_keys)] += 1
        metadata.append({
            'index': i,
            'sequence_id': seq['sequence_id'],
            'scenario_type': scenario,
            'collision_frame': int(seq['collision_frame']),
            'source_file': str(fp),
            'num_vehicles': len(vehicle_keys),
            'vehicle_keys': vehicle_keys,
            'node_A': 0,
            'node_B': 1,
        })

    X_t = torch.from_numpy(X)
    Y_t = torch.from_numpy(Y)

    output_pt = Path(args.output_pt)
    output_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'x': X_t, 'y': Y_t}, output_pt)

    meta_path = Path(args.metadata_json)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    valid_nodes = ((X_t[..., 2] > 0) & (X_t[..., 3] > 0)).any(dim=1).sum(dim=1)

    print('\nSaved PT:', output_pt)
    print('Saved metadata:', meta_path)
    print('x shape:', tuple(X_t.shape))
    print('y shape:', tuple(Y_t.shape))
    print('label distribution:', torch.bincount(Y_t).tolist())
    print('scenario counts:', dict(scenario_counts))
    print('node count min/max/mean:', int(valid_nodes.min()), int(valid_nodes.max()), float(valid_nodes.float().mean()))
    print('node count histogram:', dict(sorted(node_count_hist.items())))
    print('Feature order: [cx,cy,w,h,area,aspect,vx,vy,speed,ax,ay]')
    print('aspect = w/(h+1e-6)')
    print('PASS: exactly 1500 unique multi-vehicle positive sequences.')
    print('PASS: background vehicles are retained in nodes 2..39 when present.')


if __name__ == '__main__':
    main()

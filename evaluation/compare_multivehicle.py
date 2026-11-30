#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp, wasserstein_distance
import matplotlib.pyplot as plt

EPS = 1e-12
MIN_TRACK_FRAMES = 3
MIN_PAIR_JOINT_FRAMES = 5


def load_pt(path):
    obj = torch.load(path, map_location='cpu')
    if not isinstance(obj, dict) or 'x' not in obj or 'y' not in obj:
        raise ValueError(f'{path}: expected dict with x/y')
    if obj['x'].ndim != 4 or obj['x'].shape[-1] < 4:
        raise ValueError(f'{path}: x must be [B,T,N,C], C>=4')
    return obj


def load_metadata(path):
    path = Path(path)
    with open(path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    if not isinstance(meta, list):
        raise ValueError('metadata_json must contain a list')
    return meta


def valid_node_mask(seq):
    return (seq[..., 2] > 0) & (seq[..., 3] > 0)


def contiguous_runs(indices):
    indices = list(map(int, indices))
    if not indices:
        return []
    runs = [[indices[0]]]
    for x in indices[1:]:
        if x == runs[-1][-1] + 1:
            runs[-1].append(x)
        else:
            runs.append([x])
    return runs


def longest_contiguous_run(indices, min_len=1):
    runs = contiguous_runs(indices)
    if not runs:
        return []
    best = max(runs, key=len)
    return best if len(best) >= min_len else []


def vehicle_metrics(seq, node):
    mask = valid_node_mask(seq)[:, node].cpu().numpy()
    idx = np.where(mask)[0]
    run = longest_contiguous_run(idx, MIN_TRACK_FRAMES)
    if len(run) < MIN_TRACK_FRAMES:
        return None

    geom = seq[run, node, 0:4].cpu().numpy().astype(np.float64)
    pos = geom[:, 0:2]
    w, h = geom[:, 2], geom[:, 3]
    vel = np.diff(pos, axis=0)
    speed = np.linalg.norm(vel, axis=1)
    acc = np.linalg.norm(np.diff(vel, axis=0), axis=1) if len(vel) >= 2 else np.array([])
    area = w * h

    return {
        'valid_frames': len(run),
        'mean_speed': float(np.mean(speed)),
        'max_speed': float(np.max(speed)),
        'speed_std': float(np.std(speed)),
        'mean_acc': float(np.mean(acc)) if len(acc) else np.nan,
        'max_acc': float(np.max(acc)) if len(acc) else np.nan,
        'total_displacement': float(np.linalg.norm(pos[-1] - pos[0])),
        'trajectory_length': float(np.sum(speed)),
        'mean_w': float(np.mean(w)),
        'mean_h': float(np.mean(h)),
        'mean_area': float(np.mean(area)),
        'common_w_over_h': float(np.mean(w / np.maximum(h, EPS))),
        'start_frame': int(run[0]),
        'end_frame': int(run[-1]),
    }


def trajectory_angle_deg(pos_a, pos_b):
    va = pos_a[-1] - pos_a[0]
    vb = pos_b[-1] - pos_b[0]
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na < EPS or nb < EPS:
        return np.nan
    c = np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def pair_metrics_from_positions(pos_a, pos_b):
    d = np.linalg.norm(pos_a - pos_b, axis=1)
    start = float(d[0])
    minimum = float(np.min(d))
    end = float(d[-1])
    min_idx = int(np.argmin(d))
    closing_amount = start - minimum
    closing_ratio = closing_amount / max(start, EPS)

    va = np.diff(pos_a, axis=0)
    vb = np.diff(pos_b, axis=0)
    closing_speeds = []
    for t in range(len(va)):
        r = pos_b[t] - pos_a[t]
        dist = np.linalg.norm(r)
        if dist < EPS:
            continue
        rel_v = vb[t] - va[t]
        closing_speeds.append(-float(np.dot(r, rel_v)) / dist)

    closing_speeds = np.asarray(closing_speeds, dtype=float)
    pos_cs = closing_speeds[closing_speeds > 0]

    ttc_vals = []
    for t in range(max(0, min_idx - 5), min_idx):
        if t >= len(va):
            break
        r = pos_b[t] - pos_a[t]
        dist = np.linalg.norm(r)
        if dist < EPS:
            continue
        rel_v = vb[t] - va[t]
        cs = -float(np.dot(r, rel_v)) / dist
        if cs > EPS:
            ttc_vals.append(dist / cs)

    return {
        'start_distance': start,
        'min_distance': minimum,
        'end_distance': end,
        'closing_amount': float(closing_amount),
        'closing_ratio': float(closing_ratio),
        'trajectory_angle_deg': trajectory_angle_deg(pos_a, pos_b),
        'mean_positive_closing_speed': float(np.mean(pos_cs)) if len(pos_cs) else 0.0,
        'approx_ttc_frames': float(np.median(ttc_vals)) if ttc_vals else np.nan,
        'min_distance_local_frame': min_idx,
    }


def extract_pair_track(seq, a, b):
    valid = valid_node_mask(seq)
    both = (valid[:, a] & valid[:, b]).cpu().numpy()
    idx = np.where(both)[0]
    run = longest_contiguous_run(idx, MIN_PAIR_JOINT_FRAMES)
    if len(run) < MIN_PAIR_JOINT_FRAMES:
        return None
    pa = seq[run, a, 0:2].cpu().numpy().astype(np.float64)
    pb = seq[run, b, 0:2].cpu().numpy().astype(np.float64)
    out = pair_metrics_from_positions(pa, pb)
    out['joint_frames'] = len(run)
    out['joint_start_frame'] = int(run[0])
    out['joint_end_frame'] = int(run[-1])
    return out


def extract_gpt_stats(gpt, metadata):
    x = gpt['x']
    pair_rows, core_vehicle_rows, all_vehicle_rows = [], [], []

    for i in range(len(x)):
        seq = x[i]
        meta = metadata[i]
        sequence_id = meta.get('sequence_id', i)
        scenario_type = meta.get('scenario_type')

        pm = extract_pair_track(seq, 0, 1)
        if pm is None:
            raise RuntimeError(f'GPT sample {i}: invalid A/B pair')
        pm['sequence_index'] = i
        pm['sequence_id'] = sequence_id
        pm['scenario_type'] = scenario_type
        pair_rows.append(pm)

        valid = valid_node_mask(seq)
        nodes = torch.where(valid.sum(dim=0) >= MIN_TRACK_FRAMES)[0].tolist()
        for node in nodes:
            vm = vehicle_metrics(seq, node)
            if vm is None:
                continue
            role = 'A' if node == 0 else 'B' if node == 1 else 'background'
            vm['sequence_index'] = i
            vm['sequence_id'] = sequence_id
            vm['scenario_type'] = scenario_type
            vm['node_id'] = int(node)
            vm['vehicle_role'] = role
            all_vehicle_rows.append(dict(vm))
            if node in (0, 1):
                core_vehicle_rows.append(dict(vm))

    return pd.DataFrame(pair_rows), pd.DataFrame(core_vehicle_rows), pd.DataFrame(all_vehicle_rows)


def enumerate_candidate_pairs(seq):
    valid = valid_node_mask(seq)
    nodes = torch.where(valid.sum(dim=0) >= MIN_TRACK_FRAMES)[0].tolist()
    rows = []
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            pm = extract_pair_track(seq, a, b)
            if pm is not None:
                pm['node_A'] = int(a)
                pm['node_B'] = int(b)
                rows.append(pm)
    return rows


def choose_nearest_pair(cands):
    return None if not cands else min(cands, key=lambda x: (x['min_distance'], -x['closing_amount']))


def choose_closing_pair(cands):
    if not cands:
        return None
    pos = [x for x in cands if x['closing_amount'] > 0]
    if not pos:
        return choose_nearest_pair(cands)
    return max(pos, key=lambda x: (x['closing_amount'], -x['min_distance']))


def extract_sotad_proxy_pairs(sotad):
    x, y = sotad['x'], sotad['y']
    pos_idx = torch.where(y == 1)[0].tolist()
    print('SO-TAD_UAV positive sequences:', len(pos_idx))
    nearest_rows, closing_rows, no_pair = [], [], []

    for k, idx in enumerate(pos_idx, 1):
        cands = enumerate_candidate_pairs(x[idx])
        nearest = choose_nearest_pair(cands)
        closing = choose_closing_pair(cands)
        if nearest is None or closing is None:
            no_pair.append(idx)
            continue
        a = dict(nearest)
        a['sequence_index'] = int(idx)
        nearest_rows.append(a)
        b = dict(closing)
        b['sequence_index'] = int(idx)
        closing_rows.append(b)
        if k % 250 == 0:
            print(f'Processed SO-TAD positives: {k}/{len(pos_idx)}')

    print('Positive sequences without valid proxy pair:', len(no_pair))
    return pd.DataFrame(nearest_rows), pd.DataFrame(closing_rows), no_pair


def extract_visdrone_vehicle_stats(vis):
    x = vis['x']
    rows = []
    for i in range(len(x)):
        seq = x[i]
        valid = valid_node_mask(seq)
        nodes = torch.where(valid.sum(dim=0) >= MIN_TRACK_FRAMES)[0].tolist()
        for node in nodes:
            vm = vehicle_metrics(seq, node)
            if vm is not None:
                vm['sequence_index'] = i
                vm['node_id'] = int(node)
                rows.append(vm)
        if (i + 1) % 250 == 0:
            print(f'Processed VisDrone samples: {i + 1}/{len(x)}')
    return pd.DataFrame(rows)


PAIR_METRICS = [
    'start_distance', 'min_distance', 'closing_amount', 'closing_ratio',
    'trajectory_angle_deg', 'mean_positive_closing_speed', 'approx_ttc_frames'
]
VEHICLE_METRICS = [
    'mean_speed', 'max_speed', 'speed_std', 'mean_acc', 'max_acc',
    'total_displacement', 'trajectory_length', 'mean_w', 'mean_h', 'mean_area',
    'common_w_over_h'
]


def summarize(df, metrics, group):
    rows = []
    for metric in metrics:
        vals = pd.to_numeric(df[metric], errors='coerce').dropna().to_numpy()
        if not len(vals):
            continue
        rows.append({
            'group': group, 'metric': metric, 'n': len(vals),
            'mean': float(np.mean(vals)), 'std': float(np.std(vals)),
            'median': float(np.median(vals)),
            'p05': float(np.quantile(vals, .05)), 'p25': float(np.quantile(vals, .25)),
            'p75': float(np.quantile(vals, .75)), 'p95': float(np.quantile(vals, .95)),
            'min': float(np.min(vals)), 'max': float(np.max(vals))
        })
    return pd.DataFrame(rows)


def compare_distributions(df1, df2, metrics, name1, name2):
    rows = []
    for metric in metrics:
        a = pd.to_numeric(df1[metric], errors='coerce').dropna().to_numpy()
        b = pd.to_numeric(df2[metric], errors='coerce').dropna().to_numpy()
        if not len(a) or not len(b):
            continue
        ks = ks_2samp(a, b)
        wd = wasserstein_distance(a, b)
        pooled = math.sqrt((np.var(a) + np.var(b)) / 2.0)
        rows.append({
            'metric': metric, 'group_1': name1, 'group_2': name2,
            'n1': len(a), 'n2': len(b),
            'mean_1': float(np.mean(a)), 'mean_2': float(np.mean(b)),
            'median_1': float(np.median(a)), 'median_2': float(np.median(b)),
            'KS_statistic': float(ks.statistic), 'KS_pvalue': float(ks.pvalue),
            'Wasserstein_distance': float(wd),
            'Normalized_Wasserstein': float(wd / max(pooled, EPS))
        })
    return pd.DataFrame(rows)


def save_plots(df1, df2, metrics, names, out_dir, prefix):
    out_dir.mkdir(parents=True, exist_ok=True)
    for metric in metrics:
        a = pd.to_numeric(df1[metric], errors='coerce').dropna().to_numpy()
        b = pd.to_numeric(df2[metric], errors='coerce').dropna().to_numpy()
        if not len(a) or not len(b):
            continue
        fig, ax = plt.subplots(figsize=(6.2, 4.5))
        ax.boxplot([a, b], tick_labels=names, showfliers=False)
        ax.set_ylabel(metric)
        ax.set_title(metric)
        fig.tight_layout()
        fig.savefig(out_dir / f'{prefix}_{metric}_boxplot.png', dpi=220)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.2, 4.5))
        ax.hist(a, bins=40, density=True, alpha=.5, label=names[0])
        ax.hist(b, bins=40, density=True, alpha=.5, label=names[1])
        ax.set_xlabel(metric)
        ax.set_ylabel('Density')
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f'{prefix}_{metric}_hist.png', dpi=220)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpt_pt', default='outputs/generated_1500_train.pt')
    p.add_argument('--metadata_json', default='outputs/generated_1500_metadata.json')
    p.add_argument('--sotad_pt', required=True)
    p.add_argument('--visdrone_pt', required=True)
    p.add_argument('--output_dir', default='outputs/comparison_1500')
    args = p.parse_args()

    out = Path(args.output_dir)
    figs = out / 'figures'
    out.mkdir(parents=True, exist_ok=True)

    gpt = load_pt(args.gpt_pt)
    sotad = load_pt(args.sotad_pt)
    vis = load_pt(args.visdrone_pt)
    metadata = load_metadata(args.metadata_json)

    print('GPT x:', tuple(gpt['x'].shape))
    print('SO-TAD_UAV x:', tuple(sotad['x'].shape))
    print('VisDrone x:', tuple(vis['x'].shape))

    if len(gpt['x']) != 1500:
        print(f"WARNING: expected GPT 1500 sequences, got {len(gpt['x'])}")
    if len(metadata) != len(gpt['x']):
        raise RuntimeError(f'metadata length {len(metadata)} != GPT samples {len(gpt["x"])}')

    gpt_pair, gpt_core_vehicle, gpt_all_vehicle = extract_gpt_stats(gpt, metadata)
    sotad_nearest, sotad_closing, no_pair = extract_sotad_proxy_pairs(sotad)
    vis_vehicle = extract_visdrone_vehicle_stats(vis)

    gpt_pair.to_csv(out / 'gpt_1500_core_pair_stats.csv', index=False, encoding='utf-8-sig')
    gpt_core_vehicle.to_csv(out / 'gpt_1500_core_vehicle_stats.csv', index=False, encoding='utf-8-sig')
    gpt_all_vehicle.to_csv(out / 'gpt_1500_all_vehicle_stats.csv', index=False, encoding='utf-8-sig')
    sotad_nearest.to_csv(out / 'sotad_nearest_pair_proxy.csv', index=False, encoding='utf-8-sig')
    sotad_closing.to_csv(out / 'sotad_closing_pair_proxy.csv', index=False, encoding='utf-8-sig')
    vis_vehicle.to_csv(out / 'visdrone_vehicle_stats.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame({'sequence_index_without_valid_pair': no_pair}).to_csv(
        out / 'sotad_positive_without_valid_pair.csv', index=False, encoding='utf-8-sig'
    )

    pair_summary = pd.concat([
        summarize(gpt_pair, PAIR_METRICS, 'GPT-1500 A/B core pair'),
        summarize(sotad_nearest, PAIR_METRICS, 'SO-TAD_UAV nearest-pair proxy'),
        summarize(sotad_closing, PAIR_METRICS, 'SO-TAD_UAV closing-pair proxy')
    ], ignore_index=True)
    pair_summary.to_csv(out / 'pair_metric_summary.csv', index=False, encoding='utf-8-sig')

    pair_dist = pd.concat([
        compare_distributions(gpt_pair, sotad_nearest, PAIR_METRICS,
                              'GPT-1500 A/B core pair', 'SO-TAD_UAV nearest-pair proxy'),
        compare_distributions(gpt_pair, sotad_closing, PAIR_METRICS,
                              'GPT-1500 A/B core pair', 'SO-TAD_UAV closing-pair proxy')
    ], ignore_index=True)
    pair_dist.to_csv(out / 'distribution_distances_pair.csv', index=False, encoding='utf-8-sig')

    vehicle_summary = pd.concat([
        summarize(gpt_all_vehicle, VEHICLE_METRICS, 'GPT-1500 all vehicles'),
        summarize(gpt_core_vehicle, VEHICLE_METRICS, 'GPT-1500 A/B core vehicles'),
        summarize(vis_vehicle, VEHICLE_METRICS, 'VisDrone')
    ], ignore_index=True)
    vehicle_summary.to_csv(out / 'vehicle_metric_summary.csv', index=False, encoding='utf-8-sig')

    vehicle_dist = compare_distributions(
        gpt_all_vehicle, vis_vehicle, VEHICLE_METRICS,
        'GPT-1500 all vehicles', 'VisDrone'
    )
    vehicle_dist.to_csv(out / 'distribution_distances_vehicle.csv', index=False, encoding='utf-8-sig')

    scenario_pair_summaries = []
    for scenario, df_s in gpt_pair.groupby('scenario_type', dropna=False):
        scenario_pair_summaries.append(summarize(df_s, PAIR_METRICS, f'GPT-1500 {scenario}'))
    pd.concat(scenario_pair_summaries, ignore_index=True).to_csv(
        out / 'gpt_1500_pair_summary_by_scenario.csv', index=False, encoding='utf-8-sig'
    )

    scenario_vehicle_summaries = []
    for (scenario, role), df_s in gpt_core_vehicle.groupby(['scenario_type', 'vehicle_role'], dropna=False):
        scenario_vehicle_summaries.append(
            summarize(df_s, VEHICLE_METRICS, f'GPT-1500 {scenario} vehicle_{role}')
        )
    pd.concat(scenario_vehicle_summaries, ignore_index=True).to_csv(
        out / 'gpt_1500_core_vehicle_summary_by_scenario.csv', index=False, encoding='utf-8-sig'
    )

    save_plots(gpt_pair, sotad_closing, PAIR_METRICS,
               ['GPT-1500', 'SO-TAD_UAV'], figs, 'pair_closing_proxy')
    save_plots(gpt_all_vehicle, vis_vehicle, VEHICLE_METRICS,
               ['GPT-1500 all', 'VisDrone'], figs, 'vehicle_all')

    report = [
        'GPT-1500 / SO-TAD_UAV / VisDrone COMPARISON AUDIT',
        '=' * 90,
        f'GPT core pair samples: {len(gpt_pair)}',
        f'GPT core A/B vehicle tracks: {len(gpt_core_vehicle)}',
        f'GPT all valid vehicle tracks: {len(gpt_all_vehicle)}',
        f'SO-TAD nearest-pair proxies: {len(sotad_nearest)}',
        f'SO-TAD closing-pair proxies: {len(sotad_closing)}',
        f'SO-TAD positives without valid proxy pair: {len(no_pair)}',
        f'VisDrone valid vehicle tracks: {len(vis_vehicle)}',
        '',
        '1) GPT vs SO-TAD compares GPT core A/B pair to SO-TAD proxy pairs.',
        '2) GPT vs VisDrone compares ALL valid generated vehicles, including background traffic.',
        '3) GPT A/B-only vehicle statistics are also saved for backward comparison with the old 300-sample experiment.',
        '4) All cross-dataset metrics are recomputed from common cx,cy,w,h only.',
        '5) Stored feature[5] is not directly compared because SO-TAD and VisDrone use different aspect preprocessing.',
        '6) Stored motion channels 6..10 are not directly compared.',
        '7) SO-TAD pair selections are proxies, not ground-truth accident-pair IDs.'
    ]
    (out / 'AUDIT_REPORT.txt').write_text('\n'.join(report), encoding='utf-8')

    print('\nDONE. Output:', out)
    print('GPT A/B pair rows:', len(gpt_pair))
    print('GPT core vehicle tracks:', len(gpt_core_vehicle))
    print('GPT all vehicle tracks:', len(gpt_all_vehicle))
    print('Use pair_metric_summary.csv for GPT-vs-SO-TAD.')
    print('Use vehicle_metric_summary.csv for GPT-vs-VisDrone.')
    print('Use *_by_scenario.csv for the final MNS/SDC/CC table.')


if __name__ == '__main__':
    main()

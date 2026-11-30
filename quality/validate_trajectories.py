#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, math
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

EXPECTED_T = 20
EPS = 1e-9
ABS_TELEPORT_THRESHOLD = 0.08
REL_TELEPORT_FACTOR = 5.0

MNS_MIN_A_TO_B_DISP_RATIO = 5.0
MNS_MIN_CLOSING_RATIO = 0.30
SDC_MAX_DIRECTION_ANGLE_DEG = 10.0
SDC_MIN_CLOSING_RATIO = 0.25
CC_MIN_ANGLE_DEG = 50.0
CC_MAX_ANGLE_DEG = 140.0
CC_MIN_CLOSING_RATIO = 0.40
MNS_COLLISION_RANGE = (16, 19)
SDC_COLLISION_RANGE = (11, 19)
CC_COLLISION_RANGE = (11, 19)


def bbox_overlap(a, b):
    return (abs(a['x']-b['x']) <= (a['w']+b['w'])/2 and
            abs(a['y']-b['y']) <= (a['h']+b['h'])/2)


def bbox_iou(a, b):
    ax1, ay1 = a['x']-a['w']/2, a['y']-a['h']/2
    ax2, ay2 = a['x']+a['w']/2, a['y']+a['h']/2
    bx1, by1 = b['x']-b['w']/2, b['y']-b['h']/2
    bx2, by2 = b['x']+b['w']/2, b['y']+b['h']/2
    ix1, iy1 = max(ax1,bx1), max(ay1,by1)
    ix2, iy2 = min(ax2,bx2), min(ay2,by2)
    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
    inter = iw*ih
    union = a['w']*a['h'] + b['w']*b['h'] - inter
    return 0.0 if union <= 0 else inter/union


def positions(v):
    return np.array([[f['x'], f['y']] for f in v], dtype=float)


def speeds(v):
    p = positions(v)
    return np.linalg.norm(np.diff(p, axis=0), axis=1)


def accel_magnitudes(v):
    p = positions(v)
    vel = np.diff(p, axis=0)
    if len(vel) < 2:
        return np.array([])
    return np.linalg.norm(np.diff(vel, axis=0), axis=1)


def total_displacement(v):
    p = positions(v)
    return float(np.linalg.norm(p[-1]-p[0]))


def trajectory_length(v):
    return float(np.sum(speeds(v)))


def vector_angle_deg(v1, v2):
    v1, v2 = np.asarray(v1,float), np.asarray(v2,float)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < EPS or n2 < EPS:
        return np.nan
    c = np.clip(np.dot(v1,v2)/(n1*n2), -1, 1)
    return float(np.degrees(np.arccos(c)))


def overall_direction(v, end_frame):
    p = positions(v)
    end_frame = max(1, min(end_frame, len(v)-1))
    return p[end_frame]-p[0]


def max_direction_deviation(v, end_frame):
    p = positions(v)
    end_frame = max(1, min(end_frame, len(v)-1))
    ov = p[end_frame]-p[0]
    vals = []
    for s in np.diff(p[:end_frame+1], axis=0):
        a = vector_angle_deg(s, ov)
        if not np.isnan(a): vals.append(a)
    return max(vals) if vals else np.nan


def detect_teleport(v):
    sp = speeds(v)
    if len(sp)==0: return False,0.0,0.0
    mx, med = float(sp.max()), float(np.median(sp))
    ratio = mx/max(med,EPS)
    flag = mx > ABS_TELEPORT_THRESHOLD and ratio > REL_TELEPORT_FACTOR
    return flag, mx, ratio


def pair_distance_metrics(seq):
    A, B = positions(seq['vehicle_A']), positions(seq['vehicle_B'])
    d = np.linalg.norm(A-B, axis=1)
    cf = seq['collision_frame']
    pre = d[:cf+1]
    dif = np.diff(pre)
    return {
        'start_center_distance': float(pre[0]),
        'collision_center_distance': float(pre[-1]),
        'min_center_distance_precontact': float(pre.min()),
        'min_distance_frame_precontact': int(np.argmin(pre)),
        'closing_ratio': float((pre[0]-pre[-1])/max(pre[0],EPS)),
        'precontact_decreasing_steps': int(np.sum(dif<0)),
        'precontact_nondecreasing_steps': int(np.sum(dif>=0)),
        'precontact_monotonic_fraction': float(np.mean(dif<0)) if len(dif) else np.nan,
    }


def collision_metrics(seq):
    A,B = seq['vehicle_A'], seq['vehicle_B']
    cf = seq['collision_frame']
    ov = [bbox_overlap(A[t],B[t]) for t in range(EXPECTED_T)]
    first = next((i for i,x in enumerate(ov) if x), None)
    return {
        'first_contact_frame': first,
        'collision_match': first == cf,
        'declared_overlap': ov[cf],
        'precontact_overlap': any(ov[:cf]) if cf>0 else False,
        'collision_iou': bbox_iou(A[cf],B[cf]),
        'postcontact_overlap_fraction': float(np.mean(ov[cf:])),
    }


def approximate_ttc(seq):
    A,B = positions(seq['vehicle_A']), positions(seq['vehicle_B'])
    cf = seq['collision_frame']
    if cf < 2: return np.nan
    va,vb = np.diff(A,axis=0), np.diff(B,axis=0)
    vals=[]
    for t in range(max(1,cf-5), cf):
        r = B[t]-A[t]
        dist = np.linalg.norm(r)
        if dist < EPS: continue
        rv = vb[t-1]-va[t-1]
        cs = -float(np.dot(r,rv))/dist
        if cs > EPS: vals.append(dist/cs)
    return float(np.median(vals)) if vals else np.nan


def validate_structure(seq):
    reasons=[]
    req={'sequence_id','scenario_type','collision_frame','vehicle_A','vehicle_B'}
    miss=req-set(seq)
    if miss: return False,[f"missing_seq_keys:{','.join(sorted(miss))}"]
    for name in ['vehicle_A','vehicle_B']:
        v=seq[name]
        if not isinstance(v,list): reasons.append(f'{name}_not_list'); continue
        if len(v)!=EXPECTED_T: reasons.append(f'{name}_frame_count={len(v)}')
        ts=[]
        for i,f in enumerate(v):
            if not isinstance(f,dict): reasons.append(f'{name}_frame_{i}_not_dict'); continue
            m={'t','x','y','w','h'}-set(f)
            if m: reasons.append(f"{name}_frame_{i}_missing:{','.join(sorted(m))}")
            else: ts.append(f['t'])
        if len(ts)==EXPECTED_T and ts != list(range(EXPECTED_T)):
            reasons.append(f'{name}_invalid_t_index')
    cf=seq['collision_frame']
    if not isinstance(cf,int) or not (0<=cf<EXPECTED_T): reasons.append('collision_frame_invalid')
    return len(reasons)==0,reasons


def validate_numeric(seq):
    reasons=[]
    for name in ['vehicle_A','vehicle_B']:
        for f in seq[name]:
            for k in ['x','y','w','h']:
                if not isinstance(f[k],(int,float)) or not np.isfinite(f[k]):
                    reasons.append(f'{name}_{k}_nonfinite_t{f["t"]}')
            if not (0<=f['x']<=1): reasons.append(f'{name}_x_out_t{f["t"]}')
            if not (0<=f['y']<=1): reasons.append(f'{name}_y_out_t{f["t"]}')
            if not (0<f['w']<=1): reasons.append(f'{name}_w_invalid_t{f["t"]}')
            if not (0<f['h']<=1): reasons.append(f'{name}_h_invalid_t{f["t"]}')
            if f['x']-f['w']/2<0 or f['x']+f['w']/2>1: reasons.append(f'{name}_bbox_x_out_t{f["t"]}')
            if f['y']-f['h']/2<0 or f['y']+f['h']/2>1: reasons.append(f'{name}_bbox_y_out_t{f["t"]}')
    return len(reasons)==0,reasons


def scenario_metrics_and_rules(seq):
    sc, cf = seq['scenario_type'], seq['collision_frame']
    A,B=seq['vehicle_A'],seq['vehicle_B']
    spA,spB=speeds(A),speeds(B)
    accA,accB=accel_magnitudes(A),accel_magnitudes(B)
    dispA,dispB=total_displacement(A),total_displacement(B)
    angle=vector_angle_deg(overall_direction(A,cf), overall_direction(B,cf))
    pdm=pair_distance_metrics(seq)
    cr=pdm['closing_ratio']
    reasons=[]; ok=True
    if sc=='moving_to_nearly_static':
        if dispA/max(dispB,EPS) < MNS_MIN_A_TO_B_DISP_RATIO:
            ok=False; reasons.append('MNS_A_to_B_disp_ratio_too_small')
        if cr < MNS_MIN_CLOSING_RATIO:
            ok=False; reasons.append('MNS_closing_ratio_too_small')
        if not (MNS_COLLISION_RANGE[0] <= cf <= MNS_COLLISION_RANGE[1]):
            ok=False; reasons.append('MNS_collision_frame_outside_expected_range')
    elif sc=='same_direction_closing':
        if np.isnan(angle) or angle > SDC_MAX_DIRECTION_ANGLE_DEG:
            ok=False; reasons.append('SDC_direction_angle_too_large')
        if float(np.mean(spB)) <= float(np.mean(spA)):
            ok=False; reasons.append('SDC_rear_not_faster_than_front')
        if cr < SDC_MIN_CLOSING_RATIO:
            ok=False; reasons.append('SDC_closing_ratio_too_small')
        if not (SDC_COLLISION_RANGE[0] <= cf <= SDC_COLLISION_RANGE[1]):
            ok=False; reasons.append('SDC_collision_frame_outside_expected_range')
    elif sc=='crossing_conflict':
        if np.isnan(angle) or not (CC_MIN_ANGLE_DEG <= angle <= CC_MAX_ANGLE_DEG):
            ok=False; reasons.append('CC_direction_angle_outside_range')
        if cr < CC_MIN_CLOSING_RATIO:
            ok=False; reasons.append('CC_closing_ratio_too_small')
        if not (CC_COLLISION_RANGE[0] <= cf <= CC_COLLISION_RANGE[1]):
            ok=False; reasons.append('CC_collision_frame_outside_expected_range')
    else:
        ok=False; reasons.append('unknown_scenario_type')
    m={
        'disp_A':dispA,'disp_B':dispB,'disp_A_to_B_ratio':dispA/max(dispB,EPS),
        'traj_length_A':trajectory_length(A),'traj_length_B':trajectory_length(B),
        'mean_speed_A':float(np.mean(spA)),'mean_speed_B':float(np.mean(spB)),
        'max_speed_A':float(np.max(spA)),'max_speed_B':float(np.max(spB)),
        'speed_std_A':float(np.std(spA)),'speed_std_B':float(np.std(spB)),
        'mean_acc_A':float(np.mean(accA)) if len(accA) else np.nan,
        'mean_acc_B':float(np.mean(accB)) if len(accB) else np.nan,
        'max_acc_A':float(np.max(accA)) if len(accA) else np.nan,
        'max_acc_B':float(np.max(accB)) if len(accB) else np.nan,
        'trajectory_angle_deg':angle,
        'max_direction_dev_A_deg':max_direction_deviation(A,cf),
        'max_direction_dev_B_deg':max_direction_deviation(B,cf),
        'approx_ttc_frames':approximate_ttc(seq)
    }
    m.update(pdm)
    return ok,reasons,m


def looks_like_sequence(x):
    return isinstance(x,dict) and 'sequence_id' in x and 'vehicle_A' in x and 'vehicle_B' in x


def extract_sequences(obj):
    if looks_like_sequence(obj): return [obj]
    if isinstance(obj,list): return [x for x in obj if looks_like_sequence(x)]
    if isinstance(obj,dict):
        for k in ['sequences','data','items']:
            if isinstance(obj.get(k),list): return [x for x in obj[k] if looks_like_sequence(x)]
    return []


def validate_one(fp,seq):
    row={'source_file':str(fp),'sequence_id':seq.get('sequence_id',''),'scenario_type':seq.get('scenario_type',''),'collision_frame':seq.get('collision_frame',np.nan)}
    fails=[]; warns=[]
    fmt,rs=validate_structure(seq); row['format_pass']=fmt; fails.extend(rs)
    if not fmt:
        row.update({'physical_pass':False,'collision_pass':False,'scenario_pass':False,'final_pass':False,'fail_reasons':';'.join(fails),'warnings':''})
        return row
    num,rs=validate_numeric(seq); row['numeric_pass']=num; fails.extend(rs)
    ta,msa,jra=detect_teleport(seq['vehicle_A']); tb,msb,jrb=detect_teleport(seq['vehicle_B'])
    row.update({'teleport_A':ta,'teleport_B':tb,'max_step_A':msa,'max_step_B':msb,'jump_ratio_A':jra,'jump_ratio_B':jrb})
    row['physical_pass']=num and not ta and not tb
    if ta: fails.append('vehicle_A_possible_teleport')
    if tb: fails.append('vehicle_B_possible_teleport')
    cm=collision_metrics(seq); row.update(cm)
    row['collision_pass']=cm['collision_match'] and cm['declared_overlap'] and not cm['precontact_overlap']
    if not cm['collision_match']: fails.append('collision_frame_mismatch')
    if not cm['declared_overlap']: fails.append('declared_collision_no_bbox_contact')
    if cm['precontact_overlap']: fails.append('bbox_overlap_before_declared_collision')
    scok,rs,m=scenario_metrics_and_rules(seq); row.update(m); row['scenario_pass']=scok; fails.extend(rs)
    if row.get('precontact_monotonic_fraction',0)>=0.999: warns.append('strictly_monotonic_approach')
    if row.get('collision_iou',0)<0.001: warns.append('very_small_collision_iou')
    if cm['postcontact_overlap_fraction']<0.5: warns.append('low_postcontact_overlap_fraction')
    row['final_pass']=row['format_pass'] and row['physical_pass'] and row['collision_pass'] and row['scenario_pass']
    row['fail_reasons']=';'.join(dict.fromkeys(fails)); row['warnings']=';'.join(dict.fromkeys(warns))
    return row


def make_summary(df):
    rows=[]
    for sc,g in df.groupby('scenario_type',dropna=False):
        rows.append({'scenario_type':sc,'generated':len(g),'format_pass':int(g['format_pass'].sum()),'physical_pass':int(g['physical_pass'].sum()),'collision_pass':int(g['collision_pass'].sum()),'scenario_pass':int(g['scenario_pass'].sum()),'final_retained':int(g['final_pass'].sum()),'retention_rate':float(g['final_pass'].mean())})
    rows.append({'scenario_type':'ALL','generated':len(df),'format_pass':int(df['format_pass'].sum()),'physical_pass':int(df['physical_pass'].sum()),'collision_pass':int(df['collision_pass'].sum()),'scenario_pass':int(df['scenario_pass'].sum()),'final_retained':int(df['final_pass'].sum()),'retention_rate':float(df['final_pass'].mean())})
    return pd.DataFrame(rows)


def make_statistics(df):
    metrics=['disp_A','disp_B','disp_A_to_B_ratio','traj_length_A','traj_length_B','mean_speed_A','mean_speed_B','max_speed_A','max_speed_B','speed_std_A','speed_std_B','mean_acc_A','mean_acc_B','max_acc_A','max_acc_B','start_center_distance','collision_center_distance','min_center_distance_precontact','closing_ratio','trajectory_angle_deg','max_direction_dev_A_deg','max_direction_dev_B_deg','approx_ttc_frames','collision_iou','precontact_monotonic_fraction']
    rows=[]
    for sc,g in df.groupby('scenario_type',dropna=False):
        for m in metrics:
            if m not in g: continue
            x=pd.to_numeric(g[m],errors='coerce').dropna()
            if len(x)==0: continue
            rows.append({'scenario_type':sc,'metric':m,'n':len(x),'mean':x.mean(),'std':x.std(ddof=0),'min':x.min(),'p25':x.quantile(.25),'median':x.median(),'p75':x.quantile(.75),'p95':x.quantile(.95),'max':x.max()})
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input_dir',default='.',help='JSON folder; scanned recursively')
    ap.add_argument('--output_dir',default='./validation_output',help='Output folder')
    args=ap.parse_args()
    inp=Path(args.input_dir).resolve(); out=Path(args.output_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
    files=sorted(inp.rglob('*.json'))
    loaded=[]; file_errors=[]
    for fp in files:
        try:
            with open(fp,'r',encoding='utf-8') as f: obj=json.load(f)
            seqs=extract_sequences(obj)
            if not seqs: file_errors.append((str(fp),'no_sequence_objects_found'))
            for s in seqs: loaded.append((fp,s))
        except Exception as e:
            file_errors.append((str(fp),f'{type(e).__name__}: {e}'))
    if not loaded:
        print('No valid sequences found.'); return
    id_files=defaultdict(list)
    for fp,s in loaded: id_files[str(s.get('sequence_id',''))].append(str(fp))
    dup=[]; dup_ids=set()
    for sid,fps in id_files.items():
        if sid and len(fps)>1:
            dup_ids.add(sid); dup.append({'sequence_id':sid,'count':len(fps),'source_files':' | '.join(fps)})
    pd.DataFrame(dup,columns=['sequence_id','count','source_files']).to_csv(out/'duplicate_sequence_ids.csv',index=False,encoding='utf-8-sig')
    seen=set(); unique=[]
    for fp,s in loaded:
        sid=str(s.get('sequence_id',''))
        if sid and sid in seen: continue
        if sid: seen.add(sid)
        unique.append((fp,s))
    results=[validate_one(fp,s) for fp,s in unique]
    df=pd.DataFrame(results).sort_values(['scenario_type','sequence_id']).reset_index(drop=True)
    df.to_csv(out/'validation_results.csv',index=False,encoding='utf-8-sig')
    df[~df['final_pass']].to_csv(out/'failed_sequences.csv',index=False,encoding='utf-8-sig')
    summary=make_summary(df); summary.to_csv(out/'summary.csv',index=False,encoding='utf-8-sig')
    make_statistics(df).to_csv(out/'dataset_statistics.csv',index=False,encoding='utf-8-sig')
    lines=['LLM TRAJECTORY VALIDATION REPORT','='*60,f'Input: {inp}',f'JSON files: {len(files)}',f'Loaded sequences: {len(loaded)}',f'Unique validated: {len(df)}',f'Duplicate IDs: {len(dup_ids)}',f'File errors: {len(file_errors)}','',summary.to_string(index=False),'','Failed sequence IDs:']
    failed=df[~df['final_pass']]
    if len(failed)==0: lines.append('None')
    else:
        for _,r in failed.iterrows(): lines.append(f"{r['sequence_id']} | {r['scenario_type']} | {r['fail_reasons']}")
    if file_errors:
        lines += ['', 'File errors:'] + [f'{a} -> {b}' for a,b in file_errors]
    (out/'validation_report.txt').write_text('\n'.join(lines),encoding='utf-8')
    print(summary.to_string(index=False))
    print(f'\nOutput: {out}')

if __name__=='__main__':
    main()

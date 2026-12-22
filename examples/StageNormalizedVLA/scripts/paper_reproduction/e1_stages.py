import argparse
from pathlib import Path
from collections import Counter,defaultdict
import json,csv
import numpy as np
from starVLA.dataloader.stage_annotations import StageAnnotationIndex
base=(Path(__file__).resolve().parents[4] / 'playground')
parser = argparse.ArgumentParser(description="E1 training annotations, independent of policy budget")
parser.add_argument("--suite", choices=("libero_spatial", "libero_object"))
args = parser.parse_args()
datasets = base / "Datasets"
if args.suite:
    out = base / "evaluations/e1-stages" / args.suite
    dirs = [datasets / "LEROBOT_LIBERO_DATA" / f"{args.suite}_no_noops_1.0.0_lerobot"]
else:
    out = base / "evaluations/paper-15k-1b7e827/e1-stages"
    dirs = [datasets / "LEROBOT_LIBERO_DATA" / f"libero_{suite}_no_noops_1.0.0_lerobot" for suite in ("10", "goal")]
    dirs.extend(datasets / "LEROBOT_RLBENCH_DATA" / ("rlbench_" + name)
                for name in ("plug_charger_in_power_supply", "stack_blocks", "pick_and_lift"))
out.mkdir(parents=True, exist_ok=True)
rows=[]
hist=[]
totals=[]
def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
for path in dirs:
    meta=path/'meta'
    if (meta/'episodes.jsonl').exists():
        lengths={r['episode_index']:r['length'] for r in records(meta/'episodes.jsonl')}
    else:
        lengths={r['trajectory_id']:r['num_steps'] for r in records(meta/'stage_video_manifest.jsonl')}
    info=json.loads((meta/'info.json').read_text())
    assert len(lengths)==info['total_episodes'] and sum(lengths.values())==info['total_frames'],path
    idx=StageAnnotationIndex(records(meta/'stage_annotations.jsonl'),dataset_name=path.name)
    all_steps=((i,t) for i,n in lengths.items() for t in range(n))
    eligible=idx.matched_steps(all_steps,lengths,32)
    durations=defaultdict(list)
    offsets=defaultdict(list)
    last={}
    for a in idx.annotations():
        i=int(a.trajectory_id)
        assert last.get(i,-1)<a.start<=a.end<lengths[i],(path,a)
        last[i]=a.end
        for key in ['all',a.stage_name]:
            durations[key].append(a.end-a.start+1)
    assert set(last)==set(lengths)
    for i,t in eligible:
        a=idx.lookup(i,t)
        for key in ['all',a.stage_name]:
            offsets[key].append(a.end-t)
    for key in sorted(durations):
        d=durations[key]
        q1,median,q3=np.percentile(d,[25,50,75])
        z=np.array(offsets[key])
        r=dict(dataset=path.name,stage=key,segments=len(d),duration_q1=q1,duration_median=median,
               duration_q3=q3,iqr=q3-q1,eligible_frames=len(z))
        for h in (4,8,16,32):
            r[f'h{h}_cross_pct']=round(100*float((z<h).mean()),4) if len(z) else None
        rows.append(r)
        for offset,n in sorted(Counter(offsets[key]).items()):
            hist.append(dict(dataset=path.name,stage=key,endpoint_offset=offset,frames=n))
        if key=='all':
            print(r,flush=True)
    total=sum(lengths.values())
    totals.append(dict(dataset=path.name,trajectories=len(lengths),frames=total,annotated_frames=sum(durations['all']),
                       eligible_frames=len(eligible),eligible_pct=round(100*len(eligible)/total,4)))
    print(totals[-1],flush=True)
for filename,items in [('coverage',totals),('stage_duration_crossing',rows),('endpoint_offsets',hist)]:
    with (out/(filename+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
(out/'README.md').write_text("""# E1 training corpus statistics

Stage duration in frames includes both endpoints. Quartiles use linear interpolation across annotated segments.
The common eligible frames use StageAnnotationIndex.matched_steps with max horizon 32.
A fixed target crosses a boundary when t + H exceeds the current segment end.
The endpoint offset histogram counts end - t on the same eligible frames.
These are unweighted dataset counts before sampler resampling. The all rows pool all stages.
""")

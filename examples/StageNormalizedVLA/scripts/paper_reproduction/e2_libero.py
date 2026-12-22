"""Compute E2 on completed seed pairs. Sample training seeds, then paired reset IDs within each task."""
from pathlib import Path
import csv
import json
import numpy as np
from examples.StageNormalizedVLA.experiments.compare_rollouts import load_episodes, paired_rows
root = (Path(__file__).resolve().parents[4] / 'playground') / 'evaluations' / 'paper-15k-1b7e827'
out = root / 'e2-paired'
out.mkdir(exist_ok=True)
B = 20000
for suite in ['libero_10','libero_goal']:
    rng = np.random.default_rng(20261221)
    tasks = None
    blocks, seeds, rows, choices = [], [], [], {}
    for s in (42,43):
        hs = (4,8,16) if (suite,s)==('libero_goal',42) else (4,8,16,32)
        scores = {}
        for h in hs:
            val=load_episodes(root / f'{suite}_fixed_h{h}_s{s}' / 'val')
            assert len(val)==100 and {k[-1] for k in val}==set(range(10))
            scores[h]=sum(r['success'] for r in val.values())
        best=max(scores,key=scores.get)
        choices[s]={'validation_successes':scores,'best_h':best}
        fixed=load_episodes(root / f'{suite}_fixed_h{best}_s{s}' / 'test')
        end=load_episodes(root / f'{suite}_endpoint_s{s}' / 'test')
        paired=list(paired_rows(fixed,end))
        assert len(paired)==10 and all(r['pairs']==40 for r in paired)
        names=sorted(r['task'] for r in paired)
        if tasks is None:
            tasks=names
        assert tasks==names
        for r in paired:
            rows.append(dict(train_seed=s,horizon=best,**r))
        arrays=[]
        for name in tasks:
            keys=sorted(k for k in fixed if k[2]==name)
            assert [k[-1] for k in keys]==list(range(10,50))
            assert all(k[1]==suite and k[3]==7 for k in keys)
            arrays.append([[int(fixed[k]['success']),int(end[k]['success'])] for k in keys])
        blocks.append(arrays)
        seeds.append(s)
    x=np.array(blocks,dtype=np.int32)
    delta=x[...,1]-x[...,0]
    # Same 40 reset IDs for each model and training seed. Preserve this pairing.
    sims=np.empty(B)
    for start in range(0,B,500):
        idx=rng.integers(len(seeds),size=(500,len(seeds)))
        averaged=delta[idx].mean(axis=1)
        resets=rng.integers(40,size=averaged.shape)
        sims[start:start+500]=100*np.take_along_axis(averaged,resets,axis=2).mean(axis=(1,2))
    result=dict(suite=suite,training_seeds=seeds,validation=choices,paired_trials=int(delta.size),
                fixed_successes=int(x[...,0].sum()),endpoint_successes=int(x[...,1].sum()),
                fixed_only=int((delta==-1).sum()),endpoint_only=int((delta==1).sum()),
                fixed_pct=round(100*x[...,0].mean(),4),endpoint_pct=round(100*x[...,1].mean(),4),
                delta_pp=round(100*delta.mean(),4),ci95_pp=np.percentile(sims,[2.5,97.5]).round(4).tolist(),
                bootstrap_samples=B,bootstrap_seed=20261221,
                method='Equal task weights. Resample training seeds, then paired reset IDs within task shared across sampled seeds. Percentile CI.',
                provisional=len(seeds)<3)
    base=out/(suite+'-'+'-'.join(map(str,seeds)))
    base.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    with base.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result))

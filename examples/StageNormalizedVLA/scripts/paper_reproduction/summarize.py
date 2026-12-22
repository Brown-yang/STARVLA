"""Summarize a single training budget after strict rollout pairing."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from examples.StageNormalizedVLA.experiments.compare_rollouts import load_episodes, paired_rows

base = (Path(__file__).resolve().parents[4] / 'playground')
tag = 'paper-5k-1b7e827'
out = base / 'evaluations' / tag / 'e2-paired'

def calculate(root, suite, seed, h, runs):
    rl = suite == 'rlbench_contact_rich'
    count = 20 if rl else 40
    def load(variant):
        name = f'{suite}_{variant}_s{seed}'
        data = load_episodes(root / name / 'test')
        expected = runs / name / 'final_model' / 'pytorch_model.pt'
        if any(Path(row['checkpoint']).resolve() != expected for row in data.values()):
            raise ValueError('Checkpoint mismatch: '+name)
        return data
    fixed, endpoint = load(f'fixed_h{h}'), load('endpoint')
    rows = list(paired_rows(fixed, endpoint))
    if len(rows) != (2 if rl else 10):
        raise ValueError('Unexpected task count')
    diff = []
    for task in rows:
        keys = sorted(k for k in fixed if k[2] == task['task'])
        if [k[-1] for k in keys] != list(range(10,10+count)) or any(k[-2]!=7 for k in keys):
            raise ValueError('Unexpected test episode indices or seed')
        diff.append([int(endpoint[k]['success'])-int(fixed[k]['success']) for k in keys])
    x = np.asarray(diff)
    rng = np.random.default_rng(20261222)
    samples = np.empty(20000)
    for i in range(0,len(samples),500):
        indices = rng.integers(0,count,(500,*x.shape))
        samples[i:i+500] = 100*np.take_along_axis(x[None,:,:],indices,axis=2).mean(axis=(1,2))
    result = {k:sum(row[k] for row in rows) for k in
              ['pairs','fixed_successes','endpoint_successes','fixed_only','endpoint_only']}
    result.update(suite=suite, training_seed=seed, selected_h=h,
                  fixed_pct=100*result['fixed_successes']/x.size,
                  endpoint_pct=100*result['endpoint_successes']/x.size,
                  delta_pp=round(100*x.mean(),4), ci95_pp=np.percentile(samples,[2.5,97.5]).round(4).tolist(),
                  bootstrap_samples=20000,bootstrap_seed=20261222,
                  method='Single training seed. Equal task weights, paired resampling of reset IDs within each task. No between-seed uncertainty.')
    return result,rows

def main():
    from examples.StageNormalizedVLA.experiments.train_paper import EXTRA_LIBERO
    from examples.StageNormalizedVLA.scripts.paper_reproduction import libero_extra
    original = ('libero_10', 'libero_goal', 'rlbench_contact_rich')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=(*original, *EXTRA_LIBERO))
    parser.add_argument('--steps', type=int, choices=(5000, 15000), default=5000)
    args = parser.parse_args()
    if args.steps == 15000 and args.suite in original:
        parser.error('Use e2_libero.py for the original 15k cohorts')
    for suite in EXTRA_LIBERO:
        if args.suite == suite:
            libero_extra.summarize(base, suite, args.steps)
            return
        if not args.suite:
            root = out.parent if args.steps == 5000 else base / 'evaluations/paper-15k-extra'
            seeds = (44,) if args.steps == 5000 else (42, 43)
            if all((root / f'{suite}_s{s}_paired.csv').is_file() for s in seeds):
                libero_extra.summarize(base, suite, args.steps)
    if args.steps == 15000:
        return
    for suite in ([args.suite] if args.suite else original):
        root = out.parent
        if suite == 'rlbench_contact_rich':
            root = root / 'rlbench-v2'
        paired = root / f'{suite}_s44_paired.csv'
        final = out / f'{suite}-44.json'
        if final.exists() or not paired.is_file() or not paired.stat().st_size:
            continue
        plan = json.loads((root / f'{suite}_s44_selection.json').read_text())
        if (plan['suite'],plan['training_seed'],plan['max_train_steps']) != (suite,44,5000):
            raise ValueError('Different training protocol')
        h = plan['selected_h']
        runs = base / 'Checkpoints' / tag
        recipes = [json.loads((runs/f'{suite}_{v}_s44'/'paper_recipe.json').read_text())
                   for v in (f'fixed_h{h}','endpoint')]
        if any(r['trainer.max_train_steps'] != 5000 or r['seed'] != 44 for r in recipes) or len({r['trainer.pretrained_checkpoint'] for r in recipes}) != 1:
            raise ValueError('Budget, seed or shared BC mismatch')
        result, rows = calculate(root, suite, 44, h, runs)
        with paired.open() as fp:
            if list(csv.DictReader(fp)) != [{k:str(v) for k,v in row.items()} for row in rows]:
                raise ValueError('Paired CSV does not match episode records')
        result.update(max_train_steps=5000, shared_bc=Path(recipes[0]['trainer.pretrained_checkpoint']).name,
                      validation_successes=plan['validation_successes'], paired_csv=str(paired.relative_to(base)))
        out.mkdir(exist_ok=True)
        tmp = final.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,indent=2)+'\n')
        tmp.replace(final)
        print(final,flush=True)

if __name__=='__main__':
    main()

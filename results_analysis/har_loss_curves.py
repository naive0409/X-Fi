"""har_loss_curves.py — HAR 侧逐 epoch loss 曲线抽取（SSL 预训 + CE 下游）。

SSL（JEPA 预训）：
  train_log.csv → 逐 epoch train/val loss + val explained var；
  ssl_loss_tvt/{tag}.json → 快照 epoch 的 test loss（pc/none 有；mat8 无快照缺）。
CE（下游 probe/条件化臂）：
  har_eval_results/<run>/events.* → 合并 Loss/train 逐 epoch 曲线
  （多事件文件按文件序后写覆盖）；HAR95aug 无日志（缺）；C5 的 train 曲线
  含对比项（口径注记）。
标度曲线：scaling_curves/*.json → 快照 probe acc（pc/none）。

输出：har_loss_curves.json
用法（xfi）：python har_loss_curves.py
"""
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
XRF = os.path.join(HERE, '..', 'XRF55_HAR')
RUNS = os.path.join(XRF, 'har_eval_results')
CKPTS = os.path.join(XRF, 'pc_checkpoints')

sys.path.insert(0, HERE)
from compute_probs import ARMS                                       # noqa: E402


def tb_curve(run_dir, tag='Loss/train'):
    "run 目录 tfevents → 逐 step 曲线（多事件文件按文件名序合并，后写覆盖）。"
    from tensorboard.backend.event_processing.event_accumulator import \
        EventAccumulator
    merged = {}
    files = sorted(glob.glob(os.path.join(run_dir, 'events.out.tfevents.*')),
                   key=lambda p: int(p.rsplit('.', 1)[1]))
    for p in files:
        ea = EventAccumulator(p, size_guidance={'scalars': 0})
        ea.Reload()
        if tag not in (ea.Tags().get('scalars') or []):
            continue
        for ev in ea.Scalars(tag):
            merged[int(ev.step)] = float(ev.value)
    steps = sorted(merged)
    return [steps, [merged[s] for s in steps]]


def main():
    out = {'ssl': {}, 'ce': {}, 'scaling': {}}

    # ---- SSL 预训逐 epoch（train_log.csv）
    for tag, d in [('PCv3har', 'PC_v3har'), ('PCv3har_none', 'PC_v3har_none'),
                   ('PCv3har_mat8', 'PC_v3har_mat8')]:
        p = os.path.join(CKPTS, d, 'train_log.csv')
        if not os.path.exists(p):
            continue
        rows = {}
        with open(p) as f:
            for r in csv.DictReader(f):
                ep = int(float(r['epoch']))
                rows[ep] = {'train': round(float(r['loss']), 6),
                            'val': round(float(r['val_loss']), 6),
                            'val_ev': round(float(r['val_expl_var']), 5)}
        tvt = os.path.join(HERE, 'ssl_loss_tvt', f'{tag}.json')
        test_at = {}
        if os.path.exists(tvt):
            import re
            for row in json.load(open(tvt))['rows']:
                m = re.search(r'epoch_(\d+)', row['snapshot'])
                ep = int(m.group(1)) if m else 60
                test_at[ep] = {'loss': row['test']['loss'],
                               'ev': row['test']['ev']}
        eps = sorted(rows)
        out['ssl'][tag] = {
            'epochs': eps,
            'train': [rows[e]['train'] for e in eps],
            'val': [rows[e]['val'] for e in eps],
            'val_ev': [rows[e]['val_ev'] for e in eps],
            'test_at_snapshot': {str(k): v for k, v in sorted(test_at.items())},
            'has_snapshots': bool(glob.glob(os.path.join(CKPTS, d,
                                                         'epoch_*.pth')))}

    # ---- CE 下游逐 epoch（tfevents 合并；同臂多 run 取逐 epoch 均值）
    for split, arms in ARMS.items():
        out['ce'][split] = {}
        for arm, runs in arms.items():
            per_run = {}
            for run in runs:
                steps, vals = tb_curve(os.path.join(RUNS, run))
                if steps:
                    per_run[run] = {'steps': steps, 'loss': vals}
            if not per_run:
                out['ce'][split][arm] = {'runs': {}, 'mean': None}
                continue
            max_ep = max(max(d['steps']) for d in per_run.values())
            mean = []
            for ep in range(1, max_ep + 1):
                vs = [d['loss'][d['steps'].index(ep)] for d in per_run.values()
                      if ep in d['steps']]
                mean.append(round(sum(vs) / len(vs), 6) if vs else None)
            out['ce'][split][arm] = {'runs': per_run,
                                     'mean': {'epochs': list(range(1, max_ep + 1)),
                                              'loss': mean},
                                     'n_runs': len(per_run)}

    # ---- 标度曲线（快照 probe acc）
    for tag in ['PCv3har', 'PCv3har_none']:
        p = os.path.join(HERE, 'scaling_curves', f'{tag}_prod.json')
        if os.path.exists(p):
            d = json.load(open(p))
            out['scaling'][tag] = {
                'epochs': [r['epoch'] for r in d['rows']],
                'probe_acc': [round(r['acc'], 4) for r in d['rows']],
                'probe_macro': [round(r['macro'], 4) for r in d['rows']]}

    dest = os.path.join(HERE, 'har_loss_curves.json')
    json.dump(out, open(dest, 'w'), ensure_ascii=False, indent=1)
    print('->', dest)
    for tag, d in out['ssl'].items():
        print(f"ssl {tag}: {len(d['epochs'])}ep, test@{sorted(d['test_at_snapshot'])}")
    for split in out['ce']:
        n_cur = sum(1 for a in out['ce'][split].values() if a['mean'])
        print(f"ce {split}: {n_cur}/{len(out['ce'][split])} 臂有曲线")
    print('scaling:', {k: len(v['epochs']) for k, v in out['scaling'].items()})


if __name__ == '__main__':
    main()

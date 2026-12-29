"""snapshot_probe.py — 预训快照-探针标度曲线（D97e L2：SSL loss ↔ 下游 acc）。

对预训 run 的每个 epoch 快照：跑一次下游 har_probe（冻结 encoder + 新头，
matched probe 配方），把 (快照 epoch, SSL val loss, 下游 acc/macro) 配对成
标度曲线。快照枚举自动发现 epoch_*.pth。

用法（xfi，GPU）：
  conda run -n xfi python snapshot_probe.py --pretrain-dir pc_checkpoints/PC_v3har \
      --split prod --scene-mode pc [--env-source ...] [--tag PCv3har]
输出：scaling_curves/{tag}_{split}.json + 控制台表
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, 'XRF55_HAR', 'har_eval_results')
PY = '/home/ubuntu/users/wr/miniconda3/envs/xfi/bin/python'
CFG = 'configs/sionna_har_v3_raw_rx7_recipe_matched.yaml'
RMS = '../data/har_env_pc_mat_stats_room.npz'


def ssl_val_losses(pretrain_dir):
    "train_log.csv → {epoch: val_loss}（JEPA 潜空间 SSL 验证损失）。"
    out = {}
    p = os.path.join(pretrain_dir, 'train_log.csv')
    with open(p) as f:
        for row in csv.DictReader(f):
            ep = int(float(row['epoch']))
            out[ep] = float(row['val_loss'])
    return out


def main():
    ap = argparse.ArgumentParser('预训快照-探针标度曲线')
    ap.add_argument('--pretrain-dir', required=True,
                    help='预训 run 目录（含 epoch_*.pth + train_log.csv）')
    ap.add_argument('--split', default='prod', choices=['prod', 'room'])
    ap.add_argument('--scene-mode', default='pc', choices=['pc', 'none'])
    ap.add_argument('--env-source', default=None,
                    help='pc_tx / mat6 / mat7 / mat8（需与预训 env 一致）')
    ap.add_argument('--probe-epochs', type=int, default=20)
    ap.add_argument('--seed', type=int, default=3407)
    ap.add_argument('--tag', default=None)
    args = ap.parse_args()
    tag = args.tag or os.path.basename(args.pretrain_dir.rstrip('/'))
    losses = ssl_val_losses(args.pretrain_dir)
    snaps = sorted(glob.glob(os.path.join(args.pretrain_dir, 'epoch_*.pth')),
                   key=lambda p: int(re.search(r'epoch_(\d+)', p).group(1)))
    if not snaps:
        snaps = [os.path.join(args.pretrain_dir, 'last.pth')]
    rows = []
    for snap in snaps:
        ep = int(re.search(r'epoch_(\d+)', snap).group(1)) \
            if 'epoch_' in snap else 60
        if ep not in losses:
            near = min(losses, key=lambda e: abs(e - ep))
            ep_eff = near
        else:
            ep_eff = ep
        run = f'SC_{tag}_ep{ep:03d}_{args.split}'
        res = os.path.join(RUNS, run, 'results.json')
        if not os.path.exists(res):
            cmd = [PY, 'sionna_har_v2_downstream.py', '--task', 'har',
                   '--method', 'har_probe', '--config', CFG,
                   '--split', args.split, '--scene-mode', args.scene_mode,
                   '--pretrained', snap, '--epochs', str(args.probe_epochs),
                   '--seed', str(args.seed), '--run-name', run]
            if args.env_source:
                cmd += ['--env-source', args.env_source]
            if args.split == 'room':
                cmd += ['--env-mat-stats', RMS]
            env = dict(os.environ)
            env['CUDA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES',
                                                          '0')
            subprocess.run(cmd, env=env, check=True,
                           cwd=os.path.join(ROOT, 'XRF55_HAR'),
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        r = json.load(open(res))
        rows.append({'epoch': ep, 'ssl_val_loss': losses.get(ep_eff),
                     'acc': r['accuracy'], 'macro': r['macro_acc'],
                     'snapshot': os.path.basename(snap)})
        print(f"ep{ep:03d} ssl_val_loss {losses.get(ep_eff, float('nan')):.4f} "
              f"-> probe acc {r['accuracy']:.4f} macro {r['macro_acc']:.4f}",
              flush=True)
    out = os.path.join(HERE, 'scaling_curves', f'{tag}_{args.split}.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({'pretrain_dir': args.pretrain_dir, 'split': args.split,
               'scene_mode': args.scene_mode,
               'env_source': args.env_source, 'rows': rows},
              open(out, 'w'), ensure_ascii=False, indent=1)
    print('->', out)


if __name__ == '__main__':
    main()

"""loc_loss_tvt.py — 定位 run 的 loss 曲线 + 末端 train/test loss 重评（loc 侧）。

LOCv3_* 各 run 的训练协议（pc_csi_downstream_fp.py）只在 tfevents 逐 epoch 记
train loss（SmoothL1 β=1m，批均值），结束后对 test 一次性评估；无 val 划分、
中间 epoch 无 checkpoint。本脚本：
  1. 从 tfevents 抽取逐 epoch train loss 曲线（多事件文件按文件序合并，后写覆盖）；
  2. 用 last.pth 事后重评：test 全集 SmoothL1 + 逐场景 loss/误差；
     train 分层子样（逐场景 5%，与 label_fraction 同式）train loss；
  3. 重算 mean_err 与 results.json 对账（一致性检查）；
  4. 输出 loc_loss_tvt.json 供 make_loc_xlsx.py 建表。

用法（xfi，GPU）：
  conda run -n xfi python loc_loss_tvt.py --gpu 1 \
      [--runs LOCv3_none LOCv3_pc ...] [--train-frac-sub 0.05]
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
XRF = os.path.join(ROOT, 'XRF55_HAR')
for p in (XRF,):
    if p not in sys.path:
        sys.path.insert(0, p)
EVALS = os.path.join(XRF, 'pc_eval_results')

import pc_csi_downstream_fp as fp                                    # noqa: E402
from csi_jepa.pc_data import (PCDataset, PCSceneCorpus, pc_collate,  # noqa: E402
                              stratified_subset_by_scene)
from csi_jepa.pointcloud import PatchProvider                        # noqa: E402

DEFAULT_RUNS = ['LOCv3_none', 'LOCv3_pc', 'LOCv3_onehot', 'LOCv3_mat6',
                'LOCv3_mat7', 'LOCv3_mat7_s2', 'LOCv3_interp_none',
                'LOCv3_interp_pc', 'LOCv3_interp_onehot', 'LOCv3_interp_mat6',
                'LOCv3_interp_mat7']


def train_curve(run_dir):
    "tfevents → 逐 epoch train loss（多事件文件按文件名时序合并，后写覆盖）。"
    merged = {}
    files = sorted(glob.glob(os.path.join(run_dir, 'events.out.tfevents.*')),
                   key=lambda p: int(p.rsplit('.', 1)[1]))
    for p in files:
        from tensorboard.backend.event_processing.event_accumulator import \
            EventAccumulator
        ea = EventAccumulator(p, size_guidance={'scalars': 0})
        ea.Reload()
        if 'Loss/train' not in (ea.Tags().get('scalars') or []):
            continue
        for ev in ea.Scalars('Loss/train'):
            merged[int(ev.step)] = float(ev.value)
    steps = sorted(merged)
    return [steps, [merged[s] for s in steps]]


@torch.no_grad()
def smoothl1_eval(encoder, head, loader, corpus, provider, device):
    "同训练口径的 SmoothL1(β=1m) 元素均值 + 预测/标签收集。"
    encoder.eval()
    head.eval()
    tot, n = 0.0, 0
    preds, labels, keys = [], [], []
    for batch in loader:
        csi = batch['csi'].to(device)
        s_tokens = fp.scene_tokens_for(encoder, provider, corpus, batch, device)
        z = encoder(csi, scene_tokens=s_tokens)
        pred = head(z, n_scene=encoder.n_scene_tokens)
        lab = batch['label_xy'].to(device)
        tot += F.smooth_l1_loss(pred, lab, beta=1.0,
                                reduction='sum').item()
        n += lab.numel()
        preds.append(pred.cpu().numpy())
        labels.append(lab.cpu().numpy())
        keys += batch['scene_key']
    preds = np.concatenate(preds)
    labels = np.concatenate(labels)
    return tot / n, preds, labels, keys


def euc(preds, labels):
    err = np.linalg.norm(preds - labels, axis=1)
    return {'mean_err_m': float(err.mean()),
            'median_err_m': float(np.median(err)),
            'p90_err_m': float(np.percentile(err, 90)),
            'pct_within_1m': float((err < 1.0).mean())}


def process_run(run, device, frac_sub):
    run_dir = os.path.join(EVALS, run)
    cfg = yaml.safe_load(open(os.path.join(run_dir, 'config.yaml')))
    res = json.load(open(os.path.join(run_dir, 'results.json')))
    dc = cfg['data']
    mc = cfg['model']
    # results.json 的 scene_mode 才是生效值（--scene-mode 在 config dump 之后覆盖）
    scene_mode = res['scene_mode']
    corpus = PCSceneCorpus(rooms10_root=dc.get('rooms10_root'),
                           sionna_root=dc.get('sionna_root'),
                           env_cache=dc.get('env_cache'),
                           snr_tier=dc.get('snr_tier', 20),
                           max_scenes=dc.get('max_scenes'),
                           exclude_scenes=dc.get('exclude_scenes'),
                           env_mat_dir=dc.get('env_mat_dir'),
                           env_mat_mode=dc.get('env_mat_mode', 'mat6'),
                           env_mat_stats=dc.get('env_mat_stats'))
    split_name = dc['split']
    tr_frac = (dc.get('scene_train_frac', 0.8) if split_name == 'scene'
               else dc.get('train_frac', 0.9))
    train_idx, test_idx, _ = corpus.split(split_name, train_frac=tr_frac)
    fp._ENV_CACHE.clear()               # 跨臂防材质/xyz 点云串味（同 D96c 修法）
    encoder = fp.PCSIJEPA(dim=int(mc['dim']), depth=int(mc['depth']),
                          num_heads=int(mc['num_heads']),
                          ffn_dim=int(mc['ffn_dim']),
                          dropout=float(mc.get('dropout', 0.0)),
                          scene_mode=scene_mode,
                          n_scenarios=len(corpus.scenes),
                          n_patches=int(mc.get('n_patches', 64)),
                          geo_dropout=float(mc.get('geo_dropout', 0.0)),
                          csi_channels=int(mc.get('csi_channels', 2)),
                          csi_time_steps=int(mc.get('csi_time_steps', 256)),
                          csi_patch_c=mc.get('csi_patch_c'),
                          csi_patch_t=int(mc.get('csi_patch_t', 32)),
                          pc_in_dim=int(mc.get('pc_in_dim', 3)),
                          scene_fusion=mc.get('scene_fusion', 'concat')).to(device)
    sd = torch.load(os.path.join(run_dir, 'last.pth'), map_location=device)
    encoder.load_state_dict(sd['encoder_state'])
    head = fp.LocalHead(int(mc['dim'])).to(device)
    head.load_state_dict(sd['head_state'])
    if dc.get('use_channel_stats', False) and dc.get('channel_stats_cache'):
        with np.load(dc['channel_stats_cache']) as f:
            mean = f['mean'].astype(np.float32)
            std = f['std'].astype(np.float32)
        encoder.tokenizer.set_input_stats(
            torch.as_tensor(mean).reshape(1, -1, 1).to(device),
            torch.as_tensor(std).reshape(1, -1, 1).to(device))
    provider = PatchProvider(n_patches=int(mc.get('n_patches', 64)),
                             patch_size=int(mc.get('patch_size', 32)))

    def make_loader(idx, bs, shuffle):
        return DataLoader(PCDataset(corpus, idx,
                                    cache_max_gb=dc.get('cache_max_gb', 6)),
                          batch_size=bs, shuffle=shuffle, num_workers=4,
                          collate_fn=pc_collate)

    test_loader = make_loader(test_idx, dc.get('test_batch_size', 256), False)
    sub = stratified_subset_by_scene(train_idx, frac_sub, seed=cfg['seed'] + 11)
    tr_loader = make_loader(sub, dc.get('test_batch_size', 256), False)

    test_loss, preds, labels, keys = smoothl1_eval(encoder, head, test_loader,
                                                   corpus, provider, device)
    metrics = euc(preds, labels)
    per_scene = {}
    for key in sorted(set(keys)):
        m = np.array([k == key for k in keys])
        sc_loss = float(F.smooth_l1_loss(torch.from_numpy(preds[m]),
                                         torch.from_numpy(labels[m]),
                                         beta=1.0).item())
        per_scene[key] = {'loss': sc_loss, **euc(preds[m], labels[m])}
    train_loss, _, _, _ = smoothl1_eval(encoder, head, tr_loader, corpus,
                                        provider, device)
    curve_steps, curve_loss = train_curve(run_dir)
    out = {
        'run': run, 'method': res['method'], 'scene_mode': scene_mode,
        'split': split_name, 'n_train': res['n_train'], 'n_test': res['n_test'],
        'train_curve': {'steps': curve_steps, 'loss': curve_loss},
        'final': {'train_sub_loss': train_loss, 'train_sub_n': len(sub) * 2,
                  'test_loss': test_loss, 'test_n': len(test_idx) * 2,
                  **metrics,
                  'logged_mean_err_m': res['metrics']['mean_err_m']},
        'per_scene': per_scene,
    }
    print(f"{run}: test_loss {test_loss:.4f} (logged err {metrics['mean_err_m']:.3f}"
          f" vs {res['metrics']['mean_err_m']:.3f}) train_sub {train_loss:.4f} "
          f"curve {len(curve_steps)}ep", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser('定位 loss 三口径/曲线 + 误差关系评估')
    ap.add_argument('--runs', nargs='*', default=DEFAULT_RUNS)
    ap.add_argument('--gpu', type=int, default=1)
    ap.add_argument('--train-frac-sub', type=float, default=0.05)
    args = ap.parse_args()
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available()
                          else 'cpu')
    print('device:', device, flush=True)
    rows = []
    for run in args.runs:
        rows.append(process_run(run, device, args.train_frac_sub))
    out = os.path.join(HERE, 'loc_loss_tvt.json')
    json.dump({'runs': rows}, open(out, 'w'), ensure_ascii=False, indent=1)
    print('->', out)


if __name__ == '__main__':
    main()

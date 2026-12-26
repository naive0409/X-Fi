"""eval_v3_ckpt.py — 已保存 checkpoint 的快速测试集复评（TTA / 场景错配探针）。

不训练，重建 run_dir/config.yaml 同款 corpus + PCSIJEPA + ClsHead，加载
last.pth 后在测试集（生产级 held-out，与训练完全同划分）评估：
  - base：常规测试集评估
  - tta：时间轴 roll 集成（在幅度特征 (C,300) 上 torch.roll；与先 roll 复数窗
    再取幅度等价）——对若干 shift 的 softmax 概率取平均
  - scene_perm：eval 期批内场景错配（pc token 来自批内其他样本；反捷径/点云
    内容依赖探针，同 --scene-mode shuffled 的 eval 语义）——默认重复 n_rep 次

用法（XRF55_HAR/ 下）：
  python eval_v3_ckpt.py --run-dir har_eval_results/V3HAR_scratch_db_rx7_recipe_aug
  python eval_v3_ckpt.py --run-dir ... --tta-rolls 0,3,-3,6,-6 --n-perm-rep 3
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from csi_jepa.sionna_har_v2_data import (SionnaHarV2Corpus, V2WindowDataset,
                                         sionna_har_v2_collate)
from csi_jepa.pointcloud import PCSIJEPA, PatchProvider
from sionna_har_v2_downstream import ClsHead, scene_tokens_for


@torch.no_grad()
def eval_probs(encoder, head, loader, device, provider, corpus,
               rolls=(0,), scene_perm=False, seed=0):
    "返回 (probs (N,K), labels (N,))；rolls 为时间轴 shift 列表（softmax 平均）。"
    encoder.eval()
    head.eval()
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    all_p, labels = [], []
    for batch in loader:
        csi = batch['csi'].to(device)
        perm = None
        if scene_perm:
            perm = torch.randperm(csi.size(0), device=device, generator=g)
        s_tokens = scene_tokens_for(encoder, provider, corpus, batch, device, perm)
        probs = 0.0
        for r in rolls:
            c = torch.roll(csi, shifts=int(r), dims=-1) if r else csi
            z = encoder(c, scene_tokens=s_tokens)
            out = head(z)
            probs = probs + torch.softmax(out.float(), dim=1)
        all_p.append((probs / len(rolls)).cpu().numpy())
        labels.append(batch['label'].numpy())
    return np.concatenate(all_p), np.concatenate(labels)


def summarize(probs, labels, class_names):
    preds = probs.argmax(axis=1)
    acc = float((preds == labels).mean())
    per = {}
    for ci, name in enumerate(class_names):
        m = labels == ci
        per[name] = float((preds[m] == ci).mean()) if m.sum() else float('nan')
    macro = float(np.nanmean(list(per.values())))
    return acc, macro, per


def build_from_run(run_dir, device, ckpt_name='last.pth'):
    with open(os.path.join(run_dir, 'config.yaml')) as f:
        cfg = yaml.safe_load(f)
    dc, mcg, hcg = cfg['data'], cfg['model'], cfg['har_csi']
    n_rx = int(dc.get('n_rx_used', 2))
    env_source = dc.get('env_source', 'xyz')
    corpus = SionnaHarV2Corpus(
        task='har', seq_dir=dc.get('seq_dir'), win_dir=dc.get('win_dir'),
        env_dir=dc.get('env_dir'), train_frac=dc.get('train_frac', 0.85),
        seed=cfg['seed'], delta_baseline=bool(dc.get('delta_baseline', False)),
        input_mode=dc.get('input_mode', 'raw'), awgn_snr_db=dc.get('snr_db'),
        input_repr=dc.get('input_repr', 'amp'),
        ant_mode=dc.get('ant_mode', 'all'), sc_mode=dc.get('sc_mode', 'full'),
        cache_dir=dc.get('cache_dir'), mat_dir=dc.get('mat_dir'),
        env_source=env_source, n_rx_used=n_rx,
        env_mat_stats=dc.get('env_mat_stats'))
    _, te = corpus.splits()
    test_loader = DataLoader(V2WindowDataset(corpus, te),
                             batch_size=int(dc.get('batch_size', 64)),
                             shuffle=False, num_workers=int(dc.get('num_workers', 4)),
                             collate_fn=sionna_har_v2_collate)
    head_pool = mcg.get('head_pool', 'mean')
    scene_mode = mcg.get('scene_mode', 'pc')
    build_mode = 'pc' if scene_mode == 'shuffled' else scene_mode
    channels = int(corpus.feat_channels())
    if hcg.get('grid_c'):
        patch_c = channels // int(hcg['grid_c'])
    else:
        patch_c = channels // 8
    encoder = PCSIJEPA(
        dim=int(mcg['dim']), depth=int(mcg['depth']),
        num_heads=int(mcg['num_heads']), ffn_dim=int(mcg['ffn_dim']),
        dropout=float(mcg.get('dropout', 0.0)), scene_mode=build_mode,
        n_scenarios=len(corpus.scenes), n_patches=int(mcg.get('n_patches', 64)),
        csi_channels=channels, csi_time_steps=int(hcg['time_steps']),
        csi_patch_c=patch_c, csi_patch_t=int(hcg['patch_t']),
        geo_dropout=float(mcg.get('geo_dropout', 0.0)),
        pc_in_dim={'pc_tx': 4, 'mat6': 6, 'mat7': 7, 'mat8': 8}.get(env_source, 3),
        use_cls=(head_pool == 'cls'),
        scene_fusion=mcg.get('scene_fusion', 'concat')).to(device)
    head = ClsHead(int(mcg['dim']), corpus.n_classes, pool=head_pool).to(device)
    saved = torch.load(os.path.join(run_dir, ckpt_name), map_location=device)
    encoder.load_state_dict(saved['encoder_state'])
    head.load_state_dict(saved['head_state'])
    provider = PatchProvider(n_patches=int(mcg.get('n_patches', 64)),
                             patch_size=int(mcg.get('patch_size', 32)))
    return cfg, corpus, test_loader, encoder, head, provider


def main():
    ap = argparse.ArgumentParser('saved ckpt 复评（TTA / scene-perm）')
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--ckpt', default='last.pth')
    ap.add_argument('--tta-rolls', default='0',
                    help='逗号分隔时间 roll（帧），如 0,3,-3,6,-6')
    ap.add_argument('--n-perm-rep', type=int, default=1)
    ap.add_argument('--no-base', action='store_true')
    ap.add_argument('--json-out', default=None)
    args = ap.parse_args()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    cfg, corpus, loader, encoder, head, provider = build_from_run(
        args.run_dir, device, args.ckpt)
    rolls = [float(x) for x in args.tta_rolls.split(',') if x.strip() != '']
    out = {'run_dir': args.run_dir, 'ckpt': args.ckpt,
           'tta_rolls': rolls, 'scene_perm': {}}
    if not args.no_base:
        p, y = eval_probs(encoder, head, loader, device, provider, corpus,
                          rolls=(0,), scene_perm=False)
        acc, macro, per = summarize(p, y, corpus.class_names)
        print(f'[base] acc {acc:.4f} | macro {macro:.4f}')
        out['base'] = {'acc': acc, 'macro': macro, 'per_class': per}
    if rolls and (len(rolls) > 1 or rolls[0] != 0):
        p, y = eval_probs(encoder, head, loader, device, provider, corpus,
                          rolls=rolls, scene_perm=False)
        acc, macro, per = summarize(p, y, corpus.class_names)
        print(f'[tta {rolls}] acc {acc:.4f} | macro {macro:.4f}')
        out['tta'] = {'acc': acc, 'macro': macro, 'per_class': per}
    for rep in range(args.n_perm_rep):
        p, y = eval_probs(encoder, head, loader, device, provider, corpus,
                          rolls=(0,), scene_perm=True, seed=1000 + rep)
        acc, macro, per = summarize(p, y, corpus.class_names)
        print(f'[scene-perm rep{rep}] acc {acc:.4f} | macro {macro:.4f}')
        out['scene_perm'][f'rep{rep}'] = {'acc': acc, 'macro': macro,
                                          'per_class': per}
    if args.json_out:
        with open(args.json_out, 'w') as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print('saved', args.json_out)


if __name__ == '__main__':
    main()

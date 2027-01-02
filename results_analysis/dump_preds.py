"""dump_preds.py — 对已训好的 run 导出逐样本预测（McNemar 配对检验用）。

确定性 eval（无增强、shuffle=False、cudnn.deterministic）→ 同 ckpt 预测可复现。
用法：conda run -n xfi python dump_preds.py --split prod \
        --runs HAR96_none HAR96_pc HAR96_pc_ctr HAR95_prod_mat8
输出：<run_dir>/preds.npz {labels, preds, correct}
"""
import argparse
import json
import os

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'XRF55_HAR'))

from csi_jepa.sionna_har_v2_data import (SionnaHarV2Corpus, V2WindowDataset,
                                         sionna_har_v2_collate)
from csi_jepa.pointcloud import PCSIJEPA, PatchProvider
import sionna_har_v2_downstream as _ds
from sionna_har_v2_downstream import scene_tokens_for, ClsHead

REPO = os.path.dirname(os.path.abspath(__file__))
ENV_SOURCES = {'pc': 3, 'pc_tx': 4, 'mat6': 6, 'mat7': 7, 'mat8': 8}


@torch.no_grad()
def eval_save(run_dir, device, split):
    with open(os.path.join(run_dir, 'config.yaml')) as f:
        cfg = yaml.safe_load(f)
    dc, mcg, hcg = cfg['data'], cfg['model'], cfg['har_csi']
    mcg = dict(mcg)
    # dual 协议 run 的 CLI 覆盖记录在 results.json（config dump 于覆盖前，不可信）
    res_p = os.path.join(run_dir, 'results.json')
    res = json.load(open(res_p)) if os.path.exists(res_p) else {}
    include_classes = res.get('include_classes')
    room_holdout = int(res.get('room_holdout') or 0)
    dual = bool(res.get('dual_eval'))
    if res.get('scene_fusion'):
        mcg['scene_fusion'] = res['scene_fusion']
    head_pool = mcg.get('head_pool', 'mean')
    _ds._ENV_CACHE.clear()          # D96c 变体：dump 逐 run 换 corpus，id 可能
    saved = torch.load(os.path.join(run_dir, 'last.pth'), map_location=device)
    es = saved['encoder_state']
    # 从 ckpt 还原真实架构/场景分支（config.yaml 转储于 CLI 覆盖前，不可信）
    scene_mode = ('onehot' if any(k.startswith('scene.emb') for k in es)
                  else 'pc' if any(k.startswith('patch_net.') for k in es)
                  else 'none')
    pc_in_dim = 3
    if any(k == 'patch_net.pnet.0.weight' for k in es):
        pc_in_dim = int(es['patch_net.pnet.0.weight'].shape[1])
    dim2src = {v: k for k, v in ENV_SOURCES.items()}
    env_source = ('xyz' if pc_in_dim == 3 else dim2src.get(pc_in_dim, 'xyz')) \
        if scene_mode == 'pc' else 'xyz'
    corpus = SionnaHarV2Corpus(
        task='har', seq_dir=dc.get('seq_dir'), win_dir=dc.get('win_dir'),
        env_dir=dc.get('env_dir'), train_frac=dc.get('train_frac', 0.85),
        seed=cfg['seed'], delta_baseline=bool(dc.get('delta_baseline', False)),
        input_mode=dc.get('input_mode', 'raw'),
        ant_mode=dc.get('ant_mode', 'all'), sc_mode=dc.get('sc_mode', 'full'),
        cache_dir=dc.get('cache_dir'), mat_dir=dc.get('mat_dir'),
        env_source=env_source, env_mat_stats=dc.get('env_mat_stats'),
        n_rx_used=int(dc.get('n_rx_used', 2)),
        room_holdout=(room_holdout if (dual or split == 'room') else 0),
        dual_eval=dual, include_classes=include_classes)
    sp = corpus.splits()
    if dual:
        _, te_seen, te_unseen = sp
        targets = [('seen', te_seen), ('unseen', te_unseen)]
    else:
        _, te = sp
        targets = [(split, te)]
    channels = corpus.feat_channels()
    patch_c = (channels // int(hcg['grid_c']) if hcg.get('grid_c')
               else channels // 8)
    encoder = PCSIJEPA(
        dim=int(mcg['dim']), depth=int(mcg['depth']),
        num_heads=int(mcg['num_heads']), ffn_dim=int(mcg['ffn_dim']),
        dropout=float(mcg.get('dropout', 0.0)),
        scene_mode=scene_mode,
        n_scenarios=len(corpus.scenes), n_patches=int(mcg.get('n_patches', 64)),
        csi_channels=channels, csi_time_steps=int(hcg['time_steps']),
        csi_patch_c=patch_c, csi_patch_t=int(hcg['patch_t']),
        geo_dropout=float(mcg.get('geo_dropout', 0.0)),
        pc_in_dim=pc_in_dim,
        use_cls=(head_pool == 'cls'),
        scene_fusion=mcg.get('scene_fusion', 'concat'),
        scene_tokenizer=mcg.get('scene_tokenizer', 'patch')).to(device)
    encoder.load_state_dict(es)
    head = ClsHead(int(mcg['dim']), corpus.n_classes).to(device)
    head.load_state_dict(saved['head_state'])
    head.eval()

    provider = PatchProvider(n_patches=int(mcg.get('n_patches', 64)),
                             patch_size=int(mcg.get('patch_size', 32)))
    outs = []
    for tname, idx in targets:
        loader = DataLoader(V2WindowDataset(corpus, idx),
                            batch_size=dc.get('batch_size', 64), shuffle=False,
                            num_workers=dc.get('num_workers', 4),
                            collate_fn=sionna_har_v2_collate)
        preds, labels, gates = [], [], []
        for batch in loader:
            csi = batch['csi'].to(device)
            s = scene_tokens_for(encoder, provider, corpus, batch, device)
            z = encoder(csi, scene_tokens=s)
            preds.append(head(z).argmax(dim=1).cpu().numpy())
            labels.append(batch['label'].numpy())
            g = getattr(encoder, 'last_gate', None)
            if g is not None:
                gates.append(g.cpu().numpy())
        out = os.path.join(run_dir, f'preds_{tname}.npz')
        extra = {'gates': np.concatenate(gates)} if gates else {}
        np.savez(out, preds=np.concatenate(preds),
                 labels=np.concatenate(labels), **extra)
        p, y = np.concatenate(preds), np.concatenate(labels)
        print(f'{os.path.basename(run_dir)}[{tname}]: '
              f'acc {float((p == y).mean()):.4f} -> {out}', flush=True)
        outs.append(out)
    return outs


def _is_dual(rd):
    res_p = os.path.join(rd, 'results.json')
    return bool(json.load(open(res_p)).get('dual_eval')) \
        if os.path.exists(res_p) else False


def main():
    ap = argparse.ArgumentParser('导出逐样本预测')
    ap.add_argument('--split', required=True, choices=['prod', 'room'])
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--gpu', type=int, default=0)
    args = ap.parse_args()
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available()
                          else 'cpu')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    for run in args.runs:
        rd = os.path.join(os.path.dirname(REPO), 'XRF55_HAR',
                          'har_eval_results', run)
        done = {('preds_seen.npz', 'preds_unseen.npz') if _is_dual(rd)
                else (f'preds_{args.split}.npz',)}
        if all(os.path.exists(os.path.join(rd, f)) for f in list(done)[0]):
            print(run, '已存在，跳过')
            continue
        eval_save(rd, device, args.split)


if __name__ == '__main__':
    main()

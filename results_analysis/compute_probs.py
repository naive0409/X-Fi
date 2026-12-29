"""compute_probs.py — 为汇总表全部臂导出 test + train 子样(事后val) softmax 概率。

用法（xfi，GPU）：conda run -n xfi python compute_probs.py --splits prod room
输出：probs_cache/{split}__{arm}.npz {probs (N,10), labels, val_probs, val_labels}
  val = 训练窗分层 10% 子样（事后留出；样本曾参与训练 → 记忆探针口径，非真验证集）
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'XRF55_HAR'))
RUNS = os.path.join(ROOT, 'XRF55_HAR', 'har_eval_results')
ENV_SOURCES = {'pc': 3, 'pc_tx': 4, 'mat6': 6, 'mat7': 7, 'mat8': 8}
CACHE = os.path.join(HERE, 'probs_cache')

ARMS = {
    'prod': {
        'A_none': ['HAR95_prod_none'], 'A_pc': ['HAR95_prod_pc'],
        'A_onehot': ['HAR95_prod_onehot'],
        'A_pc_tx': ['HAR95_prod_pc_tx', 'HAR95_prod_pc_tx_s2'],
        'A_mat6': ['HAR95_prod_mat6'], 'A_mat7': ['HAR95_prod_mat7'],
        'A_mat8': ['HAR95_prod_mat8', 'HAR95_prod_mat8_s2'],
        'B_none': ['HAR96_none'], 'B_pc': ['HAR96_pc'],
        'B_C3_pc_map': ['HAR96_pc_map'], 'B_C3b_none_map': ['HAR96_none_map'],
        'B_C5_pc_ctr': ['HAR96_pc_ctr'], 'B_pctx_ctr': ['HAR96_pctx_ctr'],
        'B_C6_gnn': ['HAR96_gnn'], 'B_gnn_ctr': ['HAR96_gnn_ctr'],
        'B_mat8_ctr': ['HAR96_mat8_ctr'], 'B_ctr01': ['HAR96_pc_ctr01'],
        'B_ctr05': ['HAR96_pc_ctr05'],
        'C_aug_pc': ['HAR95aug_prod_pc'],
        'C_aug_mat8': ['HAR95aug_prod_mat8'],
        'C_aug_pc_tx': ['HAR95aug_prod_pc_tx'],
    },
    'room': {
        'A_none': ['HAR95_room_none'], 'A_pc': ['HAR95_room_pc'],
        'A_onehot': ['HAR95_room_onehot'],
        'A_pc_tx': ['HAR95_room_pc_tx', 'HAR95_room_pc_tx_s2'],
        'A_mat6': ['HAR95_room_mat6'], 'A_mat7': ['HAR95_room_mat7'],
        'A_mat8': ['HAR95_room_mat8', 'HAR95_room_mat8_s2'],
        'B_none': ['HAR96_room_none'], 'B_pc': ['HAR96_room_pc'],
        'B_C3_pc_map': ['HAR96_room_pc_map'],
        'B_C3b_none_map': ['HAR96_room_none_map'],
        'B_C5_pc_ctr': ['HAR96_room_pc_ctr'],
        'B_pctx_ctr': ['HAR96_room_pctx_ctr'],
        'B_C6_gnn': ['HAR96_room_gnn'],
        'B_mat8_ctr': ['HAR96_room_mat8_ctr'],
        'B_mat8_det': ['HAR96_room_mat8'],
        'C_aug_mat8': ['HAR95aug_room_mat8'],
        'C_aug_pc_tx': ['HAR95aug_room_pc_tx'],
    },
}


@torch.no_grad()
def arm_probs(runs, split, device):
    "池化（多 run 概率取均值）返回 test/val 的 probs 与 labels。"
    from csi_jepa.sionna_har_v2_data import (SionnaHarV2Corpus,
                                             V2WindowDataset,
                                             sionna_har_v2_collate,
                                             load_window_csi)
    from csi_jepa.pointcloud import PCSIJEPA, PatchProvider
    import sionna_har_v2_downstream as DS
    DS._ENV_CACHE.clear()                                  # D96c：臂间缓存隔离
    from sionna_har_v2_downstream import scene_tokens_for, map_imgs_for
    ps, ys, vps, vys = [], [], [], []
    for run in runs:
        rd = os.path.join(RUNS, run)
        with open(os.path.join(rd, 'config.yaml')) as f:
            cfg = yaml.safe_load(f)
        dc, mcg, hcg = cfg['data'], cfg['model'], cfg['har_csi']
        mcg = dict(mcg)
        saved = torch.load(os.path.join(rd, 'last.pth'), map_location=device)
        es = saved['encoder_state']
        scene_mode = ('onehot' if any(k.startswith('scene.emb') for k in es)
                      else 'pc' if any(k.startswith('patch_net.') for k in es)
                      else 'none')
        pc_in_dim = 3
        if 'patch_net.pnet.0.weight' in es:
            pc_in_dim = int(es['patch_net.pnet.0.weight'].shape[1])
        dim2src = {v: k for k, v in ENV_SOURCES.items()}
        env_source = ('xyz' if pc_in_dim == 3
                      else dim2src.get(pc_in_dim, 'xyz')) \
            if scene_mode == 'pc' else 'xyz'
        use_map = any(k.startswith('map_net') for k in es)
        scene_tokenizer = ('gnn' if any(k.startswith('patch_net.node_mlp')
                                        for k in es) else 'patch')
        corpus = SionnaHarV2Corpus(
            task='har', seq_dir=dc.get('seq_dir'), win_dir=dc.get('win_dir'),
            env_dir=dc.get('env_dir'), train_frac=dc.get('train_frac', 0.85),
            seed=cfg['seed'],
            delta_baseline=bool(dc.get('delta_baseline', False)),
            input_mode=dc.get('input_mode', 'raw'),
            ant_mode=dc.get('ant_mode', 'all'),
            sc_mode=dc.get('sc_mode', 'full'),
            cache_dir=dc.get('cache_dir'), mat_dir=dc.get('mat_dir'),
            env_source=env_source, env_mat_stats=dc.get('env_mat_stats'),
            n_rx_used=int(dc.get('n_rx_used', 2)),
            room_holdout=(80 if split == 'room' else 0))
        _, te = corpus.splits()
        tr, _ = corpus.splits()
        rng = np.random.RandomState(cfg['seed'] + 41)
        lab_tr = np.array([corpus.samples[int(i)]['label'] for i in tr])
        val_idx = []
        for ci in range(corpus.n_classes):
            ids = tr[lab_tr == ci]
            ids = rng.permutation(ids)
            val_idx += ids[:max(1, int(round(len(ids) * 0.1)))].tolist()
        val_idx = np.sort(np.array(val_idx))
        channels = corpus.feat_channels()
        patch_c = (channels // int(hcg['grid_c']) if hcg.get('grid_c')
                   else channels // 8)
        encoder = PCSIJEPA(
            dim=int(mcg['dim']), depth=int(mcg['depth']),
            num_heads=int(mcg['num_heads']), ffn_dim=int(mcg['ffn_dim']),
            dropout=0.0, scene_mode=scene_mode,
            n_scenarios=len(corpus.scenes),
            n_patches=int(mcg.get('n_patches', 64)),
            csi_channels=channels, csi_time_steps=int(hcg['time_steps']),
            csi_patch_c=patch_c, csi_patch_t=int(hcg['patch_t']),
            geo_dropout=float(mcg.get('geo_dropout', 0.0)),
            pc_in_dim=pc_in_dim,
            map_in_ch=(int(es['map_net.net.0.weight'].shape[1])
                       if any(k.startswith('map_net.') for k in es) else 0),
            map_out_grid=4,
            use_cls=(mcg.get('head_pool', 'mean') == 'cls'),
            scene_fusion=mcg.get('scene_fusion', 'concat'),
            scene_tokenizer=scene_tokenizer).to(device)
        encoder.load_state_dict(es)
        head = torch.nn.Sequential(
            torch.nn.LayerNorm(int(mcg['dim'])),
            torch.nn.Linear(int(mcg['dim']), corpus.n_classes)).to(device)
        head[0].load_state_dict(
            {k[5:]: v for k, v in hs_items(saved) if k.startswith('norm.')})
        head[1].load_state_dict(
            {k[3:]: v for k, v in hs_items(saved) if k.startswith('fc.')})
        head.eval()
        provider = PatchProvider(n_patches=int(mcg.get('n_patches', 64)),
                                 patch_size=int(mcg.get('patch_size', 32)))

        def predict(idx):
            loader = DataLoader(V2WindowDataset(corpus, idx),
                                batch_size=dc.get('batch_size', 64),
                                shuffle=False,
                                num_workers=dc.get('num_workers', 4),
                                collate_fn=sionna_har_v2_collate)
            P, Y = [], []
            for batch in loader:
                csi = batch['csi'].to(device)
                s = scene_tokens_for(encoder, provider, corpus, batch, device)
                m = (map_imgs_for(corpus, batch, device)
                     if use_map else None)
                z = encoder(csi, scene_tokens=s, map_img=m)
                pooled = z.mean(dim=1)                     # token 池化（cls 头同协议）
                P.append(torch.softmax(head(pooled), dim=1).cpu().numpy())
                Y.append(batch['label'].numpy())
            return np.concatenate(P), np.concatenate(Y)

        tp, ty = predict(te)
        vp, vy = predict(val_idx)
        ps.append(tp); ys.append(ty); vps.append(vp); vys.append(vy)
        print(f'  {run}: tp {tp.dtype}{tp.shape} ty {ty.dtype}{ty.shape}',
              flush=True)
        print(f'  {run}: acc '
              f'{float((tp.argmax(1) == ty.astype("int64")).mean()):.4f}',
              flush=True)
    return (np.mean(ps, axis=0), ys[0],
            np.mean(vps, axis=0), vys[0])


def hs_items(saved):
    return list(saved['head_state'].items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', nargs='+', default=['prod', 'room'])
    args = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    for split in args.splits:
        for arm, runs in ARMS[split].items():
            outp = os.path.join(CACHE, f'{split}__{arm}.npz')
            if os.path.exists(outp):
                print(arm, '已存在，跳过', flush=True)
                continue
            probs, labels, vprobs, vlabels = arm_probs(runs, split, device)
            np.savez(outp, probs=probs, labels=labels, val_probs=vprobs,
                     val_labels=vlabels)
            acc = float((probs.argmax(1) == labels).mean())
            ce = float(-np.log(probs[np.arange(len(labels)), labels]
                               + 1e-12).mean())
            vce = float(-np.log(vprobs[np.arange(len(vlabels)), vlabels]
                                + 1e-12).mean())
            print(f'{split}/{arm}: pooled acc {acc:.4f} CE {ce:.4f} '
                  f'valCE {vce:.4f} -> {outp}', flush=True)


if __name__ == '__main__':
    main()

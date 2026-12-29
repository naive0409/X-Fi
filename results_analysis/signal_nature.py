"""signal_nature.py — E-B 信号性质量化：检验"按判别信号性质分三类"假说。

E-B1 运动能量（Doppler 代理）：|Δ_t CSI幅度| 均值 → 持续位移类应高
E-B2 扰动能量（横截面/扰动大小代理）：|窗 − 空室基线|² 均值 → 姿态转变类应低
E-B3 时间集中度（遮挡重要度，GPU）：遮挡 10 个 0.3s 块对真类概率的影响分布的
     峰均比 → 短暂转变类应高（集中）、持续位移类应低（分布）
输出：signal_nature.json + figs/fig_signal_nature.png + Spearman 相关
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'XRF55_HAR'))
RUNS = os.path.join(os.path.dirname(HERE), 'XRF55_HAR', 'har_eval_results')

CN = ['walk', 'walk_slow', 'jog', 'stand_idle', 'wave', 'type_keyboard',
      'sit_down', 'stand_up', 'fall', 'bend_pickup']


def class_metrics(split, run_none, device='cuda:0', occl_model=True):
    import torch
    import yaml
    from torch.utils.data import DataLoader
    from csi_jepa.sionna_har_v2_data import (SionnaHarV2Corpus,
                                             V2WindowDataset,
                                             sionna_har_v2_collate,
                                             load_window_csi)
    from csi_jepa.pointcloud import PCSIJEPA, PatchProvider
    from sionna_har_v2_downstream import scene_tokens_for, ClsHead
    rd = os.path.join(RUNS, run_none)
    cfg = yaml.safe_load(open(os.path.join(rd, 'config.yaml')))
    dc, mcg, hcg = cfg['data'], cfg['model'], cfg['har_csi']
    corpus = SionnaHarV2Corpus(
        task='har', seq_dir=dc.get('seq_dir'), win_dir=dc.get('win_dir'),
        env_dir=dc.get('env_dir'), train_frac=dc.get('train_frac', 0.85),
        seed=cfg['seed'], delta_baseline=bool(dc.get('delta_baseline', False)),
        ant_mode=dc.get('ant_mode', 'all'), sc_mode=dc.get('sc_mode', 'full'),
        cache_dir=dc.get('cache_dir'), n_rx_used=int(dc.get('n_rx_used', 2)),
        room_holdout=(80 if split == 'room' else 0))
    _, te = corpus.splits()
    T = 300
    mot = np.zeros(len(te)); pert = np.zeros(len(te))
    rows = []
    for k, i in enumerate(te):
        s = corpus.samples[int(i)]
        csi = load_window_csi(corpus, s)                   # 复数 (T,rx,ant,K)
        amp = np.abs(csi).astype(np.float32)
        mot[k] = float(np.abs(np.diff(amp, axis=0)).mean())
        b = corpus.baseline_csi(s['room'], s['layout'])
        if b.shape[0] != csi.shape[1]:
            b = b[:csi.shape[1]]
        pert[k] = float((np.abs(csi - b[None]) ** 2).mean())
        rows.append((s['prod'], s['t0']))
    lab = np.array([corpus.samples[int(i)]['label'] for i in te])
    per_class = {c: {'motion': float(mot[lab == i].mean()),
                     'pert': float(np.sqrt(pert[lab == i]).mean())}
                 for i, c in enumerate(CN)}
    out = {'per_class': per_class}
    if occl_model:
        # E-B3：遮挡 10 个 30 帧块 → 真类概率变化曲线的峰均比（越高=越"短暂集中"）
        mcg, hcg = cfg['model'], cfg['har_csi']
        channels = corpus.feat_channels()
        patch_c = (channels // int(hcg['grid_c']) if hcg.get('grid_c')
                   else channels // 8)
        saved = torch.load(os.path.join(rd, 'last.pth'), map_location=device)
        es = saved['encoder_state']
        scene_mode = ('pc' if any(k.startswith('patch_net.') for k in es)
                      else 'none')
        enc = PCSIJEPA(dim=int(mcg['dim']), depth=int(mcg['depth']),
                       num_heads=int(mcg['num_heads']),
                       ffn_dim=int(mcg['ffn_dim']),
                       dropout=0.0, scene_mode=scene_mode,
                       n_scenarios=len(corpus.scenes),
                       n_patches=int(mcg.get('n_patches', 64)),
                       csi_channels=channels,
                       csi_time_steps=int(hcg['time_steps']),
                       csi_patch_c=patch_c, csi_patch_t=int(hcg['patch_t']),
                       pc_in_dim=3).to(device)
        enc.load_state_dict(es)
        head = ClsHead(int(mcg['dim']), corpus.n_classes).to(device)
        head.load_state_dict(saved['head_state'])
        enc.eval(); head.eval()
        provider = PatchProvider(n_patches=int(mcg.get('n_patches', 64)),
                                 patch_size=int(mcg.get('patch_size', 32)))
        n_chunks, cw = 10, T // 10
        ds = V2WindowDataset(corpus, te)
        prof = np.zeros((len(te), n_chunks), dtype=np.float64)
        B = 128
        with torch.no_grad():
            for b0 in range(0, len(te), B):
                idx = list(range(b0, min(b0 + B, len(te))))
                base_prob = np.zeros(len(idx))
                chunk_probs = np.zeros((len(idx), n_chunks))
                for v in range(n_chunks + 1):              # v=0 无遮挡基线
                    ims = []
                    for i in idx:
                        feat = ds[i]['csi'].copy()         # (C,300)
                        if v > 0:                          # 遮挡第 v-1 块
                            feat[:, (v - 1) * cw: v * cw] = 0.0
                        ims.append(feat)
                    csi = torch.FloatTensor(np.stack(ims)).to(device)
                    scen = torch.LongTensor([corpus.scene_id[ds[i]['scene_key']]
                                             for i in idx]).to(device)
                    s_tokens = scene_tokens_for(enc, provider, corpus,
                                                {'scenario': scen}, device)
                    z = enc(csi, scene_tokens=s_tokens)
                    pr = torch.softmax(head(z), dim=1).cpu().numpy()
                    tp = pr[np.arange(len(idx)),
                            [ds[i]['label'] for i in idx]]
                    if v == 0:
                        base_prob = tp
                    else:
                        chunk_probs[:, v - 1] = base_prob - tp
                for bi, i in enumerate(idx):
                    prof[i] = np.maximum(chunk_probs[bi], 0)
        # 峰均比 + 归一化熵（集中度）
        peak_ratio, entropy = {}, []
        pm = {c: [] for c in range(len(CN))}
        en = {c: [] for c in range(len(CN))}
        for k, i in enumerate(te):
            p = prof[k] / max(prof[k].sum(), 1e-9)
            pm[lab[k]].append(prof[k].max() / max(prof[k].mean(), 1e-9))
            en[lab[k]].append(float(-(p * np.log(p + 1e-9)).sum() /
                                    np.log(n_chunks)))
        for i, c in enumerate(CN):
            out['per_class'][c]['occl_peak_mean'] = float(np.mean(pm[i]))
            out['per_class'][c]['occl_norm_entropy'] = float(np.mean(en[i]))
    return out, lab


def main():
    import json
    from scipy import stats
    res = {}
    lab_ref = None
    for split, run in [('prod', 'HAR96_none'), ('room', 'HAR96_room_none')]:
        r, lab = class_metrics(split, run)
        res[split] = r
        print(split, {c: {k: round(v, 3) for k, v in r['per_class'][c].items()}
                      for c in list(r['per_class'])[:2]}, '...')
    pcd = json.load(open(os.path.join(HERE, 'perclass_delta.json')))
    cor = {}
    for split in ['prod', 'room']:
        dpc = {c: pcd[split][c]['mean'] for c in CN}
        for metric in ['motion', 'pert', 'occl_peak_mean',
                       'occl_norm_entropy']:
            xs = [res[split]['per_class'][c][metric] for c in CN]
            ys = [dpc[c] for c in CN]
            rho, pv = stats.spearmanr(xs, ys)
            cor[f'{split}.{metric}'] = {'rho': round(float(rho), 3),
                                        'p': round(float(pv), 4)}
    res['spearman_vs_meandelta'] = cor
    print(json.dumps(cor, indent=1))
    json.dump(res, open(os.path.join(HERE, 'signal_nature.json'), 'w'),
              ensure_ascii=False, indent=1)
    print('-> signal_nature.json')


if __name__ == '__main__':
    main()

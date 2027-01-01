"""ssl_loss_tvt.py — 预训 ckpt 的 SSL 损失 train/val/test 三窗口集评估（D98）。

复现 pc_csi_pretrain_v2 的 JEPA 验证损失（掩码 context → predictor →
潜空间 SmoothL1 vs EMA 目标 + explained variance），在三个窗口集上评估：
  train = 预训训练窗分层子样；val = 逐生产窗尾部 5%（预训同口径）；
  test = 留出 test 窗子样。

用法（xfi，GPU）：python ssl_loss_tvt.py --pretrain-dir pc_checkpoints/PC_v3har \
    --tag PCv3har [--n-sub 1500]
输出：ssl_loss_tvt/{tag}.json（逐快照 train/val/test loss+ev）
"""
import argparse
import glob
import re
import glob
import json
import os
import sys

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, os.path.join(ROOT, 'XRF55_HAR')):
    if p not in sys.path:
        sys.path.insert(0, p)
RUNS = os.path.join(ROOT, 'XRF55_HAR', 'har_eval_results')
CKPTS = os.path.join(ROOT, 'XRF55_HAR', 'pc_checkpoints')

import pc_csi_pretrain as base                                  # noqa: E402
from csi_jepa.model import CSIEMATargetEncoder                  # noqa: E402
from csi_jepa.pointcloud import PCSIJEPA, PatchProvider         # noqa: E402
from csi_jepa.sionna_har_v2_pc_data import (SionnaHarV2PCSceneCorpus,  # noqa
                                            SionnaHarV2PCDataset)
from jepa_modules import Predictor                              # noqa: E402


@torch.no_grad()
def ssl_eval(model, ema, predictor, corpus, idx, provider, device):
    "与预训 val 同式：掩码 context → predictor → SmoothL1 vs EMA 目标。"
    model.eval(); predictor.eval()
    loader = DataLoader(SionnaHarV2PCDataset(corpus, idx, cache_max_gb=6),
                        batch_size=256, shuffle=False, num_workers=4,
                        collate_fn=base.pc_collate)
    tot_l, tot_v, n = 0.0, 0.0, 0
    for batch in loader:
        csi = batch['csi'].to(device)
        sg = base.scene_grouped_inputs(model, batch, provider, device,
                                       np.random.RandomState(0), 0.0)
        grid = torch.zeros(csi.shape[0],
                           model.num_tokens - model.n_scene_tokens,
                           dtype=torch.bool, device=device)
        z_ctx, _ = base.forward_context(model, csi, grid, sg)
        z_tgt = ema(csi)
        z_hat = predictor(z_ctx)
        csi_tok = z_hat[:, model.n_scene_tokens:]
        b = csi.size(0)
        tot_l += torch.nn.functional.smooth_l1_loss(
            csi_tok, z_tgt).item() * b
        tot_v += z_tgt.var(dim=1).sum().item() * b
        n += b
    ev = 1.0 - 2.0 * tot_l / max(1e-8, tot_v / max(1, n))
    return tot_l / max(1, n), ev


def main():
    ap = argparse.ArgumentParser('SSL train/val/test loss 评估')
    ap.add_argument('--pretrain-dir', required=True)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--n-sub', type=int, default=1500)
    args = ap.parse_args()
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available()
                          else 'cpu')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    tag = args.tag or os.path.basename(os.path.normpath(args.pretrain_dir))
    cfg = yaml.safe_load(open(os.path.join(args.pretrain_dir, 'config.yaml')))
    dc, mcg, hcg = cfg['data'], cfg['model'], cfg['har_csi']
    corpus = SionnaHarV2PCSceneCorpus(
        seq_dir=dc.get('seq_dir'), win_dir=dc.get('win_dir'),
        env_dir=dc.get('env_dir'), train_frac=dc.get('train_frac', 0.85),
        seed=cfg['seed'], include_test=True,
        ant_mode=dc.get('ant_mode', 'all'), sc_mode=dc.get('sc_mode', 'full'),
        cache_dir=dc.get('cache_dir'), env_source=dc.get('env_source', 'xyz'),
        env_mat_dir=dc.get('env_mat_dir'),
        env_mat_stats=dc.get('env_mat_stats'))
    tr_sc, te_sc = corpus.split('prod')[:2]      # tr/te = 场景索引列表
    all_w = corpus.global_index()                # (si, wi) 全窗
    tr_set = set(tr_sc); te_set = set(te_sc)
    tr_w = [w for w in all_w if w[0] in tr_set]
    te_w = [w for w in all_w if w[0] in te_set]
    by_sc = {}
    for si, wi in tr_w:
        by_sc.setdefault(si, []).append(wi)
    val = []
    for si in sorted(by_sc):
        wis = sorted(by_sc[si])
        k = max(1, int(round(len(wis) * 0.05)))
        val += [(si, wi) for wi in wis[-k:]]
    val_set = set(val)
    tr_s = [w for w in tr_w if w not in val_set]
    rng = np.random.RandomState(cfg['seed'] + 7)
    tr_sub = [tr_s[i] for i in rng.permutation(len(tr_s))[:args.n_sub]]
    te_sub = [te_w[i] for i in rng.permutation(len(te_w))[:args.n_sub]]
    print(f'窗数: train_sub {len(tr_sub)} / val {len(val)} / test_sub '
          f'{len(te_sub)}', flush=True)

    model = PCSIJEPA(dim=int(mcg['dim']), depth=int(mcg['depth']),
                     num_heads=int(mcg['num_heads']),
                     ffn_dim=int(mcg['ffn_dim']), dropout=0.0,
                     scene_mode=mcg.get('scene_mode', 'pc'),
                     n_scenarios=len(corpus.scenes),
                     n_patches=int(mcg.get('n_patches', 64)),
                     csi_channels=int(hcg['channels']),
                     csi_time_steps=int(hcg['time_steps']),
                     csi_patch_c=int(hcg['patch_c']),
                     csi_patch_t=int(hcg['patch_t']),
                     geo_dropout=0.0,
                     pc_in_dim={'xyz': 3, 'mat6': 6, 'mat8': 8}.get(
                         dc.get('env_source', 'xyz'), 3)).to(device)
    ema = CSIEMATargetEncoder(model.csi_only_view(),
                              base_momentum=cfg['ema']['base_momentum']
                              ).to(device)
    pcfg = mcg['predictor']
    predictor = Predictor(dim=int(mcg['dim']), num_tokens=model.num_tokens,
                          depth=int(pcfg['depth']),
                          num_heads=int(pcfg['num_heads']),
                          ffn_dim=int(pcfg['ffn_dim'])).to(device)
    provider = PatchProvider(n_patches=int(mcg.get('n_patches', 64)),
                             patch_size=int(mcg.get('patch_size', 32)))
    base._CORPUS = corpus                   # scene 分组辅助件注入（D97e）

    snaps = sorted(glob.glob(os.path.join(args.pretrain_dir, 'epoch_*.pth')),
                   key=lambda p: int(re.search(r'epoch_(\d+)', p).group(1)))
    snaps.append(os.path.join(args.pretrain_dir, 'last.pth'))
    out_rows = []
    sets = [('train', tr_sub), ('val', val), ('test', te_sub)]
    for snap in snaps:
        sd = torch.load(snap, map_location=device)
        model.load_state_dict(sd['online_state'])
        ema.load_state_dict(sd['ema_state'])
        predictor.load_state_dict(sd['predictor_state'])
        row = {'snapshot': os.path.basename(snap)}
        for name, idx in sets:
            loss, ev = ssl_eval(model, ema, predictor, corpus, idx, provider,
                                device)
            row[name] = {'loss': round(loss, 6), 'ev': round(ev, 5),
                         'n': len(idx)}
            print(f'{tag} {name}: loss {loss:.5f} ev {ev:.5f}', flush=True)
        out_rows.append(row)
        print(f'{tag} {os.path.basename(snap)} 完成', flush=True)
    out = os.path.join(HERE, 'ssl_loss_tvt', f'{tag}.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({'pretrain_dir': os.path.abspath(args.pretrain_dir),
               'rows': out_rows}, open(out, 'w'), ensure_ascii=False,
              indent=1)
    print('->', out)


if __name__ == '__main__':
    main()

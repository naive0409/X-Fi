"""sionna_har_v2_downstream.py — sionna_har_v2 三任务下游（Phase HAR-SYN v2，D75）。

任务（--task）：har（10 类单人活动）/ pplcnt（人数 4 类）/ pplid（42 类身份）。
方法（--method）：har_probe / har_finetune / har_scratch（预训源 = 2500 场景
PC_pc_sionna，partial transfer 与 v1/room638 逐位同款）。
条件化（--scene-mode）：pc（房间点云）/ none / onehot / shuffled（pc 本体 + eval
批内场景错配）。

协议：生产级 85/15 划分三任务共用（窗口重叠防泄漏，README §6）；mirror 口径
（恒定 lr、无 val、last-model）。pplcnt 类不平衡（91:3:3:3）：类频反权 CE
（权重均值 1）+ results.json 报 overall / macro / 恒猜多数类基线 / 每类 / 混淆。
channel_std 统计量 = train 窗固定子样（stats_subsample），磁盘缓存跨 run 复用。

Run from XRF55_HAR/（先 python export_har_env_pc.py --v2 补齐 env_pc）。
"""
import argparse
import json
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover
    SummaryWriter = None

from csi_jepa.sionna_har_v2_data import (SionnaHarV2Corpus, V2WindowDataset,
                                         sionna_har_v2_collate, T_CANON,
                                         select_and_feat, load_window_csi)
from csi_jepa.pointcloud import PCSIJEPA, PatchProvider


class ClsHead(torch.nn.Module):
    "镜像 classification_head 协议：mean-pool 全 token → LN → Linear(n_classes)。"

    def __init__(self, dim=256, n_classes=10, link_dim=0):
        super().__init__()
        self.link_dim = int(link_dim)
        self.norm = torch.nn.LayerNorm(dim)
        self.fc = torch.nn.Linear(dim + self.link_dim, n_classes)

    def forward(self, tokens, link=None):
        h = self.norm(torch.mean(tokens, dim=1))
        if self.link_dim:
            h = torch.cat([h, link], dim=1)
        return self.fc(h)


class OrdinalHead(torch.nn.Module):
    "累积 logit 序数头（D85）：mean-pool → LN → Linear(dim, K−1)，输出 P(y>k) 的 logits。"

    def __init__(self, dim=256, n_classes=4):
        super().__init__()
        self.norm = torch.nn.LayerNorm(dim)
        self.fc = torch.nn.Linear(dim, n_classes - 1)
        self.n_classes = n_classes

    def forward(self, tokens):
        return self.fc(self.norm(torch.mean(tokens, dim=1)))


def ordinal_targets(labels, n_classes):
    "label idx（0 起 = 人数−1）→ 累积二值目标 (B, K−1)：y > k。"
    k = torch.arange(n_classes - 1, device=labels.device)
    return (labels.unsqueeze(1) > k).float()


def ordinal_conditional_loss(cum_logits, labels, n_classes):
    "CORN 式条件累积损失（D85 修正）：任务 k 仅在 {y ≥ k} 子集激活，目标 = 1{y > k}。"
    total, n_active = 0.0, 0
    for k in range(n_classes - 1):
        mask = labels >= k                        # 条件子集（y > k−1）
        n = int(mask.sum())
        if n == 0:
            continue
        tgt = (labels[mask] > k).float()
        total = total + F.binary_cross_entropy_with_logits(
            cum_logits[mask, k], tgt, reduction='sum')
        n_active += n
    return total / max(n_active, 1)


def ordinal_decode(cum_logits, n_classes):
    "条件概率连乘 → 无条件 P(y>k) → 期望秩（E[人数] = 1 + Σ_k P(人数>k)，精确）。"
    cond = torch.sigmoid(cum_logits)              # c_k = P(y>k | y>k−1)
    unconditional = torch.cumprod(cond, dim=1)    # P(y>k) = Π_{j≤k} c_j
    rank = 1.0 + unconditional.sum(dim=1)
    pred = rank.round().clamp(1, n_classes).long() - 1
    return pred, rank


class HierHead(torch.nn.Module):
    "层级计数头（D85c）：A = 1p vs ≥2p 二分（BCE）；B = {2,3,4} 三分类（仅 ≥2p 窗"
    "训练——天然 1:1:1 均衡，无多数类先验）。推理：P(multi)≥0.5 → argmax(B)+2p，否则 1p。"

    def __init__(self, dim=256):
        super().__init__()
        self.norm = torch.nn.LayerNorm(dim)
        self.fc_a = torch.nn.Linear(dim, 1)       # logit P(≥2p)
        self.fc_b = torch.nn.Linear(dim, 3)       # {2p,3p,4p}

    def forward(self, tokens):
        h = self.norm(torch.mean(tokens, dim=1))
        return self.fc_a(h), self.fc_b(h)


def hier_decode(la, lb):
    "la (B,) multi-logit；lb (B,3) → (pred idx, p_multi)。"
    p_multi = torch.sigmoid(la.squeeze(1))
    pred = torch.where(p_multi >= 0.5,
                       lb.argmax(dim=1) + 1,               # ≥2p → 类 idx 1..3
                       torch.zeros_like(p_multi).long())   # 1p → idx 0
    return pred, p_multi


def window_amp(corpus, sample_idx):
    "单窗特征（stats 计算用，与 V2WindowDataset.__getitem__ 同式样含 Δ 基线/选择/表示）。"
    s = corpus.samples[int(sample_idx)]
    csi = load_window_csi(corpus, s)                     # 优先 rx01 mmap 缓存
    return select_and_feat(corpus, csi)


def channel_stats(corpus, tr, device, n_sub=2000, cache=None, seed=3407):
    "train 窗固定子样的逐通道 mean/std（磁盘缓存跨 run 复用）。"
    if cache and os.path.exists(cache):
        with np.load(cache) as f:
            print(f'channel_std: 载入缓存 {cache}（n={int(f["n"])}）')
            return (torch.as_tensor(f['mean'], device=device).unsqueeze(-1),
                    torch.as_tensor(f['std'], device=device).unsqueeze(-1))
    rng = np.random.RandomState(seed + 31)
    sub = rng.permutation(tr)[:min(n_sub, len(tr))]
    m, sd = [], []
    for i in tqdm(sub, desc='channel_stats'):
        amp = window_amp(corpus, i)
        m.append(amp.mean(axis=1))
        sd.append(amp.std(axis=1))
    mean = np.mean(m, axis=0)
    std = np.clip(np.std(np.stack(sd), axis=0), 1e-6, None)
    if cache:
        np.savez(cache, mean=mean, std=std, n=len(sub),
                 meta=json.dumps({'subsample': int(len(sub)), 'seed': seed}))
        print(f'channel_std: 已缓存 {cache}（n={len(sub)}）')
    return (torch.as_tensor(mean, device=device).unsqueeze(-1),
            torch.as_tensor(std, device=device).unsqueeze(-1))


_ENV_CACHE = {}


def corpus_env(corpus, scene_idx):
    "房间点云缓存（下标 = scenario id）。"
    if scene_idx not in _ENV_CACHE:
        _ENV_CACHE[scene_idx] = corpus.scene_env_points(scene_idx)
    return _ENV_CACHE[scene_idx]


def scene_tokens_for(encoder, provider, corpus, batch, device, perm=None):
    "唯一场景分组 pc tokens（perm 非 None = eval 期场景错配）。"
    scen = batch['scenario'].to(device)
    scen_eff = scen[perm] if perm is not None else scen
    if encoder.scene_mode == 'none':
        return None
    uniq, inv = torch.unique(scen_eff, return_inverse=True)
    keys = [corpus.scenes[int(u)]['key'] for u in uniq.tolist()]
    pts = [provider.get(k, corpus_env(corpus, int(u))) for k, u in
           zip(keys, uniq.tolist())]
    patches = torch.as_tensor(np.stack([p['patches'] for p in pts]), device=device)
    center_norm = torch.as_tensor(np.stack([p['center_norm'] for p in pts]),
                                  device=device).float()
    if encoder.scene_mode == 'onehot':
        s = encoder.scene(center_norm, uniq)
    else:
        s = encoder.patch_net(patches, center_norm)
    return s[inv]


@torch.no_grad()
def evaluate(encoder, head, loader, device, provider, corpus, eval_perm=False,
             ordinal=False, hier=False, link_geom=False):
    "返回 (preds, labels, ranks)。ordinal/hier 时 rank = 期望/预测人数（供 MAE）。"
    encoder.eval()
    head.eval()
    preds, labels, ranks = [], [], []
    for batch in tqdm(loader, desc='eval'):
        csi = batch['csi'].to(device)
        perm = torch.randperm(csi.size(0), device=device) if eval_perm else None
        s_tokens = scene_tokens_for(encoder, provider, corpus, batch, device, perm)
        z = encoder(csi, scene_tokens=s_tokens)
        link = batch['link_geom'].to(device) if link_geom else None
        out = head(z, link) if link_geom else head(z)
        if ordinal:
            pred, rank = ordinal_decode(out, corpus.n_classes)
            ranks.append(rank.cpu().numpy())
        elif hier:
            pred, _ = hier_decode(*out)
            ranks.append((pred.cpu().numpy() + 1).astype(float))
        else:
            pred = out.argmax(dim=1)
        preds.append(pred.cpu().numpy())
        labels.append(batch['label'].numpy())
    ranks = np.concatenate(ranks) if ranks else None
    return np.concatenate(preds), np.concatenate(labels), ranks


def main():
    parser = argparse.ArgumentParser('sionna_har_v2 三任务下游')
    parser.add_argument('--task', required=True, choices=['har', 'pplcnt', 'pplid'])
    parser.add_argument('--method', required=True,
                        choices=['har_probe', 'har_finetune', 'har_scratch'])
    parser.add_argument('--pretrained', type=str, default=None,
                        help='2500 场景预训 ckpt（probe/finetune 必填；scratch 免）')
    parser.add_argument('--config', type=str, default='configs/sionna_har_v2.yaml')
    parser.add_argument('--scene-mode', type=str, default=None,
                        choices=['pc', 'none', 'onehot', 'shuffled'])
    parser.add_argument('--pc-balanced', action='store_true',
                        help='pplcnt 生产级平衡子样（1 人窗 68/12 生产）')
    parser.add_argument('--delta-baseline', action='store_true',
                        help='Δcsi 特征：窗 − 空室基线（已知空室先验，协议如实记录；仅诊断口径）')
    parser.add_argument('--input-mode', type=str, default=None,
                        choices=['raw', 'dev', 'detrend'],
                        help='dev=接收机等效观测层（D81 证伪：随机化≠去除）；'
                             'detrend=逐窗复数均值减除（部署可得的显式去静态）')
    parser.add_argument('--snr-db', type=float, default=None,
                        help='dev/raw 口径附加 AWGN（缺省不加噪）')
    parser.add_argument('--pplid-base', action='store_true',
                        help='pplid 基座级标签（合并 d0/d1 抽样；剔除 3 个近重复基座 '
                             '→ 18 类；D81b 证据：抽样级身份不可分、基座级部分可分）')
    parser.add_argument('--split', type=str, default='prod',
                        choices=['prod', 'room'],
                        help='prod=生产分层（缺省）；room=留房 loso-room（未见房间泛化）')
    parser.add_argument('--baseline-source', type=str, default='rt',
                        choices=['rt', 'fm'],
                        help='fm=代理模型预测基线（可部署 Δ，D86；需先训练代理并 dump）')
    parser.add_argument('--env-source', type=str, default='xyz',
                        choices=['xyz', 'mat8'],
                        help='mat8=8D 材质辐射点云条件化（D86 追加组，布局感知）')
    parser.add_argument('--link-geom', action='store_true',
                        help='D：tx/rx 坐标 9 维拼分类头（廉价几何探针）')
    parser.add_argument('--input-repr', type=str, default='amp',
                        choices=['amp', 'reim'],
                        help='reim=复数线性表示（D87 相位探针：相位信息完整携带）')
    parser.add_argument('--ant-mode', type=str, default=None,
                        choices=['all', 'ant0'],
                        help='v3 4D：all=4 元 ULA 全部 / ant0=首天线（缺省取 config data.ant_mode）')
    parser.add_argument('--sc-mode', type=str, default=None,
                        choices=['full', 'mid128'],
                        help='v3 4D：full=256 SC / mid128=中段 128 SC（40MHz@5.5GHz）；'
                             '缺省取 config data.sc_mode')
    parser.add_argument('--head', type=str, default='cls',
                        choices=['cls', 'ordinal', 'hier'],
                        help='ordinal=累积 logit 序数回归（D85）；hier=层级计数头 '
                             '（D85c：1p-vs-≥2p 二分 + ≥2p 窗上的均衡三分类；'
                             '仅 pplcnt）')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--limit-train-batches', type=int, default=0)
    parser.add_argument('--run-name', type=str, default=None)
    parser.add_argument('--save-json', type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.epochs is not None:
        cfg['probe']['epochs'] = args.epochs
        cfg['finetune']['epochs'] = args.epochs

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Available downstream resources: {device}; task = {args.task}; '
          f'method = {args.method}')
    torch.manual_seed(cfg['seed'])

    run_name = (args.run_name or datetime.now().strftime('%Y%m%d_%H%M%S')
                ).replace(os.sep, '_')
    run_dir = os.path.join(cfg['log']['save_dir'], run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'config.yaml'), 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    tb_writer = SummaryWriter(log_dir=run_dir) if SummaryWriter is not None else None
    print(f'run name: {run_name}\nrun dir:   {run_dir}')

    # ---- 数据
    dc = cfg['data']
    delta_bl = bool(args.delta_baseline or dc.get('delta_baseline', False))
    input_mode = args.input_mode or dc.get('input_mode', 'raw')
    snr_db = args.snr_db if args.snr_db is not None else dc.get('snr_db')
    corpus = SionnaHarV2Corpus(task=args.task, seq_dir=dc.get('seq_dir'),
                               win_dir=dc.get('win_dir'), env_dir=dc.get('env_dir'),
                               train_frac=dc.get('train_frac', 0.85),
                               seed=cfg['seed'],
                               pc_balanced=(args.pc_balanced and args.task == 'pplcnt'),
                               delta_baseline=delta_bl,
                               room_holdout=(80 if args.split == 'room' else 0),
                               input_mode=input_mode, awgn_snr_db=snr_db,
                               pplid_base=bool(args.pplid_base and args.task == 'pplid'),
                               baseline_source=args.baseline_source,
                               env_source=args.env_source,
                               link_geom=args.link_geom,
                               input_repr=args.input_repr,
                               ant_mode=(args.ant_mode or dc.get('ant_mode', 'all')),
                               sc_mode=(args.sc_mode or dc.get('sc_mode', 'full')),
                               cache_dir=dc.get('cache_dir'),
                               mat_dir=dc.get('mat_dir'))
    input_repr = corpus.input_repr
    if input_repr == 'reim':
        print('input_repr=reim: 复数线性表示（rx-major [re|im]——相位信息完整携带；D87）')
    if corpus.n_ant > 1 or corpus.n_sub > 128:
        print(f'v3 4D 口径: n_sub={corpus.n_sub}, n_ant={corpus.n_ant} | '
              f'ant_mode={corpus.ant_mode} (n_ant_sel={corpus.n_ant_sel}), '
              f'sc_mode={corpus.sc_mode} (n_sc_sel={corpus.n_sc_sel}) | '
              f'feat_channels={corpus.feat_channels()} | '
              f'cache_dir={corpus.cache_dir}')
    if delta_bl:
        print('delta_baseline: 特征 = |窗 CSI − 空室基线|（已知空室先验，协议声明）')
    if input_mode == 'dev':
        print('input_mode=dev: 接收机等效观测层（栅格偏移/射频响应/相位随机化，'
              '确定性 (prod,t0) 派生——部署可得口径，不依赖空室基线）')
    elif input_mode == 'detrend':
        print('input_mode=detrend: 逐窗复数均值减除（部署可得的显式去静态；'
              '准静态身体阴影同被移除）')
    if snr_db is not None:
        print(f'AWGN: {snr_db} dB')
    tr, te = corpus.splits()
    print(f'train {len(tr)} / test {len(te)} | classes {corpus.n_classes}')
    n_workers = int(dc.get('num_workers', 4))
    train_loader = DataLoader(V2WindowDataset(corpus, tr),
                              batch_size=dc['batch_size'], shuffle=True,
                              num_workers=n_workers,
                              collate_fn=sionna_har_v2_collate)
    test_loader = DataLoader(V2WindowDataset(corpus, te),
                             batch_size=dc['batch_size'], shuffle=False,
                             num_workers=n_workers,
                             collate_fn=sionna_har_v2_collate)

    # ---- pplcnt 类权重（类频反权、均值 1）
    class_weights = None
    if args.task == 'pplcnt':
        tr_labels = corpus.labels()[tr]
        cnt = np.bincount(tr_labels, minlength=corpus.n_classes).astype(np.float64)
        w = len(tr) / (corpus.n_classes * np.maximum(cnt, 1))
        class_weights = torch.as_tensor((w / w.mean()).astype(np.float32),
                                        device=device)
        print('pplcnt weighted-CE 类频反权（均值 1）:',
              {n: round(float(x), 3) for n, x in zip(corpus.class_names,
                                                     class_weights.cpu().numpy())})

    # ---- 架构（HAR CSI 几何 from config；2500 场景 ckpt 部分迁移）
    mcg = dict(cfg['model'])
    scene_mode = mcg.get('scene_mode', 'pc')
    if args.scene_mode is not None:
        scene_mode = args.scene_mode
        print(f'scene_mode overridden to {scene_mode}')
    eval_scene_perm = (scene_mode == 'shuffled')   # shuffled = pc 本体 + eval 错配
    build_mode = 'pc' if scene_mode == 'shuffled' else scene_mode
    ckpt = None
    if args.method in ('har_probe', 'har_finetune'):
        assert args.pretrained, f'--pretrained required for {args.method}'
        ckpt = torch.load(args.pretrained, map_location=device)
        emb = ckpt.get('config', {}).get('model', {})
        for k in ('dim', 'depth', 'num_heads', 'ffn_dim', 'dropout',
                  'n_patches', 'geo_dropout'):
            if k in emb:
                mcg[k] = emb[k]
        print(f"architecture from checkpoint ({args.pretrained}, epoch {ckpt.get('epoch')})")
    _PROVIDER = PatchProvider(n_patches=int(mcg.get('n_patches', 64)),
                              patch_size=int(mcg.get('patch_size', 32)))
    hcg = dict(cfg['har_csi'])
    # 通道数由 corpus 口径决定（v2 amp 256 / reim 512；v3 full amp = 2×4×256 = 2048）
    # patch_c = channels // 8 → grid_c=8（与 chver4 锚点同 token 预算）；patch_t 取 config
    hcg['channels'] = int(corpus.feat_channels())
    hcg['patch_c'] = hcg['channels'] // 8
    print(f"har_csi 自动几何: channels={hcg['channels']}, patch_c={hcg['patch_c']} "
          f"→ grid ({hcg['channels'] // hcg['patch_c']},"
          f"{hcg['time_steps'] // hcg['patch_t']}) = "
          f"{(hcg['channels'] // hcg['patch_c']) * (hcg['time_steps'] // hcg['patch_t'])}"
          f" CSI tokens")
    encoder = PCSIJEPA(dim=int(mcg['dim']), depth=int(mcg['depth']),
                       num_heads=int(mcg['num_heads']), ffn_dim=int(mcg['ffn_dim']),
                       dropout=float(mcg.get('dropout', 0.0)),
                       scene_mode=build_mode,
                       n_scenarios=len(corpus.scenes),
                       n_patches=int(mcg.get('n_patches', 64)),
                       csi_channels=int(hcg['channels']),
                       csi_time_steps=int(hcg['time_steps']),
                       csi_patch_c=int(hcg['patch_c']),
                       csi_patch_t=int(hcg['patch_t']),
                       geo_dropout=float(mcg.get('geo_dropout', 0.0)),
                       pc_in_dim=(8 if args.env_source == 'mat8' else 3)).to(device)
    n_transfer = n_skip = 0
    if ckpt is not None:
        own = encoder.state_dict()
        src = ckpt['online_state']
        skip = [k for k in src if k in own and own[k].shape != src[k].shape]
        filtered = {k: v for k, v in src.items() if k not in skip}
        missing, unexpected = encoder.load_state_dict(filtered, strict=False)
        n_transfer, n_skip = len(filtered), len(skip)
        print(f'partial transfer: {n_transfer} tensors transferred, '
              f'{n_skip} skipped (shape mismatch = CSI tokenizer re-init): {skip}')
        if unexpected:
            print(f'[warn] unexpected keys: {unexpected[:3]}')
    elif build_mode != 'none':
        print(f'random-init encoder (scratch control), scene branch = {build_mode}')

    # ---- channel_std 统计量（train 子样 + 磁盘缓存；陷阱 9）
    if encoder.tokenizer.input_norm_mode == 'channel_std':
        cache = os.path.join('..', 'data',
                             f'sionna_har_v2_stats_{args.task}'
                             f'{"_bal" if args.pc_balanced else ""}'
                             f'{"_db" if delta_bl else ""}'
                             f'{"_dev" if input_mode == "dev" else ""}'
                             f'{"_detrend" if input_mode == "detrend" else ""}'
                             f'{"_room" if args.split == "room" else ""}'
                             f'{"_fm" if args.baseline_source == "fm" else ""}'
                             f'{"_mat8" if args.env_source == "mat8" else ""}'
                             f'{"_reim" if input_repr == "reim" else ""}'
                             + (f'_ant{corpus.n_ant_sel}_sc{corpus.n_sc_sel}'
                                if (corpus.n_ant > 1 or corpus.n_sub > 128) else '')
                             + f'_c{corpus.chver}.npz')
        mean, std = channel_stats(corpus, tr, device,
                                  n_sub=int(dc.get('stats_subsample', 2000)),
                                  cache=cache, seed=cfg['seed'])
        encoder.tokenizer.set_input_stats(mean, std)

    ordinal = (args.head == 'ordinal')
    hier = (args.head == 'hier')
    if (ordinal or hier) and args.task != 'pplcnt':
        raise SystemExit(f'--head {args.head} 仅支持 --task pplcnt')

    if ordinal:
        head = OrdinalHead(int(mcg['dim']), corpus.n_classes).to(device)
        print(f'ordinal head (CORN 式条件目标): K−1={corpus.n_classes - 1} 个 '
              f'P(y>k|y>k−1) 任务（阈值各自再平衡），连乘期望秩解码')
    elif hier:
        head = HierHead(int(mcg['dim'])).to(device)
        print('hier head: A=1p vs ≥2p（BCE）+ B={2,3,4}（仅 ≥2p 窗 CE，天然均衡）；'
              '推理 P(multi)≥0.5 → argmax(B)+2p')
    else:
        head = ClsHead(int(mcg['dim']), corpus.n_classes,
                       link_dim=(9 if args.link_geom else 0)).to(device)
        if args.link_geom:
            print('link_geom: [tx,rx0,rx1] 9 维拼分类头（D 探针）')
    torch.manual_seed(cfg['seed'] + 100)
    finetuning = args.method in ('har_finetune', 'har_scratch')
    stage = cfg['finetune'] if finetuning else cfg['probe']
    for p in encoder.parameters():
        p.requires_grad_(finetuning)
    if finetuning:
        optimizer = torch.optim.AdamW(
            [{'params': head.parameters(), 'lr': stage['head_lr']},
             {'params': [p for p in encoder.parameters() if p.requires_grad],
              'lr': stage['backbone_lr']}],
            weight_decay=stage['weight_decay'])
    else:
        optimizer = torch.optim.AdamW(head.parameters(), lr=stage['lr'],
                                      weight_decay=stage['weight_decay'])
    epochs = stage['epochs']

    for epoch in range(epochs):
        encoder.train() if finetuning else encoder.eval()
        head.train()
        correct, total, ep_loss = 0, 0, 0.0
        for i, batch in enumerate(tqdm(train_loader, desc=f'epoch {epoch + 1}')):
            if args.limit_train_batches and i >= args.limit_train_batches:
                break
            csi = batch['csi'].to(device)
            s_tokens = scene_tokens_for(encoder, _PROVIDER, corpus, batch, device)
            z = encoder(csi, scene_tokens=s_tokens)
            link = batch['link_geom'].to(device) if args.link_geom else None
            out = head(z, link) if args.link_geom else head(z)
            labels_b = batch['label'].to(device)
            if ordinal:
                loss = ordinal_conditional_loss(out, labels_b, corpus.n_classes)
                pred_b, _ = ordinal_decode(out, corpus.n_classes)
            elif hier:
                la, lb = out
                multi = (labels_b >= 1).float()
                loss = F.binary_cross_entropy_with_logits(la.squeeze(1), multi)
                sel = labels_b >= 1
                if sel.any():
                    loss = loss + F.cross_entropy(lb[sel],
                                                  labels_b[sel] - 1)
                pred_b, _ = hier_decode(la, lb)
            else:
                loss = F.cross_entropy(out, labels_b, weight=class_weights)
                pred_b = out.argmax(dim=1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ep_loss += loss.item()
            correct += (pred_b.cpu() == batch['label']).sum().item()
            total += len(batch['label'])
        print(f'Epoch:{epoch + 1}, train loss:{ep_loss / max(1, len(train_loader)):.4f}, '
              f'train acc:{correct / max(1, total):.3f}')
        if tb_writer is not None:
            tb_writer.add_scalar('Loss/train', ep_loss / max(1, len(train_loader)),
                                 epoch + 1)
            tb_writer.add_scalar('Acc/train', correct / max(1, total), epoch + 1)

    torch.save({'method': args.method, 'task': args.task, 'scene_mode': scene_mode,
                'encoder_state': encoder.state_dict(),
                'head_state': head.state_dict(), 'epoch': epochs},
               os.path.join(run_dir, 'last.pth'))

    # ---- 测试集（生产级 held-out；shuffled 在此施加批内场景错配）
    saved = torch.load(os.path.join(run_dir, 'last.pth'), map_location=device)
    encoder.load_state_dict(saved['encoder_state'])
    head.load_state_dict(saved['head_state'])
    preds, labels, ranks = evaluate(encoder, head, test_loader, device,
                                    _PROVIDER, corpus, eval_perm=eval_scene_perm,
                                    ordinal=ordinal, hier=hier,
                                    link_geom=args.link_geom)
    acc = float((preds == labels).mean())
    mae = (float(np.abs(ranks - (labels + 1)).mean())
           if ranks is not None else None)          # 期望人数 vs 真实人数
    per_class = {}
    for ci, name in enumerate(corpus.class_names):
        m = labels == ci
        per_class[name] = float((preds[m] == ci).mean()) if m.sum() else float('nan')
    macro = float(np.nanmean(list(per_class.values())))
    test_cnt = np.bincount(labels, minlength=corpus.n_classes)
    majority = float(test_cnt.max() / len(labels))       # 恒猜多数类基线
    cm = np.zeros((corpus.n_classes, corpus.n_classes), dtype=int)
    for p_, l_ in zip(preds, labels):
        cm[l_, p_] += 1
    print(f'\n==== results ({args.method}, task={args.task}, '
          f'scene_mode={scene_mode}{", eval-perm" if eval_scene_perm else ""}'
          f'{"; ordinal" if ordinal else ""}{"; hier" if hier else ""}) ====')
    print(f'  overall acc {acc:.3f} | macro acc {macro:.3f} | '
          f'majority baseline {majority:.3f}'
          + (f' | MAE(人数) {mae:.3f}' if mae is not None else ''))
    for name, a in per_class.items():
        print(f'  {name:28s} {a:.3f} (n={int(test_cnt[list(corpus.class_names).index(name)])})')
    if tb_writer is not None:
        tb_writer.add_scalar('Acc/test', acc, 0)
        tb_writer.add_scalar('Acc/test_macro', macro, 0)
        tb_writer.close()

    out_path = args.save_json or os.path.join(run_dir, 'results.json')
    with open(out_path, 'w') as f:
        json.dump({'run_name': run_name, 'task': args.task, 'method': args.method,
                   'pretrained': args.pretrained, 'head_arch': 'pool',
                   'head': args.head,
                   'mae': mae,
                   'scene_mode': scene_mode, 'eval_scene_perm': eval_scene_perm,
                   'split': args.split,
                   'pc_balanced': bool(args.pc_balanced and args.task == 'pplcnt'),
                   'delta_baseline': delta_bl,
                   'baseline_source': args.baseline_source,
                   'env_source': args.env_source,
                   'link_geom': bool(args.link_geom),
                   'input_repr': input_repr,
                   'ant_mode': corpus.ant_mode, 'sc_mode': corpus.sc_mode,
                   'input_mode': input_mode, 'snr_db': snr_db,
                   'transfer': {'tensors': n_transfer, 'skipped': n_skip},
                   'n_train': len(tr), 'n_test': len(te),
                   'accuracy': acc, 'macro_acc': macro,
                   'majority_baseline': majority,
                   'per_class_acc': per_class,
                   'test_class_counts': {n: int(c) for n, c in
                                         zip(corpus.class_names, test_cnt)},
                   'confusion_matrix': cm.tolist(),
                   'class_names': corpus.class_names}, f, indent=2)
    print(f'saved: {out_path}')


if __name__ == '__main__':
    main()

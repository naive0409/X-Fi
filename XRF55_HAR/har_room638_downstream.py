"""har_room638_downstream.py — room638 真实 HAR 下游（Phase PC-HAR，PROJECT_LOG §12.8）。

任务：13 类 HAR 分类（7 单人日常 + 6 双人日常；暴力样本不入任务——D67）。
方法三挡（协议对齐 Phase A）：
  har_probe    冻结 encoder + 新分类头（mean-pool 全 token → LN → Linear 13）
  har_finetune mirror 配方（恒定 lr、wd 0.01、无调度、last-model）
  har_scratch  随机初始化 encoder + 同配方（下界对照）
预训练迁移：sionna ckpt 部分迁移——transformer blocks/norm/场景支路（pc 的
PointPatchTokenizer 直接适配清理版 room638 点云）/mask_token 权重迁移；CSI tokenizer
（(2,256)→(90,1600) 几何不同）随机重初始化并如实报告迁移/跳过清单。

划分：按类分层 85/15（seed 3407+17，多方法共用）；test=held-out 15%。
指标：overall acc + 每类 acc + 混淆矩阵（results.json）。

Run from XRF55_HAR/.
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

from csi_jepa.room638_data import (Room638HAR, Room638Dataset, room638_collate)
from csi_jepa.pointcloud import PCSIJEPA, PatchProvider


class ClsHead(torch.nn.Module):
    "镜像 classification_Head 协议：mean-pool 全 token → LN → Linear(n_classes)。"

    def __init__(self, dim=256, n_classes=13):
        super().__init__()
        self.norm = torch.nn.LayerNorm(dim)
        self.fc = torch.nn.Linear(dim, n_classes)

    def forward(self, tokens):
        return self.fc(self.norm(torch.mean(tokens, dim=1)))


@torch.no_grad()
def evaluate(encoder, head, loader, device, provider, cache_env):
    encoder.eval(); head.eval()
    preds, labels = [], []
    for batch in tqdm(loader, desc='eval'):
        csi = batch['csi'].to(device)
        keys = batch['scene']
        pts = [provider.get(k, cache_env(k)) for k in keys]
        patches = torch.as_tensor(np.stack([p['patches'] for p in pts]), device=device)
        cn = torch.as_tensor(np.stack([p['center_norm'] for p in pts]),
                             device=device).float()
        z = encoder(csi, patches=patches, center_norm=cn)
        preds.append(head(z).argmax(dim=1).cpu().numpy())
        labels.append(batch['label'].numpy())
    return np.concatenate(preds), np.concatenate(labels)


_ENV_CACHE = {}

ENV_SOURCES = {'pc': 'xyz', 'pc_tx': 'xyz_itx', 'pc_trx': 'xyz_itx_irx'}


def make_cache_env(corpus, env_source, stats, env_npz_path=None):
    "room638 单场景缓存键（全数据集同一点云；env_source 决定是否带辐射列）。"
    if env_npz_path is None:
        env_npz_path = os.path.join('..', 'data', 'room638_map',
                                    'env_room638.npz')
    base = _CORPUS.load_map_points()[:, :3].astype(np.float32)   # (M,3) xyz
    pts = base
    if env_source != 'pc':
        with np.load(env_npz_path, allow_pickle=True) as f:
            pts = np.asarray(f[ENV_SOURCES[env_source]], dtype=np.float32).copy()
        mean, std = stats
        pts[:, 3:] = np.clip((pts[:, 3:] - mean) / np.maximum(std, 1e-6),
                             -4.0, 4.0)

    def cache_env(key):
        if key not in _ENV_CACHE:
            _ENV_CACHE[key] = pts
        return _ENV_CACHE[key]

    return cache_env


_CORPUS = None
_PROVIDER = None


def main():
    global _CORPUS, _PROVIDER
    parser = argparse.ArgumentParser('room638 真实 HAR 下游')
    parser.add_argument('--method', required=True,
                        choices=['har_probe', 'har_finetune', 'har_scratch'])
    parser.add_argument('--pretrained', type=str, default=None,
                        help='sionna 预训 ckpt（probe/finetune 必填；scratch 免）')
    parser.add_argument('--config', type=str, default='configs/har_room638.yaml')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--domain', type=str, default='all',
                        choices=['all', 'B', 'C'],
                        help='任务域：all=混合 / B=单人 / C=双人')
    parser.add_argument('--violence', type=str, default='include',
                        choices=['include', 'exclude'],
                        help='include=暴力保留+变体合并（18/9/9 类，修正后标准）；'
                             'exclude=暴力排除（13/7/6 类，复现首轮用）')
    parser.add_argument('--label-fraction', type=float, default=1.0)
    parser.add_argument('--limit-train-batches', type=int, default=0)
    parser.add_argument('--run-name', type=str, default=None)
    parser.add_argument('--save-json', type=str, default=None)
    parser.add_argument('--seed', type=int, default=None,
                        help='覆盖 cfg.seed（多 seed 稳健性复验用；改变划分+头初始化）')
    parser.add_argument('--scene-mode', type=str, default=None,
                        choices=['pc', 'none', 'onehot'],
                        help='覆盖 cfg.model.scene_mode（多 seed 复验 pc/none 对照用）')
    parser.add_argument('--env-source', type=str, default=None,
                        choices=['pc', 'pc_tx', 'pc_trx'],
                        help='D96c：pc=xyz / pc_tx=xyz+I_tx / pc_trx=xyz+I_tx+I_rx'
                             '（读 data/room638_map/env_room638.npz 辐射列，z-score '
                             '用 npz 内统计；缺省 config data.env_source / pc）')
    parser.add_argument('--env-npz', type=str, default=None,
                        help='覆盖 env npz 路径（坐标敏感性扫描用：扰动版 npz）')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.seed is not None:
        cfg['seed'] = int(args.seed)
        print(f'seed overridden to {args.seed}')
    if args.epochs is not None:
        cfg['probe']['epochs'] = args.epochs
        cfg['finetune']['epochs'] = args.epochs

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Available downstream resources: {device}; method = {args.method}')
    torch.manual_seed(cfg['seed'])
    # D96c 可复现性：cuDNN 原子操作非确定性曾致同配置同 seed 结果差 ~10pp
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    run_name = (args.run_name or datetime.now().strftime('%Y%m%d_%H%M%S')
                ).replace(os.sep, '_')
    run_dir = os.path.join(cfg['log']['save_dir'], run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'config.yaml'), 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    tb_writer = SummaryWriter(log_dir=run_dir) if SummaryWriter is not None else None
    print(f'run name: {run_name}\nrun dir:   {run_dir}')

    # ---- 数据
    global _CORPUS
    dc = cfg['data']
    _CORPUS = Room638HAR(cache_dir=dc.get('cache_dir'), domain=args.domain,
                         violence=args.violence)
    env_source = args.env_source or dc.get('env_source', 'pc')
    env_stats = None
    if env_source != 'pc':
        env_npz_path = (args.env_npz or dc.get('env_npz') or
                        os.path.join('..', 'data', 'room638_map',
                                     'env_room638.npz'))
        with np.load(env_npz_path, allow_pickle=True) as f:
            key = ENV_SOURCES[env_source]
            shape_ok = (env_source == 'pc_tx'
                        and f[key].shape[1] == 4) or \
                       (env_source == 'pc_trx' and f[key].shape[1] == 5)
            assert shape_ok, f'{env_npz_path} 无 {key} 列'
            if env_source == 'pc_tx':
                env_stats = (np.asarray([f['itx_mean'][0]], dtype=np.float32),
                             np.asarray([f['itx_std'][0]], dtype=np.float32))
            else:
                env_stats = (np.asarray(f['trx_mean'], dtype=np.float32),
                             np.asarray(f['trx_std'], dtype=np.float32))
        print(f'env_source={env_source}: 辐射列来自 {env_npz_path} '
              f'(mean={env_stats[0].round(3)}, std={env_stats[1].round(3)})')
    print(f"domain={args.domain} violence={args.violence}: "
          f"{_CORPUS.n_classes} 类 ({', '.join(_CORPUS.class_names)}) | "
          f"样本 {len(_CORPUS.idx)}")
    tr, te = _CORPUS.stratified_split(train_frac=dc.get('train_frac', 0.85),
                                      seed=cfg['seed'])
    if args.label_fraction < 1.0:
        rng = np.random.RandomState(cfg['seed'] + 11)
        labels_tr = _CORPUS.labels[tr]
        keep = []
        for ci in range(_CORPUS.n_classes):
            ids = tr[labels_tr == ci]
            ids = rng.permutation(ids)
            keep += ids[:max(1, int(round(len(ids) * args.label_fraction)))].tolist()
        tr = np.sort(np.array(keep))
    print(f'train {len(tr)} / test {len(te)} | classes {_CORPUS.n_classes} '
          f'({", ".join(_CORPUS.class_names)})')
    n_workers = int(dc.get('num_workers', 4))
    cache_env = make_cache_env(_CORPUS, env_source, env_stats,
                               env_npz_path=(args.env_npz if env_source != 'pc'
                                             else None))
    # 独立 shuffle 生成器（D92b 同款；shuffle 序只由 seed 决定）
    train_gen = torch.Generator()
    train_gen.manual_seed(int(cfg['seed']) + 1234)
    train_loader = DataLoader(Room638Dataset(_CORPUS, tr),
                              batch_size=dc['batch_size'], shuffle=True,
                              num_workers=n_workers, collate_fn=room638_collate,
                              generator=train_gen)
    test_loader = DataLoader(Room638Dataset(_CORPUS, te),
                             batch_size=dc['batch_size'], shuffle=False,
                             num_workers=n_workers, collate_fn=room638_collate)

    # ---- 架构（HAR CSI 几何 from config；sionna ckpt 部分迁移）
    mcg = dict(cfg['model'])
    if args.scene_mode is not None:
        mcg['scene_mode'] = args.scene_mode
        print(f'scene_mode overridden to {args.scene_mode}')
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
    hcg = cfg['har_csi']
    encoder = PCSIJEPA(dim=int(mcg['dim']), depth=int(mcg['depth']),
                       num_heads=int(mcg['num_heads']), ffn_dim=int(mcg['ffn_dim']),
                       dropout=float(mcg.get('dropout', 0.0)),
                       scene_mode=mcg.get('scene_mode', 'pc'),
                       n_scenarios=1, n_patches=int(mcg.get('n_patches', 64)),
                       csi_channels=int(hcg['channels']),
                       csi_time_steps=int(hcg['time_steps']),
                       csi_patch_c=int(hcg['patch_c']),
                       csi_patch_t=int(hcg['patch_t']),
                       geo_dropout=float(mcg.get('geo_dropout', 0.0)),
                       pc_in_dim={'pc': 3, 'pc_tx': 4, 'pc_trx': 5}[
                           env_source]).to(device)
    if ckpt is not None:
        # 形状不匹配的键（CSI tokenizer 因 (2,256)->(90,1600) 几何不同）剔除后加载
        # ——即 transformer blocks/norm/场景支路权重迁移，CSI tokenizer 随机重初始化
        own = encoder.state_dict()
        src = ckpt['online_state']
        skip = [k for k in src if k in own and own[k].shape != src[k].shape]
        filtered = {k: v for k, v in src.items() if k not in skip}
        missing, unexpected = encoder.load_state_dict(filtered, strict=False)
        print(f'partial transfer: {len(filtered)} tensors transferred, '
              f'{len(skip)} skipped (shape mismatch = CSI tokenizer re-init): {skip}')
        if unexpected:
            print(f'[warn] unexpected keys: {unexpected[:3]}')

    # ---- channel_std 统计量（train split，模型内 buffer——陷阱 9）
    if encoder.tokenizer.input_norm_mode == 'channel_std':
        m, sd = [], []
        for i in tr:
            amp = np.array(_CORPUS.csi[i])                 # (90, 1600)
            m.append(amp.mean(axis=1)); sd.append(amp.std(axis=1))
        mean = torch.as_tensor(np.mean(m, axis=0), device=device).unsqueeze(-1)
        std = torch.as_tensor(np.std(np.stack(sd), axis=0),
                              device=device).clamp(min=1e-6).unsqueeze(-1)
        encoder.tokenizer.set_input_stats(mean, std)
        print('input_norm=channel_std: train-split 统计量已装入')

    head = ClsHead(int(mcg['dim']), _CORPUS.n_classes).to(device)
    torch.manual_seed(cfg['seed'] + 100)
    finetuning = args.method in ('har_finetune', 'har_scratch')
    stage = cfg['finetune'] if finetuning else cfg['probe']
    for p in encoder.parameters():
        p.requires_grad_(False)
    if finetuning:
        for p in encoder.parameters():
            p.requires_grad_(True)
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
            keys = batch['scene']
            pts = [_PROVIDER.get(k, cache_env(k)) for k in keys]
            patches = torch.as_tensor(np.stack([p['patches'] for p in pts]),
                                      device=device)
            cn = torch.as_tensor(np.stack([p['center_norm'] for p in pts]),
                                 device=device).float()
            z = encoder(csi, patches=patches, center_norm=cn)
            logits = head(z)
            loss = F.cross_entropy(logits, batch['label'].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ep_loss += loss.item()
            correct += (logits.argmax(dim=1).cpu() == batch['label']).sum().item()
            total += len(batch['label'])
        print(f'Epoch:{epoch + 1}, train loss:{ep_loss / max(1, len(train_loader)):.4f}, '
              f'train acc:{correct / max(1, total):.3f}')
        if tb_writer is not None:
            tb_writer.add_scalar('Loss/train', ep_loss / max(1, len(train_loader)),
                                 epoch + 1)
            tb_writer.add_scalar('Acc/train', correct / max(1, total), epoch + 1)

    torch.save({'method': args.method, 'encoder_state': encoder.state_dict(),
                'head_state': head.state_dict(), 'epoch': epochs},
               os.path.join(run_dir, 'last.pth'))

    # ---- 测试集（分层 held-out 15%）
    saved = torch.load(os.path.join(run_dir, 'last.pth'), map_location=device)
    encoder.load_state_dict(saved['encoder_state'])
    head.load_state_dict(saved['head_state'])
    preds, labels = evaluate(encoder, head, test_loader, device, _PROVIDER,
                             cache_env)
    acc = float((preds == labels).mean())
    per_class = {}
    for ci, name in enumerate(_CORPUS.class_names):
        m = labels == ci
        per_class[name] = float((preds[m] == ci).mean()) if m.sum() else float('nan')
    cm = np.zeros((_CORPUS.n_classes, _CORPUS.n_classes), dtype=int)
    for p_, l_ in zip(preds, labels):
        cm[l_, p_] += 1
    print(f'\n==== results ({args.method}) ====')
    print(f'  overall acc {acc:.3f} ({(preds == labels).sum()}/{len(labels)})')
    for name, a in per_class.items():
        print(f'  {name:12s} {a:.3f}')
    if tb_writer is not None:
        tb_writer.add_scalar('Acc/test', acc, 0)
        tb_writer.close()

    out_path = args.save_json or os.path.join(run_dir, 'results.json')
    with open(out_path, 'w') as f:
        json.dump({'run_name': run_name, 'method': args.method,
                   'pretrained': args.pretrained, 'head_arch': 'pool',
                   'domain': args.domain, 'violence': args.violence,
                   'env_source': env_source,
                   'label_fraction': args.label_fraction,
                   'n_train': len(tr), 'n_test': len(te),
                   'accuracy': acc, 'per_class_acc': per_class,
                   'confusion_matrix': cm.tolist(),
                   'class_names': _CORPUS.class_names}, f, indent=2)
    print(f'saved: {out_path}')


if __name__ == '__main__':
    main()

"""har_515_downstream.py — room515 真实 HAR 下游（D96；镜像 har_room638_downstream）。

任务：5 类 HAR 分类（空房间/正常走过/快走急停/快速挥手/原地热身；单人 8 会话 ×
有效试次；burst 感知重采样 3s@100Hz 网格，128 SC 幅度）。
方法：har_probe / har_finetune / har_scratch；场景支路 env_source ∈
{pc(3D xyz), pc_tx(xyz+I_tx), pc_trx(xyz+I_tx+I_rx)}——附加列按 env npz 统计
z-score（build 期固定，train 无泄漏：单房间全库共享同一点云与统计）。
划分：--split-mode seen（样本级分层 85/15，见过场景/没见样本）| session
（--holdout-session S04_P2_01 整场留出）。
预训练迁移：--pretrained ckpt 部分迁移（blocks/norm/场景支路；CSI tokenizer 几何
不同则重初始化）——sim→real unseen 入口。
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

from csi_jepa.room515_data import (Room515HAR, Room515Dataset, room515_collate)
from csi_jepa.pointcloud import PCSIJEPA, PatchProvider


class ClsHead(torch.nn.Module):
    "mean-pool 全 token → LN → Linear(n_classes)（镜像 638 头）。"

    def __init__(self, dim=256, n_classes=5):
        super().__init__()
        self.norm = torch.nn.LayerNorm(dim)
        self.fc = torch.nn.Linear(dim, n_classes)

    def forward(self, tokens):
        return self.fc(self.norm(torch.mean(tokens, dim=1)))


_ENV_CACHE = {}


def make_cache_env(corpus):
    "room515 单场景缓存键（全数据集同一点云+同一标准化）。"

    def cache_env(key):
        if key in _ENV_CACHE:
            return _ENV_CACHE[key]
        pts = corpus.env_points().copy()
        stats = corpus.env_norm_stats()
        if stats is not None:
            mean, std = stats
            pts[:, 3:] = np.clip((pts[:, 3:] - mean) / np.maximum(std, 1e-6),
                                 -4.0, 4.0)
        _ENV_CACHE[key] = pts
        return _ENV_CACHE[key]

    return cache_env


@torch.no_grad()
def evaluate(encoder, head, loader, device, provider, cache_env):
    encoder.eval(); head.eval()
    preds, labels = [], []
    for batch in tqdm(loader, desc='eval'):
        csi = batch['csi'].to(device)
        keys = batch['scene']
        pts = [provider.get(k, cache_env(k)) for k in keys]
        patches = torch.as_tensor(np.stack([p['patches'] for p in pts]),
                                  device=device)
        cn = torch.as_tensor(np.stack([p['center_norm'] for p in pts]),
                             device=device).float()
        z = encoder(csi, patches=patches, center_norm=cn)
        preds.append(head(z).argmax(dim=1).cpu().numpy())
        labels.append(batch['label'].numpy())
    return np.concatenate(preds), np.concatenate(labels)


def main():
    parser = argparse.ArgumentParser('room515 真实 HAR 下游（5 类）')
    parser.add_argument('--method', required=True,
                        choices=['har_probe', 'har_finetune', 'har_scratch'])
    parser.add_argument('--pretrained', type=str, default=None,
                        help='ckpt 部分迁移（sim→real 入口；probe/finetune 必填）')
    parser.add_argument('--config', type=str, default='configs/har_515.yaml')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--env-source', type=str, default=None,
                        choices=['pc', 'pc_tx', 'pc_trx'],
                        help='覆盖 cfg.data.env_source')
    parser.add_argument('--split-mode', type=str, default='seen',
                        choices=['seen', 'session', 'kfold'])
    parser.add_argument('--holdout-session', type=str, default='S04_P2_01')
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--num-folds', type=int, default=5)
    parser.add_argument('--label-fraction', type=float, default=1.0)
    parser.add_argument('--limit-train-batches', type=int, default=0)
    parser.add_argument('--run-name', type=str, default=None)
    parser.add_argument('--save-json', type=str, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--scene-mode', type=str, default=None,
                        choices=['pc', 'none', 'onehot'])
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.seed is not None:
        cfg['seed'] = int(args.seed)
    if args.epochs is not None:
        cfg['probe']['epochs'] = args.epochs
        cfg['finetune']['epochs'] = args.epochs

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(cfg['seed'])
    run_name = (args.run_name or datetime.now().strftime('%Y%m%d_%H%M%S')
                ).replace(os.sep, '_')
    run_dir = os.path.join(cfg['log']['save_dir'], run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'config.yaml'), 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    tb_writer = SummaryWriter(log_dir=run_dir) if SummaryWriter is not None else None
    print(f'run name: {run_name}\nrun dir:   {run_dir}')

    dc = cfg['data']
    env_source = args.env_source or dc.get('env_source', 'pc')
    _CORPUS = Room515HAR(cache_dir=dc.get('cache_dir'), env_source=env_source,
                         env_npz=dc.get('env_npz'))
    print(f'env_source={env_source}: {_CORPUS.n_classes} 类 | 样本 {len(_CORPUS.idx)}')
    if args.split_mode == 'seen':
        tr, te, note = _CORPUS.split('seen', train_frac=dc.get('train_frac', 0.85),
                                     seed=cfg['seed'])
    elif args.split_mode == 'kfold':
        tr, te, note = _CORPUS.split('kfold', fold=args.fold,
                                     num_folds=args.num_folds, seed=cfg['seed'])
    else:
        tr, te, note = _CORPUS.split('session',
                                     holdout_session=args.holdout_session)
    print(f'split={args.split_mode} ({note}): train {len(tr)} / test {len(te)}')

    mcg = dict(cfg['model'])
    scene_mode = mcg.get('scene_mode', 'pc')
    if args.scene_mode is not None:
        scene_mode = args.scene_mode
    build_mode = scene_mode
    ckpt = None
    if args.method in ('har_probe', 'har_finetune'):
        assert args.pretrained, f'--pretrained required for {args.method}'
        ckpt = torch.load(args.pretrained, map_location=device)
        emb = ckpt.get('config', {}).get('model', {})
        for k in ('dim', 'depth', 'num_heads', 'ffn_dim', 'dropout',
                  'n_patches', 'geo_dropout'):
            if k in emb:
                mcg[k] = emb[k]
        print(f"architecture from checkpoint ({args.pretrained})")
    _PROVIDER = PatchProvider(n_patches=int(mcg.get('n_patches', 64)),
                              patch_size=int(mcg.get('patch_size', 32)))
    hcg = cfg['har_csi']
    encoder = PCSIJEPA(dim=int(mcg['dim']), depth=int(mcg['depth']),
                       num_heads=int(mcg['num_heads']),
                       ffn_dim=int(mcg['ffn_dim']),
                       dropout=float(mcg.get('dropout', 0.0)),
                       scene_mode=build_mode, n_scenarios=1,
                       n_patches=int(mcg.get('n_patches', 64)),
                       csi_channels=int(hcg['channels']),
                       csi_time_steps=int(hcg['time_steps']),
                       csi_patch_c=int(hcg['patch_c']),
                       csi_patch_t=int(hcg['patch_t']),
                       geo_dropout=float(mcg.get('geo_dropout', 0.0)),
                       pc_in_dim={'pc': 3, 'pc_tx': 4, 'pc_trx': 5}[env_source]
                       ).to(device)
    if ckpt is not None:
        own = encoder.state_dict()
        src = ckpt['online_state']
        skip = [k for k in src if k in own and own[k].shape != src[k].shape]
        filtered = {k: v for k, v in src.items() if k not in skip}
        encoder.load_state_dict(filtered, strict=False)
        print(f'partial transfer: {len(filtered)} transferred, {len(skip)} skipped')
    else:
        print('random-init encoder (scratch control)')
    cache_env = make_cache_env(_CORPUS)

    if args.label_fraction < 1.0:
        rng = np.random.RandomState(cfg['seed'] + 11)
        tr = np.sort(rng.permutation(tr)[:int(round(len(tr) * args.label_fraction))])
        print(f'label fraction {args.label_fraction}: {len(tr)}')

    n_workers = int(dc.get('num_workers', 4))
    train_gen = torch.Generator()
    train_gen.manual_seed(int(cfg['seed']) + 1234)
    train_loader = DataLoader(Room515Dataset(_CORPUS, tr),
                              batch_size=dc['batch_size'], shuffle=True,
                              num_workers=n_workers, collate_fn=room515_collate,
                              generator=train_gen)
    test_loader = DataLoader(Room515Dataset(_CORPUS, te),
                             batch_size=dc['batch_size'], shuffle=False,
                             num_workers=n_workers, collate_fn=room515_collate)

    head = ClsHead(int(mcg['dim']), _CORPUS.n_classes).to(device)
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
    lr_schedule = stage.get('lr_schedule', 'cosine')
    scheduler = None
    if lr_schedule == 'cosine':
        total_steps = max(1, len(train_loader) * epochs)
        warmup = int(stage.get('warmup_epochs', 0)) * len(train_loader)

        def _lam(step):
            if step < warmup:
                return step / max(1, warmup)
            p = (step - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1.0 + np.cos(np.pi * min(1.0, p)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lam)
    grad_clip = float(stage.get('grad_clip', 0.0))
    clip_params = ([p for p in list(encoder.parameters()) + list(head.parameters())
                    if p.requires_grad] if grad_clip > 0 else None)

    for epoch in range(epochs):
        encoder.train() if finetuning else encoder.eval()
        head.train()
        ep_loss, correct, total = 0.0, 0, 0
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
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(clip_params, grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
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
    macro = float(np.nanmean(list(per_class.values())))
    print(f'\n==== results ({args.method}, env={env_source}, '
          f'split={args.split_mode}) ====')
    print(f'  overall {acc:.3f} | macro {macro:.3f} '
          f'({int((preds == labels).sum())}/{len(labels)})')
    for name, a in per_class.items():
        print(f'  {name:12s} {a:.3f}')
    if tb_writer is not None:
        tb_writer.add_scalar('Acc/test', acc, 0)
        tb_writer.add_scalar('Acc/test_macro', macro, 0)
        tb_writer.close()
    out_path = args.save_json or os.path.join(run_dir, 'results.json')
    with open(out_path, 'w') as f:
        json.dump({'run_name': run_name, 'method': args.method,
                   'pretrained': args.pretrained, 'env_source': env_source,
                   'split_mode': args.split_mode,
                   'holdout_session': args.holdout_session,
                   'fold': args.fold, 'num_folds': args.num_folds,
                   'seed': cfg['seed'], 'label_fraction': args.label_fraction,
                   'n_train': len(tr), 'n_test': len(te),
                   'accuracy': acc, 'macro_acc': macro,
                   'per_class_acc': per_class,
                   'confusion_matrix': cm.tolist(),
                   'class_names': _CORPUS.class_names}, f, indent=2)
    print(f'saved: {out_path}')


if __name__ == '__main__':
    main()

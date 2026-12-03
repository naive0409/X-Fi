"""room638_csi_pretrain.py — room638 真实 CSI 自 SSL 预训练（Phase PC-HAR，PROJECT_LOG §12.8/D70）。

任务无关 JEPA 预训练：语料 = room638 全部 1108 个 3 秒样本（含暴力样本——SSL 无标签，
任务无关；协议披露：下游 test 样本的 CSI 以无标签形式参与 SSL）。
架构 = PCSIJEPA（pc 模式，场景支路 = 清理版 map_cleaned.pcd 单场景——与下游 HAR 一致，
场景 tokens 保留到输出）+ CSI-only EMA 目标 + Predictor；掩码 = CSI 网格 (3,16) 上
(1,2) 块 × rate 0.5 + 30% 整行（单 RX）drop——与 sionna 预训同款。
无 P1/P2（room638 无径级真值；P1 已证无区分度）。

小语料配方：1108 样本 @b64 = 18 步/epoch，100 epochs ≈ 30 分钟（GPU）。
Run from XRF55_HAR/.
"""
import argparse
import csv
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

from csi_jepa.room638_data import Room638HAR, Room638Dataset, room638_collate
from csi_jepa.pointcloud import PCSIJEPA, PatchProvider
from csi_jepa.model import CSIEMATargetEncoder
from jepa_csi_pretrain import build_grid_mask
from jepa_modules import Predictor

_ENV_CACHE = {}


def room_points(corpus):
    "map_cleaned.pcd xyz（单场景，全数据集共享）。"
    if 'pts' not in _ENV_CACHE:
        _ENV_CACHE['pts'] = np.asarray(corpus.load_map_points(),
                                       dtype=np.float32)[:, :3]
    return _ENV_CACHE['pts']


def main():
    parser = argparse.ArgumentParser('room638 自 SSL 预训练')
    parser.add_argument('--config', type=str, default='configs/room638_pretrain.yaml')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--limit-train-batches', type=int, default=0)
    parser.add_argument('--run-name', type=str, default=None)
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.epochs is not None:
        cfg['optim']['epochs'] = args.epochs

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Available pretraining resources: {device}')
    torch.manual_seed(cfg['seed'])
    mask_rng = np.random.RandomState(cfg['seed'] + 1)

    run_name = (args.run_name or datetime.now().strftime('%Y%m%d_%H%M%S')
                ).replace(os.sep, '_')
    save_dir = os.path.join(cfg['log']['save_dir'], run_name)
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'config.yaml'), 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f'run name: {run_name}\nrun dir:   {save_dir}')
    tb_writer = SummaryWriter(log_dir=save_dir) if SummaryWriter is not None else None

    # ---- 数据（全部 1108 样本；协议披露：test 样本 CSI 无标签参与 SSL）
    corpus = Room638HAR(cache_dir=cfg['data'].get('cache_dir'))
    all_idx = corpus.idx.tolist()                       # task13 样本（暴力样本在
    #   labels=-1 但同样可用于 SSL——此处 corpus.idx 已含全部 task13；暴力样本：
    all_idx = list(range(len(corpus.labels)))           # SSL 用全量（任务无关）
    print(f'SSL 语料: {len(all_idx)} 样本（全量无标签，任务无关；协议披露：含下游 '
          f'test 样本的 CSI）')
    loader = DataLoader(Room638Dataset(corpus, all_idx),
                        batch_size=cfg['data']['batch_size'], shuffle=True,
                        num_workers=cfg['data'].get('num_workers', 4),
                        collate_fn=room638_collate)
    provider = PatchProvider(n_patches=cfg['model']['n_patches'],
                             patch_size=cfg['model'].get('patch_size', 32))

    # ---- 模型（pc 模式：场景支路 = 清理版 room638 点云——与下游 HAR 一致）
    mcg = cfg['model']
    hcg = cfg['har_csi']
    model = PCSIJEPA(dim=mcg['dim'], depth=mcg['depth'], num_heads=mcg['num_heads'],
                     ffn_dim=mcg['ffn_dim'], dropout=mcg.get('dropout', 0.0),
                     scene_mode='pc', n_scenarios=1,
                     n_patches=mcg['n_patches'],
                     csi_channels=hcg['channels'], csi_time_steps=hcg['time_steps'],
                     csi_patch_c=hcg['patch_c'], csi_patch_t=hcg['patch_t'],
                     geo_dropout=mcg.get('geo_dropout', 0.0)).to(device)
    ema = CSIEMATargetEncoder(model.csi_only_view(),
                              base_momentum=cfg['ema']['base_momentum']).to(device)
    pcfg = mcg['predictor']
    predictor = Predictor(dim=mcg['dim'], num_tokens=model.num_tokens,
                          depth=pcfg['depth'], num_heads=pcfg['num_heads'],
                          ffn_dim=pcfg['ffn_dim']).to(device)
    n_csi = model.num_tokens                            # none 场景支路？固定 pc
    print(f"tokens: {model.n_scene_tokens} pc + {n_csi - model.n_scene_tokens} csi "
          f"= {model.num_tokens}; model "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M, predictor "
          f"{sum(p.numel() for p in predictor.parameters()) / 1e6:.2f}M")

    # ---- channel_std（全语料统计，模型内 buffer——陷阱 9）
    if model.tokenizer.input_norm_mode == 'channel_std':
        m, sd = [], []
        for i in range(len(corpus.labels)):
            amp = np.array(corpus.csi[i])
            m.append(amp.mean(axis=1)); sd.append(amp.std(axis=1))
        mean = torch.as_tensor(np.mean(m, axis=0), device=device).unsqueeze(-1)
        std = torch.as_tensor(np.std(np.stack(sd), axis=0),
                              device=device).clamp(min=1e-6).unsqueeze(-1)
        model.tokenizer.set_input_stats(mean, std)
        ema.encoder.tokenizer.set_input_stats(mean, std)
        print('input_norm=channel_std: 全语料统计已装入两分支')

    # ---- 优化器（ndim<=1 与 mask_token 不衰减）
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if (p.ndim <= 1 or name.endswith('mask_token'))
         else decay).append(p)
    for p in predictor.parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    optimizer = torch.optim.AdamW(
        [{'params': decay, 'weight_decay': cfg['optim']['weight_decay']},
         {'params': no_decay, 'weight_decay': 0.0}], lr=cfg['optim']['lr'])
    total_steps = len(loader) * cfg['optim']['epochs']
    warmup_steps = len(loader) * cfg['optim']['warmup_epochs']

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + np.cos(np.pi * p))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch, global_step = 0, 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['online_state'])
        ema.load_state_dict(ckpt['ema_state'])
        predictor.load_state_dict(ckpt['predictor_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        scheduler.load_state_dict(ckpt['scheduler_state'])
        start_epoch, global_step = ckpt['epoch'] + 1, ckpt['global_step']
        print(f'resumed from {args.resume} at epoch {start_epoch}')

    mcfg = cfg['mask']
    token_rate = float(mcfg.get('token_mask_rate', 0.5))
    rect_t = int(mcfg.get('rect_t', 2))
    link_prob = float(mcfg.get('link_dropout_prob', 0.3))
    scene_drop = float(mcfg.get('scene_token_dropout', 0.0))
    scene_rng = np.random.RandomState(cfg['seed'] + 2)

    csv_path = os.path.join(save_dir, 'train_log.csv')
    if start_epoch == 0 and not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='') as f:
            csv.writer(f).writerow(['epoch', 'loss', 'ztgt_std', 'scene_std',
                                    'mask_rate', 'lr', 'momentum'])

    pt_xyz = room_points(corpus)
    step0 = global_step
    for epoch in range(start_epoch, cfg['optim']['epochs']):
        model.train()
        predictor.train()
        epoch_loss, epoch_steps = 0.0, 0
        ztgt_sum, scene_sum, mask_sum = 0.0, 0.0, 0.0
        momentum_used = None
        progress = tqdm(loader, total=len(loader), desc=f'epoch {epoch + 1}')
        for i, batch in enumerate(progress):
            if args.limit_train_batches and i >= args.limit_train_batches:
                break
            csi = batch['csi'].to(device, non_blocking=True)
            bsz = csi.size(0)
            grid_mask = torch.from_numpy(build_grid_mask(
                mask_rng, bsz, hcg['channels'] // hcg['patch_c'],
                hcg['time_steps'] // hcg['patch_t'],
                1, rect_t, token_rate, link_prob)).to(device)
            patches = torch.as_tensor(
                np.stack([provider.get('room638', pt_xyz)['patches']
                          for _ in range(bsz)]), device=device)
            cn = torch.as_tensor(
                np.stack([provider.get('room638', pt_xyz)['center_norm']
                          for _ in range(bsz)]), device=device).float()
            drop = None
            if scene_drop > 0:
                drop = torch.from_numpy(
                    scene_rng.random_sample((bsz, model.n_scene_tokens))
                    < scene_drop).to(device)
            scene_tokens = None
            if model.scene_mode == 'pc':
                s = model.patch_net(patches, cn)
                scene_tokens = torch.where(
                    drop.unsqueeze(-1), model.mask_token, s) if drop is not None else s
            z_ctx = model(csi, token_mask=grid_mask, scene_tokens=scene_tokens)
            with torch.no_grad():
                z_tgt = ema(csi)
            z_hat = predictor(z_ctx)
            loss = F.smooth_l1_loss(z_hat[:, model.n_scene_tokens:], z_tgt)
            if not torch.isfinite(loss):
                print(f'[warn] non-finite loss at epoch {epoch + 1} step {i}; skipping')
                continue
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            progress_frac = global_step / max(1, total_steps)
            momentum_used = ema.update(model.csi_only_view(), progress=progress_frac)
            global_step += 1
            if tb_writer is not None:
                tb_writer.add_scalar('Loss/train_step', loss.item(), global_step)
            epoch_loss += loss.item()
            epoch_steps += 1
            ztgt_sum += z_tgt.std(dim=0).mean().item()
            scene_sum += z_ctx[:, :model.n_scene_tokens].std(dim=0).mean().item()
            mask_sum += grid_mask.float().mean().item()
            progress.set_postfix(loss=f'{loss.item():.4f}',
                                 ztgt_std=f'{ztgt_sum / epoch_steps:.4f}')

        n = max(1, epoch_steps)
        print(f"Epoch:{epoch + 1}, loss:{epoch_loss / n:.6f}, "
              f"ztgt_std:{ztgt_sum / n:.4f}, scene_std:{scene_sum / n:.4f}, "
              f"mask:{mask_sum / n:.4f}")
        if tb_writer is not None:
            for k, v in (('Loss/train_epoch', epoch_loss / n),
                         ('Metrics/ztgt_std', ztgt_sum / n),
                         ('Metrics/scene_std', scene_sum / n),
                         ('Metrics/token_mask_rate', mask_sum / n),
                         ('Optim/lr', scheduler.get_last_lr()[0]),
                         ('Optim/ema_momentum', momentum_used or 0.0)):
                tb_writer.add_scalar(k, v, epoch + 1)
        with open(csv_path, 'a', newline='') as f:
            csv.writer(f).writerow([epoch + 1, f'{epoch_loss / n:.6f}',
                                    f'{ztgt_sum / n:.4f}', f'{scene_sum / n:.4f}',
                                    f'{mask_sum / n:.4f}',
                                    scheduler.get_last_lr()[0], momentum_used])

        ckpt = {'online_state': model.state_dict(), 'ema_state': ema.state_dict(),
                'predictor_state': predictor.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(), 'epoch': epoch,
                'global_step': global_step, 'config': cfg}
        torch.save(ckpt, os.path.join(save_dir, 'last.pth'))
        if (epoch + 1) % cfg['log']['save_every_epochs'] == 0:
            torch.save(ckpt, os.path.join(save_dir, f'epoch_{epoch + 1:03d}.pth'))

    if tb_writer is not None:
        tb_writer.close()
    print('room638 self-SSL pretraining done.')


if __name__ == '__main__':
    main()

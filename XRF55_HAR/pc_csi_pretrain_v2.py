"""pc_csi_pretrain_v2.py — v2 语料的点云条件化 CSI-JEPA 预训（D84，复制减法）。

pc_csi_pretrain.py（PC_pc_sionna 同款）的复制减法 + v2 适配：
  - 语料 = sionna_har_dataset_v2 的 3756 生产（SionnaHarV2PCSceneCorpus）；
    样本 = (生产, 窗口)：csi 幅度 (256,300) f32（rx0+rx1，与下游 V2WindowDataset
    逐位同款）；tokenizer 几何与下游一致（patch_c 32 / patch_t 30 → 8×10 =
    80 CSI tokens）→ ckpt 可近全量迁移进下游 PCSIJEPA（v1 ckpt 的 (1,8)
    网格权重因形状不匹配被跳过）
  - 划分：生产级 85/15（seed 3407+17 与下游一致）；预训语料缺省只含 train
    生产（零测试泄漏）；include_test=True 显式披露纳入 test 生产窗口
  - 预训环境点云 = data/har_env_pc/scene_<room>.npz（与下游 pc 条件化同一
    来源；同房间多生产共享 env）
  - 移除：P2（v2 无 sidecar/link_summary）、center_aux、rooms10 混源
  - 保留：EMA csi_only 目标、P1 频带统计辅助（窗口现算）、矩形块掩 +
    通道行 drop、channel_std、分层 SSL val、per-run 目录 + ckpt 组
  - 复用 pc_csi_pretrain 的 forward_context/scene_grouped_inputs/p1_loss_fn
    （注入 _CORPUS 全局）

Run from XRF55_HAR/.
"""
import argparse
import copy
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

import pc_csi_pretrain as base
from csi_jepa.pointcloud import PCSIJEPA, P1Head, PatchProvider
from csi_jepa.model import CSIEMATargetEncoder
from jepa_csi_pretrain import build_grid_mask
from jepa_modules import Predictor
from csi_jepa.sionna_har_v2_pc_data import (SionnaHarV2PCSceneCorpus,
                                            SionnaHarV2PCDataset)


def compute_channel_stats(loader, device):
    "per-(行) 均值/方差（input_norm='channel_std'；buffer 进模型）。"
    tot, tot_sq, n = None, None, 0
    for batch in loader:
        x = batch['csi'].to(device).double()
        tot = x.sum(dim=(0, 2)) if tot is None else tot + x.sum(dim=(0, 2))
        tot_sq = (x ** 2).sum(dim=(0, 2)) if tot_sq is None else tot + x.sum(dim=(0, 2))
        n += x.shape[0] * x.shape[2]
    mean = (tot / n).float()
    std = (tot_sq / n - mean.double() ** 2).clamp(min=1e-8).sqrt().float()
    return mean, std


def forward_context(model, csi, token_mask, sg, drop_mask=None):
    "[scene; csi] context 前向（pc/none 分支统一入口）。"
    patches, center_norm, scen_eff, aux = sg
    if model.scene_mode == 'none':
        return model(csi, token_mask=token_mask), None
    drop, inv = aux
    s = model.patch_net(patches, center_norm)              # (U,K,dim)
    scene_tokens = s[inv]                                  # gather 回逐样本
    if drop_mask is not None:
        scene_tokens = torch.where(drop_mask.unsqueeze(-1), model.mask_token,
                                   scene_tokens)
    return model(csi, token_mask=token_mask, scene_tokens=scene_tokens), \
        scene_tokens


@torch.no_grad()
def ssl_val_evaluate(model, ema, predictor, val_loader, device, provider):
    encoder = model
    encoder.eval()
    tot_loss, tot_var, tot_n = 0.0, 0.0, 0
    for batch in val_loader:
        csi = batch['csi'].to(device)
        sg = base.scene_grouped_inputs(model, batch, provider, device,
                                       np.random.RandomState(0), 0.0)
        grid = torch.zeros(csi.shape[0], model.num_tokens - model.n_scene_tokens,
                           dtype=torch.bool, device=device)
        z_ctx, _ = forward_context(model, csi, grid, sg)
        z_tgt = ema(csi)
        z_hat = predictor(z_ctx)
        b = csi.size(0)
        csi_tokens = z_hat[:, model.n_scene_tokens:]
        tot_loss += torch.nn.functional.smooth_l1_loss(
            csi_tokens, z_tgt).item() * b
        tot_var += z_tgt.var(dim=0).sum().item() * b
        tot_n += b
    encoder.train()
    ev = 1.0 - 2.0 * tot_loss / max(1e-8, tot_var / max(1, tot_n))
    return tot_loss / max(1, tot_n), ev


def main():
    parser = argparse.ArgumentParser('v2 point-cloud conditioned CSI-JEPA pretraining')
    parser.add_argument('--config', type=str, default='configs/pc_jepa_v2har.yaml')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--limit-train-batches', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--limit-prods', type=int, default=0,
                        help='debug: 只取前 N 个生产（语料截断）')
    parser.add_argument('--run-name', type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.epochs is not None:
        cfg['optim']['epochs'] = args.epochs

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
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

    # ---- 语料（生产级 85/15；预训语料 = train 生产，include_test 显式披露）
    dc = cfg['data']
    env_source = dc.get('env_source', 'xyz')
    corpus = SionnaHarV2PCSceneCorpus(
        seq_dir=dc.get('seq_dir'), win_dir=dc.get('win_dir'),
        env_dir=dc.get('env_dir'), train_frac=dc.get('train_frac', 0.85),
        seed=cfg['seed'], include_test=bool(dc.get('include_test', False)),
        max_prods=args.limit_prods or None,
        ant_mode=dc.get('ant_mode', 'all'), sc_mode=dc.get('sc_mode', 'full'),
        cache_dir=dc.get('cache_dir'),
        env_source=env_source,
        env_mat_dir=dc.get('env_mat_dir'),
        env_mat_stats=dc.get('env_mat_stats'))
    print(f'预训几何: chver={corpus.chver} n_sub={corpus.n_sub} '
          f'n_ant={corpus.n_ant} ant_mode={corpus.ant_mode} '
          f'sc_mode={corpus.sc_mode} '
          f'feat_channels={2 * corpus.n_ant_sel * corpus.n_sc_sel} '
          f'cache_dir={corpus.cache_dir}')
    base._CORPUS = corpus                       # 注入复用的 scene 分组辅助件
    train_idx = corpus.global_index()           # 预训语料只含 train 生产
    val = []
    by_sc = {}
    for si, wi in train_idx:
        by_sc.setdefault(si, []).append(wi)
    for si, wis in by_sc.items():
        wis = sorted(wis)
        k = max(1, int(round(len(wis) * dc.get('val_split', 0.05))))
        val += [(si, wi) for wi in wis[-k:]]
    train_idx = sorted(set(train_idx) - set(val))
    print(f'预训语料: {len(train_idx)} 窗（val {len(val)}；生产 '
          f'{len(corpus.scenes)}；include_test={corpus.include_test}）')

    n_workers = int(dc.get('num_workers', 4))
    loader = DataLoader(SionnaHarV2PCDataset(corpus, train_idx,
                                             cache_max_gb=dc.get('cache_max_gb', 6)),
                        batch_size=dc['batch_size'], shuffle=True,
                        num_workers=n_workers, collate_fn=base.pc_collate,
                        pin_memory=bool(dc.get('pin_memory', False)))
    val_loader = DataLoader(SionnaHarV2PCDataset(corpus, val,
                                                 cache_max_gb=dc.get('cache_max_gb', 6)),
                            batch_size=dc['batch_size'], shuffle=False,
                            num_workers=n_workers, collate_fn=base.pc_collate)
    steps_per_epoch = len(loader)
    if args.limit_train_batches > 0:
        steps_per_epoch = min(steps_per_epoch, args.limit_train_batches)

    # ---- 模型（tokenizer 几何 = 下游 v2 口径：80 CSI tokens）
    mcg = cfg['model']
    hcg = cfg['har_csi']
    scene_mode = mcg['scene_mode']
    model = PCSIJEPA(dim=int(mcg['dim']), depth=int(mcg['depth']),
                     num_heads=int(mcg['num_heads']), ffn_dim=int(mcg['ffn_dim']),
                     dropout=float(mcg.get('dropout', 0.0)),
                     scene_mode='pc' if scene_mode == 'shuffled' else scene_mode,
                     n_scenarios=len(corpus.scenes),
                     n_patches=int(mcg.get('n_patches', 64)),
                     csi_channels=int(hcg['channels']),
                     csi_time_steps=int(hcg['time_steps']),
                     csi_patch_c=int(hcg['patch_c']),
                     csi_patch_t=int(hcg['patch_t']),
                     geo_dropout=float(mcg.get('geo_dropout', 0.0)),
                     pc_in_dim={'xyz': 3, 'mat6': 6, 'mat8': 8}.get(
                         env_source, 3)).to(device)
    ema_view = model.csi_only_view()
    ema = CSIEMATargetEncoder(ema_view, base_momentum=cfg['ema']
                              ['base_momentum']).to(device)
    pcfg = mcg['predictor']
    predictor = Predictor(dim=int(mcg['dim']), num_tokens=model.num_tokens,
                          depth=int(pcfg['depth']), num_heads=int(pcfg['num_heads']),
                          ffn_dim=int(pcfg['ffn_dim'])).to(device)
    p1_head = P1Head(int(mcg['dim'])).to(device) if scene_mode != 'none' else None
    print(f"scene_mode={scene_mode} target=csi_only: "
          f"{model.n_scene_tokens} pc + {model.num_tokens - model.n_scene_tokens} csi "
          f"= {model.num_tokens} tokens; model "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M, predictor "
          f"{sum(p.numel() for p in predictor.parameters()) / 1e6:.2f}M")

    # ---- P1 目标表（逐生产 8 频带平均幅度（1,8)；窗口现算）
    p1_table = (torch.as_tensor(
        np.stack([corpus.scene_p1(si) for si in range(len(corpus.scenes))]),
        device=device) if p1_head is not None else None)      # (S, 1, 8)

    # ---- pc patch provider（逐生产缓存；key=scene_key 房间共享）
    provider = PatchProvider(n_patches=int(mcg.get('n_patches', 64)),
                             patch_size=int(mcg.get('patch_size', 32)))

    # ---- channel_std 统计量（train 语料现算——chver 感知由数据本身保证）
    if model.tokenizer.input_norm_mode == 'channel_std':
        mean, std = compute_channel_stats(
            DataLoader(SionnaHarV2PCDataset(corpus, train_idx,
                                            cache_max_gb=dc.get('cache_max_gb', 6)),
                       batch_size=dc['batch_size'], shuffle=False,
                       num_workers=n_workers, collate_fn=base.pc_collate), device)
        model.tokenizer.set_input_stats(mean, std)
        ema.encoder.tokenizer.set_input_stats(mean, std)
        print('input_norm=channel_std: 预训语料统计已装入两分支')

    # ---- 优化器（ndim<=1 与 mask_token 不衰减——D17 纪律）
    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        (no_decay_params if (p.ndim <= 1 or name.endswith('mask_token'))
         else decay_params).append(p)
    for m in (predictor, p1_head):
        if m is not None:
            for p in m.parameters():
                (no_decay_params if p.ndim <= 1 else decay_params).append(p)
    optimizer = torch.optim.AdamW(
        [{'params': decay_params, 'weight_decay': cfg['optim']['weight_decay']},
         {'params': no_decay_params, 'weight_decay': 0.0}],
        lr=cfg['optim']['lr'])
    total_steps = steps_per_epoch * cfg['optim']['epochs']
    warmup_steps = steps_per_epoch * cfg['optim']['warmup_epochs']

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch, global_step, best_val = 0, 0, float('inf')
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['online_state'])
        ema.load_state_dict(ckpt['ema_state'])
        predictor.load_state_dict(ckpt['predictor_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        scheduler.load_state_dict(ckpt['scheduler_state'])
        if p1_head is not None and ckpt.get('p1_state'):
            p1_head.load_state_dict(ckpt['p1_state'])
        start_epoch = ckpt['epoch'] + 1
        global_step = ckpt['global_step']
        best_val = ckpt.get('best_val_loss', float('inf'))
        print(f'resumed from {args.resume} at epoch {start_epoch}')

    mcfg_k = cfg['mask']
    token_rate = float(mcfg_k.get('token_mask_rate', 0.5))
    rect_c = int(mcfg_k.get('rect_c', 2))
    rect_t = int(mcfg_k.get('rect_t', 3))
    link_prob = float(mcfg_k.get('link_dropout_prob', 0.3))
    p1_w = float(cfg.get('p1', {}).get('weight', 0.3))
    p1_ramp = int(cfg.get('p1', {}).get('ramp_epochs', 5))
    grid_c = int(hcg['channels'] // hcg['patch_c'])
    grid_t = int(hcg['time_steps'] // hcg['patch_t'])
    n_csi_tokens = grid_c * grid_t
    rng = np.random.RandomState(cfg['seed'] + 2)

    csv_path = os.path.join(save_dir, 'train_log.csv')
    if start_epoch == 0 and not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='') as f:
            csv.writer(f).writerow(['epoch', 'loss', 'p1', 'ztgt_std',
                                    'mask_rate', 'lr', 'momentum',
                                    'val_loss', 'val_expl_var'])

    for epoch in range(start_epoch, cfg['optim']['epochs']):
        model.train()
        predictor.train()
        epoch_loss, epoch_steps = 0.0, 0
        acc = {'p1': 0.0, 'ztgt': 0.0, 'mask': 0.0}
        progress = tqdm(loader, total=steps_per_epoch, desc=f'epoch {epoch + 1}')
        for i, batch in enumerate(progress):
            if args.limit_train_batches > 0 and i >= steps_per_epoch:
                break
            csi = batch['csi'].to(device, non_blocking=True)
            bsz = csi.size(0)

            # CSI 掩码：网格 (8,10) 上 (rect_c×rect_t) 块 + 整通道行 drop
            grid_mask = torch.from_numpy(build_grid_mask(
                mask_rng, bsz, grid_c, grid_t, rect_c, rect_t,
                token_rate, link_prob)).to(device)

            sg = base.scene_grouped_inputs(model, batch, provider, device,
                                           rng, 0.0)
            _, _, scen_eff, aux = sg
            drop_mask = aux[0] if aux is not None else None
            z_ctx, scene_tokens_pre = forward_context(model, csi, grid_mask,
                                                      sg, drop_mask)
            with torch.no_grad():
                z_tgt = ema(csi)
            z_hat = predictor(z_ctx)
            n_scene = model.n_scene_tokens
            loss = F.smooth_l1_loss(z_hat[:, n_scene:], z_tgt)

            p1_v = 0.0
            if p1_head is not None and n_scene > 0:
                lam = p1_w * min(1.0, (epoch + 1) / max(1, p1_ramp))
                p1_loss = base.p1_loss_fn(p1_head, z_hat[:, :n_scene],
                                          p1_table, scen_eff)
                loss = loss + lam * p1_loss
                p1_v = float(p1_loss.item())
            if not torch.isfinite(loss):
                print(f'[warn] non-finite loss at epoch {epoch + 1} step {i}; skip')
                continue

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            progress_frac = global_step / max(1, total_steps)
            momentum_used = ema.update(ema_view, progress=progress_frac)
            global_step += 1
            if tb_writer is not None:
                tb_writer.add_scalar('Loss/train_step', loss.item(), global_step)

            epoch_loss += loss.item()
            epoch_steps += 1
            acc['p1'] += p1_v
            acc['ztgt'] += z_tgt.std(dim=0).mean().item()
            acc['mask'] += grid_mask.float().mean().item()
            progress.set_postfix(loss=f'{loss.item():.4f}',
                                 ztgt_std=f"{acc['ztgt'] / max(1, epoch_steps):.4f}")

        n = max(1, epoch_steps)
        val_loss, val_ev = (ssl_val_evaluate(model, ema, predictor, val_loader,
                                             device, provider)
                            if val_loader else (None, None))
        print(f"Epoch:{epoch + 1}, loss:{epoch_loss / n:.6f}, "
              f"p1:{acc['p1'] / n:.4f}, ztgt_std:{acc['ztgt'] / n:.4f}, "
              f"mask:{acc['mask'] / n:.4f}"
              + (f', val:{val_loss:.6f} ev:{val_ev:.4f}' if val_loss is not None
                 else ''))
        if tb_writer is not None:
            for k, v in (('Loss/train_epoch', epoch_loss / n),
                         ('Loss/p1', acc['p1'] / n),
                         ('Metrics/ztgt_std', acc['ztgt'] / n),
                         ('Metrics/token_mask_rate', acc['mask'] / n),
                         ('Optim/lr', scheduler.get_last_lr()[0]),
                         ('Optim/ema_momentum', momentum_used or 0.0)):
                tb_writer.add_scalar(k, v, epoch + 1)
            if val_loss is not None:
                tb_writer.add_scalar('Val/loss', val_loss, epoch + 1)
                tb_writer.add_scalar('Val/explained_var', val_ev, epoch + 1)
        with open(csv_path, 'a', newline='') as f:
            csv.writer(f).writerow(
                [epoch + 1, f'{epoch_loss / n:.6f}', f"{acc['p1'] / n:.6f}",
                 f"{acc['ztgt'] / n:.4f}", f"{acc['mask'] / n:.4f}",
                 scheduler.get_last_lr()[0], momentum_used]
                + ([f'{val_loss:.6f}', f'{val_ev:.4f}'] if val_loss is not None
                   else ['', '']))

        ckpt = {'online_state': model.state_dict(), 'ema_state': ema.state_dict(),
                'predictor_state': predictor.state_dict(),
                'p1_state': p1_head.state_dict() if p1_head is not None else None,
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(), 'epoch': epoch,
                'global_step': global_step, 'best_val_loss': best_val, 'config': cfg}
        torch.save(ckpt, os.path.join(save_dir, 'last.pth'))
        if val_loss is not None and val_loss < best_val:
            best_val = val_loss
            ckpt['best_val_loss'] = best_val
            torch.save(ckpt, os.path.join(save_dir, 'best_val.pth'))
            print(f'  [best] val {best_val:.6f} -> best_val.pth')
        if (epoch + 1) % cfg['log']['save_every_epochs'] == 0:
            torch.save(ckpt, os.path.join(save_dir, f'epoch_{epoch + 1:03d}.pth'))

    if tb_writer is not None:
        tb_writer.close()
    print('v2 pc csi pretraining done.')


if __name__ == '__main__':
    main()

"""har_sionna_har_downstream.py — sionna_har 真实感合成 HAR 下游
（Phase HAR-SYN，PROJECT_LOG D74）。

任务：10 类单人活动分类（sionna_har HAR 区 seq_id<840，10 类 × 84 完全均衡）。
两轴实验（预训轴 × 条件化轴）：
  预训轴   har_probe / har_finetune 用 2500 场景定位语料 ckpt（PC_pc_sionna，
           部分迁移——transformer blocks/norm/场景支路迁移；CSI tokenizer 因
           (2,256)→(256,300) 几何不同随机重初始化并如实报告清单）
           vs har_scratch（随机初始化下界）
  条件化轴 --scene-mode pc（房间环境点云，主）| none（CSI-only）| onehot（房间
           id 查表对照）| shuffled（pc 本体 + eval 期批内场景错配——反捷径）

协议对齐 room638 Phase PC-HAR：按类分层 85/15（seed 3407+17，多方法共用）、
mirror 口径无 val、last-model headline；指标 overall acc + 每类 acc + 混淆矩阵
（results.json）。数据层零归一化（陷阱 9）；channel_std 统计量 = train split。

数据集事实（D74，判读时须记住）：v1 人体信道为解析叠加且 LOS 阻挡项是频域
平坦常数（能量跳变捷径存在）；多人区不可用已剔除；环境基线占比小。

Run from XRF55_HAR/（先 python export_har_env_pc.py 生成 ../data/har_env_pc/）。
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

from csi_jepa.sionna_har_data import (SionnaHarCorpus, SionnaHarDataset,
                                      sionna_har_collate, load_amp)
from csi_jepa.pointcloud import PCSIJEPA, PatchProvider


class ClsHead(torch.nn.Module):
    "镜像 classification_head 协议：mean-pool 全 token → LN → Linear(n_classes)。"

    def __init__(self, dim=256, n_classes=10):
        super().__init__()
        self.norm = torch.nn.LayerNorm(dim)
        self.fc = torch.nn.Linear(dim, n_classes)

    def forward(self, tokens):
        return self.fc(self.norm(torch.mean(tokens, dim=1)))


_ENV_CACHE = {}


def corpus_env(corpus, scene_idx):
    "房间点云缓存（下标 = scenario id）。"
    if scene_idx not in _ENV_CACHE:
        _ENV_CACHE[scene_idx] = corpus.scene_env_points(scene_idx)
    return _ENV_CACHE[scene_idx]


def scene_tokens_for(encoder, provider, corpus, batch, device, perm=None):
    "唯一场景分组 pc tokens（perm 非 None = eval 期场景错配，fp 脚本同款）。"
    scen = batch['scenario'].to(device)
    scen_eff = scen[perm] if perm is not None else scen
    if encoder.scene_mode == 'none':
        return None
    uniq, inv = torch.unique(scen_eff, return_inverse=True)
    # key 按 corpus 下标取（scenario id = corpus.scenes 下标；不可用批内位置索引）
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
def evaluate(encoder, head, loader, device, provider, corpus, eval_perm=False):
    "返回 (preds (N,), labels (N,))。eval_perm = 批内场景错配（shuffled 控制挡）。"
    encoder.eval()
    head.eval()
    preds, labels = [], []
    for batch in tqdm(loader, desc='eval'):
        csi = batch['csi'].to(device)
        perm = torch.randperm(csi.size(0), device=device) if eval_perm else None
        s_tokens = scene_tokens_for(encoder, provider, corpus, batch, device, perm)
        z = encoder(csi, scene_tokens=s_tokens)
        preds.append(head(z).argmax(dim=1).cpu().numpy())
        labels.append(batch['label'].numpy())
    return np.concatenate(preds), np.concatenate(labels)


def main():
    parser = argparse.ArgumentParser('sionna_har 合成 HAR 下游')
    parser.add_argument('--method', required=True,
                        choices=['har_probe', 'har_finetune', 'har_scratch'])
    parser.add_argument('--pretrained', type=str, default=None,
                        help='2500 场景预训 ckpt（probe/finetune 必填；scratch 免）')
    parser.add_argument('--config', type=str, default='configs/har_sionna_har.yaml')
    parser.add_argument('--scene-mode', type=str, default=None,
                        choices=['pc', 'none', 'onehot', 'shuffled'])
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--label-fraction', type=float, default=1.0)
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
    print(f'Available downstream resources: {device}; method = {args.method}')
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
    corpus = SionnaHarCorpus(seq_dir=dc.get('seq_dir'), env_dir=dc.get('env_dir'))
    tr, te = corpus.stratified_split(train_frac=dc.get('train_frac', 0.85),
                                     seed=cfg['seed'])
    if args.label_fraction < 1.0:
        rng = np.random.RandomState(cfg['seed'] + 11)
        labels_tr = corpus.labels()[tr]
        keep = []
        for ci in range(corpus.n_classes):
            ids = tr[labels_tr == ci]
            ids = rng.permutation(ids)
            keep += ids[:max(1, int(round(len(ids) * args.label_fraction)))].tolist()
        tr = np.sort(np.array(keep))
    print(f'train {len(tr)} / test {len(te)} | classes {corpus.n_classes} '
          f'({", ".join(corpus.class_names)})')
    n_workers = int(dc.get('num_workers', 4))
    train_loader = DataLoader(SionnaHarDataset(corpus, tr),
                              batch_size=dc['batch_size'], shuffle=True,
                              num_workers=n_workers, collate_fn=sionna_har_collate)
    test_loader = DataLoader(SionnaHarDataset(corpus, te),
                             batch_size=dc['batch_size'], shuffle=False,
                             num_workers=n_workers, collate_fn=sionna_har_collate)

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
    hcg = cfg['har_csi']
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
                       geo_dropout=float(mcg.get('geo_dropout', 0.0))).to(device)
    n_transfer = n_skip = 0
    if ckpt is not None:
        # 形状不匹配的键（CSI tokenizer 因 (2,256)->(256,300) 几何不同）剔除后加载
        # ——即 transformer blocks/norm/场景支路权重迁移，CSI tokenizer 随机重初始化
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

    # ---- channel_std 统计量（train split，模型内 buffer——陷阱 9）
    if encoder.tokenizer.input_norm_mode == 'channel_std':
        m, sd = [], []
        for i in tr:
            amp = load_amp(corpus.samples[int(i)]['csi_path'])   # (256, 300)
            m.append(amp.mean(axis=1))
            sd.append(amp.std(axis=1))
        mean = torch.as_tensor(np.mean(m, axis=0), device=device).unsqueeze(-1)
        std = torch.as_tensor(np.std(np.stack(sd), axis=0),
                              device=device).clamp(min=1e-6).unsqueeze(-1)
        encoder.tokenizer.set_input_stats(mean, std)
        print('input_norm=channel_std: train-split 统计量已装入')

    head = ClsHead(int(mcg['dim']), corpus.n_classes).to(device)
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

    torch.save({'method': args.method, 'scene_mode': scene_mode,
                'encoder_state': encoder.state_dict(),
                'head_state': head.state_dict(), 'epoch': epochs},
               os.path.join(run_dir, 'last.pth'))

    # ---- 测试集（分层 held-out 15%；shuffled 在此施加批内场景错配）
    saved = torch.load(os.path.join(run_dir, 'last.pth'), map_location=device)
    encoder.load_state_dict(saved['encoder_state'])
    head.load_state_dict(saved['head_state'])
    preds, labels = evaluate(encoder, head, test_loader, device, _PROVIDER,
                             corpus, eval_perm=eval_scene_perm)
    acc = float((preds == labels).mean())
    per_class = {}
    for ci, name in enumerate(corpus.class_names):
        m = labels == ci
        per_class[name] = float((preds[m] == ci).mean()) if m.sum() else float('nan')
    cm = np.zeros((corpus.n_classes, corpus.n_classes), dtype=int)
    for p_, l_ in zip(preds, labels):
        cm[l_, p_] += 1
    print(f'\n==== results ({args.method}, scene_mode={scene_mode}'
          f'{", eval-perm" if eval_scene_perm else ""}) ====')
    print(f'  overall acc {acc:.3f} ({(preds == labels).sum()}/{len(labels)})')
    for name, a in per_class.items():
        print(f'  {name:14s} {a:.3f}')
    if tb_writer is not None:
        tb_writer.add_scalar('Acc/test', acc, 0)
        tb_writer.close()

    out_path = args.save_json or os.path.join(run_dir, 'results.json')
    with open(out_path, 'w') as f:
        json.dump({'run_name': run_name, 'method': args.method,
                   'pretrained': args.pretrained, 'head_arch': 'pool',
                   'scene_mode': scene_mode, 'eval_scene_perm': eval_scene_perm,
                   'label_fraction': args.label_fraction,
                   'transfer': {'tensors': n_transfer, 'skipped': n_skip},
                   'n_train': len(tr), 'n_test': len(te),
                   'accuracy': acc, 'per_class_acc': per_class,
                   'confusion_matrix': cm.tolist(),
                   'class_names': corpus.class_names}, f, indent=2)
    print(f'saved: {out_path}')


if __name__ == '__main__':
    main()

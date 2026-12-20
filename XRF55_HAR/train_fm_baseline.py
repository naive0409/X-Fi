"""train_fm_baseline.py — 环境→空室基线代理模型训练/评测（ChannelFM-GT 式迁移，D86）。

监督 = 生成机扩产 RT 基线（baselines_fm/manifest.json，mat_jitter=0，房间池与
v2 下游不相交）。按房间切分 90/10；指标：归一化域 NMSE + 复数余弦相似度 +
零对照（预测训练房间归一化基线均值——生死判据）。训练后 dump 全部实例的
预测基线（去归一化）到 ../data/fm_baseline_pred/ 供下游 --baseline-source fm。

Run from XRF55_HAR/:
  CUDA_VISIBLE_DEVICES=0 conda run -n xfi python train_fm_baseline.py \
      --config configs/fm_baseline.yaml --run-name FMbase
"""
import argparse
import json
import os
from datetime import datetime

import numpy as np
import torch
import yaml
from tqdm import tqdm

from csi_jepa.fm_baseline import (FmBaselineCorpus, FmBaselineNet, fm_loss)


def main():
    ap = argparse.ArgumentParser('环境→空室基线代理模型')
    ap.add_argument('--config', type=str, default='configs/fm_baseline.yaml')
    ap.add_argument('--run-name', type=str, default=None)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--limit-train-batches', type=int, default=0)
    ap.add_argument('--dump-only', action='store_true',
                    help='跳过训练，用现有 last.pth dump 预测基线')
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.epochs is not None:
        cfg['optim']['epochs'] = args.epochs

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'device: {device}')
    torch.manual_seed(cfg['seed'])

    run_name = (args.run_name or datetime.now().strftime('%Y%m%d_%H%M%S'))
    run_dir = os.path.join(cfg['log']['save_dir'], run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'config.yaml'), 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    corpus = FmBaselineCorpus(mat_dir=cfg['data'].get('mat_dir'),
                              fm_dir=cfg['data'].get('fm_dir'),
                              train_frac=cfg['data'].get('train_frac', 0.9),
                              seed=cfg['seed'])
    tr, te = corpus.splits()
    assert not (set(tr.tolist()) & set(te.tolist()))
    tr_rooms, te_rooms = corpus.train_rooms, corpus.test_rooms

    model = FmBaselineNet(dim=cfg['model']['dim'], depth=cfg['model']['depth'],
                          heads=cfg['model']['num_heads'],
                          ffn=cfg['model']['ffn']).to(device)
    print(f'params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')
    optim = torch.optim.AdamW(model.parameters(), lr=cfg['optim']['lr'],
                              weight_decay=cfg['optim']['weight_decay'])
    epochs = cfg['optim']['epochs']
    batch = cfg['data']['batch_size']

    def feats_tgts(insts):
        feats = [corpus.features(i) for i in insts]
        tgs = [corpus.target(i) for i in insts]
        return feats, tgs

    def batches(idx, shuffle, epochs_n=1):
        for _ in range(epochs_n):
            order = np.random.permutation(idx) if shuffle else idx
            for s in range(0, len(order), batch):
                yield order[s:s + batch]

    last_path = os.path.join(run_dir, 'last.pth')
    if not args.dump_only:
        log_rows = []
        for epoch in range(epochs):
            model.train()
            ep_loss, n = 0.0, 0
            for bidx in tqdm(batches(tr, shuffle=True),
                             total=(len(tr) + batch - 1) // batch,
                             desc=f'epoch {epoch + 1}'):
                insts = [corpus.instances[int(i)] for i in bidx]
                feats, tgs = feats_tgts(insts)
                patches = torch.as_tensor(np.stack([f['patches'] for f in feats]),
                                          device=device)
                cn = torch.as_tensor(np.stack([f['center_norm'] for f in feats]),
                                     device=device)
                tx = torch.as_tensor(np.stack([f['tx'] for f in feats]),
                                     device=device)
                rx = torch.as_tensor(np.stack([f['rx'] for f in feats]),
                                     device=device)
                tgt = torch.as_tensor(np.stack([t[0] for t in tgs]), device=device)
                lrms = torch.as_tensor(np.array([t[1] for t in tgs]),
                                       dtype=torch.float32, device=device)
                pred, log_rms = model(patches, cn, tx, rx)
                loss = fm_loss(pred, log_rms, tgt, lrms)
                optim.zero_grad(); loss.backward(); optim.step()
                ep_loss += loss.item(); n += 1
            print(f'Epoch:{epoch + 1}, loss:{ep_loss / max(1, n):.6f}')
            log_rows.append([epoch + 1, f'{ep_loss / max(1, n):.6f}'])
            torch.save({'model_state': model.state_dict(), 'epoch': epoch,
                        'config': cfg}, last_path)
        with open(os.path.join(run_dir, 'train_log.csv'), 'w') as f:
            f.write('epoch,loss\n')
            for r in log_rows:
                f.write(','.join(map(str, r)) + '\n')

    # ---- 载入最后权重并评测（NMSE/cos-sim + 零对照）+ dump 全部预测
    saved = torch.load(last_path, map_location=device)
    model.load_state_dict(saved['model_state'])

    def feats_tgts(insts):
        feats = [corpus.features(i) for i in insts]
        tgs = [corpus.target(i) for i in insts]
        return feats, tgs

    @torch.no_grad()
    def predict(insts):
        model.eval()
        preds, tgts, rmsl = [], [], []
        for s in tqdm(range(0, len(insts), batch), desc='predict'):
            insts_b = insts[s:s + batch]
            feats, tgs = feats_tgts(insts_b)
            patches = torch.as_tensor(np.stack([f['patches'] for f in feats]),
                                      device=device)
            cn = torch.as_tensor(np.stack([f['center_norm'] for f in feats]),
                                 device=device)
            tx = torch.as_tensor(np.stack([f['tx'] for f in feats]), device=device)
            rx = torch.as_tensor(np.stack([f['rx'] for f in feats]), device=device)
            pred, _ = model(patches, cn, tx, rx)
            preds.append(pred.cpu().numpy())
            tgts.append(np.stack([t[0] for t in tgs]))
            rmsl += [t[1] for t in tgs]
        return np.concatenate(preds), np.concatenate(tgts), np.array(rmsl)

    def nmse_cos(pred_n, tgt_n):
        "归一化域 NMSE（dB，逐实例均值）+ 复数余弦相似度均值。(N,7,2,128) 布局。"
        p = pred_n.reshape(len(pred_n), -1)
        t = tgt_n.reshape(len(tgt_n), -1)
        nmse = 10 * np.log10(((p - t) ** 2).sum(axis=1) / np.maximum((t ** 2).sum(axis=1), 1e-12))
        pc = (pred_n[:, :, 0, :].reshape(len(pred_n), -1)
              + 1j * pred_n[:, :, 1, :].reshape(len(pred_n), -1))
        tc = (tgt_n[:, :, 0, :].reshape(len(tgt_n), -1)
              + 1j * tgt_n[:, :, 1, :].reshape(len(tgt_n), -1))
        cos = np.abs(np.einsum('ij,ij->i', pc, tc.conj())) / np.maximum(
            np.linalg.norm(pc, axis=1) * np.linalg.norm(tc, axis=1), 1e-12)
        return float(nmse.mean()), float(cos.mean())

    # 零对照：训练房间归一化基线均值（恒量）
    tr_t = np.stack([corpus.target(corpus.instances[int(i)])[0] for i in tr[:400]])
    zero = tr_t.mean(axis=0)[None]

    results = {}
    for name, idx in (('test', te), ('train', tr[:400])):
        insts = [corpus.instances[int(i)] for i in idx[:400]]
        pn, tn, _ = predict(insts)
        nmse, cos = nmse_cos(pn, tn)
        zn = np.repeat(zero, len(insts), axis=0)
        znmse, zcos = nmse_cos(zn, tn)
        results[name] = {'nmse_db': nmse, 'cos': cos,
                         'zero_nmse_db': znmse, 'zero_cos': zcos}
        print(f'{name}: NMSE {nmse:.2f} dB (零对照 {znmse:.2f}) | '
              f'cos {cos:.4f} (零对照 {zcos:.4f}) | n={len(insts)}')
    with open(os.path.join(run_dir, 'results.json'), 'w') as f:
        json.dump({'run_name': run_name, 'epochs': saved.get('epoch'),
                   'metrics': results,
                   'note': 'NMSE 在 RMS 归一化域（论文同式）；零对照 = '
                           '训练房间归一化基线均值（学不到东西的下界）',
                   'split': {'train_rooms': len(tr_rooms),
                             'test_rooms': len(te_rooms)}}, f, indent=2)

    # ---- dump 预测基线（去归一化）→ 下游 --baseline-source fm
    # 覆盖全部实例（新房间池 + twin 组）：twin = v2 下游房间（Δ(fm) 消费对象）
    out_dir = os.path.join('..', 'data', 'fm_baseline_pred')
    os.makedirs(out_dir, exist_ok=True)
    dump_insts = list(corpus.instances) + list(corpus.twins)
    pn_all, _, rms_all = predict(dump_insts)
    for k, inst in enumerate(dump_insts):
        p = pn_all[k]                                      # (7,2,128) re/im
        csi = (p[:, 0, :] + 1j * p[:, 1, :]) * (10 ** rms_all[k])
        np.savez_compressed(os.path.join(out_dir, inst['file']),
                            csi=csi.astype(np.complex64))
    print(f'dumped {len(dump_insts)} 预测基线 -> {out_dir}')


if __name__ == '__main__':
    main()

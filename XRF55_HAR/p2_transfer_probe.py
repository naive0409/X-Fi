"""p2_transfer_probe.py — P2 跨场景迁移探针（Phase PC 机制诊断，D65）。

问题：pc 场景表征是否编码了**可跨场景泛化**的 几何→多径统计 映射（onehot 的 id 查表
结构性做不到）？做法：冻结已训 ckpt，抽每场景场景特征（pc = PointPatchTokenizer 均值
池化 + TX 坐标；onehot = id embedding），偶数 id 场景拟合 Linear → 11 维位置边际多径
统计（8 频带功率 + n_paths/first_delay/gain，来自 csi.npz + link_summary.csv），奇数
id 场景测试。地板 = 全局均值预测器（nMSE=1.0）。判别力证据 = pc nMSE<1 且 < onehot。

背景（D65）：池化场景槽位式的训练期物理辅助头存在结构性混淆——联合注意力让任何
scene_mode 的槽位都能从 CSI 上下文路由逐快照信息（实测 onehot 的 rich-P2 反而最低
0.057 vs pc 0.130），故判别力只能靠跨场景迁移口径测。方差分解：目标场景间方差占比
63.6%（频带功率）~95%（径数），语料支持判别。

用法（XRF55_HAR/ 下）：conda run -n xfi python p2_transfer_probe.py
  可选 --ckpt <pc 模式 ckpt>（默认 PC_pc_sionna/last.pth；rich-P2 重训后传
  PC_pcrich_sionna/last.pth）与 --ckpt-onehot <onehot ckpt>。
"""

import sys, json, os
sys.path.insert(0, '.')
import numpy as np, torch

from csi_jepa.pc_data import PCSceneCorpus
from csi_jepa.pointcloud import build_scene_patches

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
corpus = PCSceneCorpus(sionna_root='../sionna_dataset/dataset')
S = len(corpus.scenes)

# ---- 目标：每场景 11 维位置边际多径统计（前 90% 快照均值，全局标准化）
mats = [corpus.scene_p2rich(si) for si in range(S)]
T = min(m.shape[0] for m in mats)
raw = np.stack([m[:T].mean(axis=0) for m in mats]).astype(np.float64)   # (S,11)
mu, sd = raw.mean(0), raw.std(0) + 1e-9
Y = (raw - mu) / sd
gm = Y.mean(axis=0)                                                      # 全局均值地板

# ---- 特征
def tx_pos(si):
    meta = json.load(open(f'../sionna_dataset/scenes/{corpus.scenes[si]["key"]}/metadata.json'))
    ap = meta['aps'][0]
    return np.array([ap['x'], ap['y'], ap['z']])

def pc_feats(ckpt):
    sd_ = ckpt['online_state']
    tok_sd = {k[len('patch_net.'):]: v for k, v in sd_.items() if k.startswith('patch_net.')}
    from csi_jepa.pointcloud import PointPatchTokenizer
    net = PointPatchTokenizer(256, geo_dropout=0.0)
    net.load_state_dict(tok_sd); net.eval().to(device)
    feats = np.zeros((S, 256), dtype=np.float32); txs = np.zeros((S, 3))
    with torch.no_grad():
        for si in range(S):
            xyz = np.asarray(corpus.scene_env_points(si), dtype=np.float32)
            pk = build_scene_patches(xyz, 64, 32)
            pt = torch.as_tensor(pk['patches']).unsqueeze(0).to(device)
            cn = torch.as_tensor(pk['center_norm']).unsqueeze(0).float().to(device)
            feats[si] = net(pt, cn).mean(dim=1).squeeze(0).cpu().numpy()
            txs[si] = tx_pos(si)
    txs = (txs - txs.mean(0)) / (txs.std(0) + 1e-9)
    return np.concatenate([feats, txs], axis=1)                          # 几何+TX坐标

def oh_feats(ckpt):
    emb = ckpt['online_state']['scene.emb.weight'].cpu().numpy()          # (S,256)
    return emb

def ridge_fit(X, Y, lam=1.0):
    d = X.shape[1]
    A = X.T @ X + lam * np.eye(d)
    return np.linalg.solve(A, X.T @ Y)                                    # (d,11)

def evaluate(name, F):
    ids = np.array([int(corpus.scenes[i]['key'].split('_')[1]) for i in range(S)])
    tr, te = ids % 2 == 0, ids % 2 == 1
    W = ridge_fit(F[tr], Y[tr])
    pred_te, pred_tr = F[te] @ W, F[tr] @ W
    floor = ((Y[te] - gm) ** 2).mean()
    mse = ((Y[te] - pred_te) ** 2).mean()
    print(f'{name:10s} test nMSE {mse/floor:6.3f} (floor=1.00; <1 = 泛化优于全局均值) | '
          f'train fit {((Y[tr]-pred_tr)**2).mean()/((Y[tr]-gm)**2).mean():6.3f} | '
          f'场景间可解释方差 {(1-mse/floor):6.1%}')
    return mse / floor

import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='pc_checkpoints/PC_pc_sionna/last.pth',
                help='被探针的 pc 模式 ckpt（如 rich-P2 重训后的 PC_pcrich_sionna/last.pth）')
ap.add_argument('--ckpt-onehot', default='pc_checkpoints/PC_onehot_sionna/last.pth')
args = ap.parse_args()
ckpt_pc = torch.load(args.ckpt, map_location=device)
ckpt_oh = torch.load(args.ckpt_onehot, map_location=device)
print('== P2 跨场景迁移探针（偶 id 拟合 / 奇 id 测试，1250/1250）==')
r_pc = evaluate('pc+TX', pc_feats(ckpt_pc))
r_oh = evaluate('onehot', oh_feats(ckpt_oh))
r_tx = evaluate('TX-only', np.stack([tx_pos(i) for i in range(S)])
                .astype(np.float32))
print(f'\n判读：pc nMSE {r_pc:.3f} vs onehot {r_oh:.3f} vs TX-only {r_tx:.3f}（floor 1.0）——'
      f'pc 显著<1 且 <onehot → 几何→多径映射可泛化，P2 路线激活')

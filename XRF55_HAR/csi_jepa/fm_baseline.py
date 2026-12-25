"""fm_baseline：环境→空室基线代理模型（ChannelFM-GT 式迁移，PROJECT_LOG §13.16/D86）。

任务：G(材质感知点云 40960×6, tx, 7×rx) → 空室基线 CSI (7,128) 复数。
监督 = 生成机扩产的 RT 基线（baselines_fm/，mat_jitter=0 干净标注，房间池与
v2 下游 400 间不相交——"可部署"零泄漏）。确定性回归（RT 固定种子），无对抗/
路径集/匈牙利匹配（与 ChannelFM-GT 的差异如实记录——论文 GAN 服务于变长路径
生成，本任务输出确定）。

表示：每实例从 40960×6 (xyz+σ,ε,t) 取种子化 2048 子集 → 64 patch × 32 点 × 6
（build_scene_patches in_dim=6）；tx/rx 坐标（房间 bbox 归一化）各成 token，
拼 72 token → 2×PreLNBlock 融合 → 池化 ⊕ 每-RX embedding → 共享 MLP → 7×256
（128 re + 128 im）+ log-RMS 标量。
目标：基线除以自身 RMS（归一化域回归）+ log10(RMS) 还原量级。
"""
import json
import os

import numpy as np
import torch
from torch import nn

from csi_jepa.pointcloud import PointPatchTokenizer
from jepa_modules import PreLNBlock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # XRF55_HAR
MAT_DIR = os.path.join(ROOT, '..', 'data', 'har_env_pc_mat')
FM_DIR = os.path.join(ROOT, '..', 'sionna_har_dataset_v2', 'baselines_fm')


class FmBaselineCorpus:
    """代理模型语料：manifest 实例 → (材质点云 patches, tx/rx 归一化坐标, 目标)。"""

    def __init__(self, mat_dir=MAT_DIR, fm_dir=FM_DIR, train_frac=0.9,
                 seed=3407):
        self.mat_dir, self.fm_dir = mat_dir, fm_dir
        with open(os.path.join(fm_dir, 'manifest.json')) as f:
            man = json.load(f)
        entries = man['instances'] if isinstance(man, dict) else man
        # twin=True = v2 400 房的无抖动孪生（下游房间！）——**不进代理训练/评测**
        #（零泄漏：代理训练/测试只看新房间池），仅用于预测 dump（下游 Δ(fm) 消费）
        self.twins = [e for e in entries if e.get('twin')]
        pool = [e for e in entries if not e.get('twin')]
        self.instances = []
        for e in pool:
            room, layout = int(e['room']), int(e['layout'])
            self.instances.append({'room': room, 'layout': layout,
                                   'file': e.get('file',
                                                 f"room{room}_L{layout}.npz")})
        # 房间级切分（同房间两布局不跨侧）
        rooms = sorted({i['room'] for i in self.instances})
        rng = np.random.RandomState(seed)
        rooms = rng.permutation(rooms)
        k = int(round(len(rooms) * train_frac))
        self.train_rooms = set(rooms[:k].tolist())
        self.test_rooms = set(rooms[k:].tolist())
        for i in self.instances:
            i['split'] = 'train' if i['room'] in self.train_rooms else 'test'
        self._mat_cache, self._tgt_cache = {}, {}
        n_tr = sum(1 for i in self.instances if i['split'] == 'train')
        print(f'fm_baseline 语料: 新房间池 {len(self.instances)} 实例 / '
              f'{len(rooms)} 房间（train {n_tr} / test '
              f'{len(self.instances) - n_tr}）；twin 组 {len(self.twins)} '
              f'实例仅预测 dump（v2 下游房间，零训练泄漏）')

    def splits(self):
        idx = np.arange(len(self.instances))
        tr = idx[np.array([i['split'] == 'train' for i in self.instances])]
        te = idx[np.array([i['split'] == 'test' for i in self.instances])]
        return tr, te

    def _mat(self, room):
        if room not in self._mat_cache:
            with np.load(os.path.join(self.mat_dir, f'scene_{room}.npz')) as f:
                self._mat_cache[room] = (np.asarray(f['xyz_mat']),
                                         np.asarray(f['bbox']))
        return self._mat_cache[room]

    def features(self, inst):
        "实例 dict -> (patches (64,32,6) f32, center_norm (64,3), tx/rx 归一化 (3,)+(7,3))"
        room, layout = int(inst['room']), int(inst['layout'])
        xyz_mat, bbox = self._mat(room)
        lo, hi = bbox[0], bbox[1]
        span = np.maximum(hi - lo, 1e-6)
        rng = np.random.RandomState(hash((room, layout)) % 2**31)
        sel = rng.choice(len(xyz_mat), size=2048, replace=False)
        pts = xyz_mat[sel]                                   # (2048,6)
        geo = pts[:, :3]
        lo2, hi2 = geo.min(axis=0), geo.max(axis=0)
        span2 = np.maximum(hi2 - lo2, 1e-6)
        # FPS 64 中心（xyz）+ kNN 32 分组（手写——与 build_scene_patches 同式样）
        c0 = int(np.argmax(np.linalg.norm(geo - geo.mean(axis=0), axis=1)))
        selc = np.empty(64, dtype=np.int64); selc[0] = c0
        dist = np.linalg.norm(geo - geo[c0], axis=1)
        for i in range(1, 64):
            j = int(np.argmax(dist)); selc[i] = j
            dist = np.minimum(dist, np.linalg.norm(geo - geo[j], axis=1))
        centers = geo[selc]
        d2 = ((geo[None] - centers[:, None]) ** 2).sum(-1)
        idxp = np.argsort(d2, axis=1)[:, :32]
        patches = pts[idxp].astype(np.float32)               # (64,32,6)
        patches[:, :, :3] = (2.0 * (patches[:, :, :3] - lo2) / span2 - 1.0)  # D94b
        center_norm = (2.0 * (centers - lo2) / span2 - 1.0).astype(np.float32)
        nrm = lambda c: (2.0 * (np.asarray(c, dtype=np.float64) - lo) / span
                         - 1.0).astype(np.float32).clip(-3, 3)
        tx = nrm(self.tx_of(inst)); rxs = nrm(self.rx_of(inst))
        return {'patches': patches, 'center_norm': center_norm,
                'tx': tx, 'rx': rxs}

    def tx_of(self, inst):
        "tx (3,)：baselines_fm npz（生成机同件）。"
        return self._fm_npz(inst)['tx']

    def rx_of(self, inst):
        "rx (7,3)。"
        return self._fm_npz(inst)['rx']

    def _fm_npz(self, inst):
        key = (int(inst['room']), int(inst['layout']))
        if key not in self._tgt_cache:
            with np.load(os.path.join(self.fm_dir, inst['file'])) as f:
                self._tgt_cache[key] = {'csi': np.asarray(f['csi']),
                                        'tx': np.asarray(f['tx']),
                                        'rx': np.asarray(f['rx'])}
        return self._tgt_cache[key]

    def target(self, inst):
        "实例 dict -> (norm (7,2,128) f32, log_rms float)。"
        b = self._fm_npz(inst)['csi']                         # (7,128) c64
        rms = float(np.sqrt((np.abs(b) ** 2).mean()))
        norm = np.stack([b.real, b.imag], axis=1).astype(np.float32) / max(rms, 1e-12)
        return norm, float(np.log10(max(rms, 1e-12)))


class FmBaselineNet(nn.Module):
    "材质点云 + 收发 token → 融合 Transformer → 每-RX 解码 → 7×256（re/im）。"

    def __init__(self, dim=128, depth=2, heads=4, ffn=512):
        super().__init__()
        self.dim = dim
        self.patch_net = PointPatchTokenizer(dim=dim, in_dim=6)
        self.tx_mlp = nn.Sequential(nn.Linear(3, 64), nn.GELU(),
                                    nn.Linear(64, dim))
        self.rx_mlp = nn.Sequential(nn.Linear(3, 64), nn.GELU(),
                                    nn.Linear(64, dim))
        self.blocks = nn.ModuleList(
            [PreLNBlock(dim, heads, ffn, 0.0) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(dim)
        self.rx_emb = nn.Embedding(8, dim)                   # 7 rx + padding
        self.dec = nn.Sequential(nn.Linear(dim * 2, 512), nn.GELU(),
                                 nn.Linear(512, 256))
        self.rms_head = nn.Sequential(nn.Linear(dim, 64), nn.GELU(),
                                      nn.Linear(64, 1))

    def forward(self, patches, center_norm, tx, rx):
        """patches (B,64,32,6)；center_norm (B,64,3)；tx (B,3)；rx (B,7,3)
        → (pred (B,7,2,128) 归一化 re/im, log_rms (B,))。"""
        pt = self.patch_net(patches, center_norm)             # (B,64,dim)
        tx_t = self.tx_mlp(tx).unsqueeze(1)                   # (B,1,dim)
        rx_t = self.rx_mlp(rx)                                # (B,7,dim)
        tok = torch.cat([pt, tx_t, rx_t], dim=1)              # (B,72,dim)
        for blk in self.blocks:
            tok = blk(tok)
        pooled = self.norm_out(tok.mean(dim=1))               # (B,dim)
        log_rms = self.rms_head(pooled).squeeze(-1)
        dec_in = torch.cat([pooled.unsqueeze(1).expand(-1, rx_t.size(1), -1),
                            rx_t], dim=-1)                    # (B,7,2dim)
        out = self.dec(dec_in).reshape(rx_t.size(0), 7, 2, 128)
        return out, log_rms


def fm_loss(pred, log_rms, tgt_norm, tgt_logrms):
    "归一化 re/im MSE + 0.1×log-RMS MSE。"
    return (torch.nn.functional.mse_loss(pred, tgt_norm)
            + 0.1 * torch.nn.functional.mse_loss(
                log_rms, tgt_logrms))

"""room515_data：ESP32 room515 真实 HAR 数据集（D96，对齐 room638_data 接口）。

消费 build_515_cache.py 的缓存（data/room515_cache/）：
  csi_amp.npy (N,128,300) f32 幅度（1 RX × 128 SC；burst 感知重采样 3s@100Hz 网格）
  labels.npy  (N,) int32（5 类：空房间/正常走过/快走急停/快速挥手/原地热身）
  mask5.npy   (N,) bool（True = 5 类任务样本；双人 = False 预留）
  meta.json   逐样本记录 + TX/RX 位置

场景支路：全库共享同一真实扫描点云 data/room515_map/env_room515.npz（xyz 3D /
xyz_itx 4D / xyz_itx_irx 5D，由 export_515_env_pc.py 生成）——每样本相同场景
tokens（"已知环境"条件化口径）；env_source ∈ {pc, pc_tx, pc_trx}。

划分：按 5 类分层 + 会话级留出两种：
  seen-scenes（见过场景/没见样本）：样本级分层 85/15（全部 8 会话混合，seed 固定）
  unseen-sessions（未见会话=未见收发布置同房间）：按会话留出（如 S04_P2 整场测试；
  同房间但人/时段不同——严格说仍是"见过场景"，515 只有一个房间；跨房间 unseen
  需 sim→real 或 638 互测）
"""
import json
import os

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # XRF55_HAR
CACHE = os.path.join(REPO, '..', 'data', 'room515_cache')
ENV_NPZ = os.path.join(REPO, '..', 'data', 'room515_map', 'env_room515.npz')

ENV_SOURCES = {'pc': 'xyz', 'pc_tx': 'xyz_itx', 'pc_trx': 'xyz_itx_irx'}


class Room515HAR:
    "缓存装载 + 两种划分。不含任何归一化（channel_std 在模型内 buffer）。"

    def __init__(self, cache_dir=CACHE, env_source='pc', env_npz=ENV_NPZ):
        assert env_source in ENV_SOURCES, env_source
        self.env_source = env_source
        self.env_npz = env_npz
        self.csi = np.load(os.path.join(cache_dir, 'csi_amp.npy'), mmap_mode='r')
        labels = np.load(os.path.join(cache_dir, 'labels.npy'))
        mask5 = np.load(os.path.join(cache_dir, 'mask5.npy'))
        with open(os.path.join(cache_dir, 'meta.json')) as f:
            self.meta = json.load(f)
        self.class_names = list(self.meta['task5_names'])
        self.n_classes = len(self.class_names)
        self.idx = np.sort(np.nonzero(mask5)[0])
        self.labels = labels[self.idx].copy()
        self.sessions = np.array([m['session'] for m in self.meta['samples']])[self.idx]

    def env_points(self):
        "环境点云 (M, 3/4/5)，按 env_source 取列；调用方负责 z-score 附加列。"
        with np.load(self.env_npz, allow_pickle=True) as f:
            pts = np.asarray(f[ENV_SOURCES[self.env_source]], dtype=np.float32)
        return pts

    def env_norm_stats(self):
        "附加列 z-score 统计：(mean, std) 长度 = D-3；pc 臂返回 None。"
        with np.load(self.env_npz, allow_pickle=True) as f:
            if self.env_source == 'pc':
                return None
            if self.env_source == 'pc_tx':
                return (np.asarray([f['itx_mean'][0]], dtype=np.float32),
                        np.asarray([f['itx_std'][0]], dtype=np.float32))
            return (np.asarray(f['trx_mean'], dtype=np.float32),
                    np.asarray(f['trx_std'], dtype=np.float32))

    def split(self, mode='seen', holdout_session=None, train_frac=0.85,
              seed=3407, fold=None, num_folds=5):
        """mode='seen'：样本级分层 85/15（见过场景/没见样本）。
        mode='session'：整场 holdout_session 留出（未见会话；如 'S04_P2_01'）。
        mode='kfold'：分层 k-fold（fold=k 为 test，其余为 train）——小样本
        压噪声的标准做法（D96：5-fold × test 33–34）。"""
        rng = np.random.RandomState(seed + 17)
        if mode == 'seen':
            tr, te = [], []
            for ci in range(self.n_classes):
                ids = self.idx[self.labels == ci]
                ids = rng.permutation(ids)
                k = int(round(len(ids) * train_frac))
                tr += ids[:k].tolist()
                te += ids[k:].tolist()
            return np.sort(np.array(tr)), np.sort(np.array(te)), \
                f'seen-scenes stratified {train_frac}'
        if mode == 'kfold':
            assert fold is not None and 0 <= fold < num_folds, (fold, num_folds)
            folds = [[] for _ in range(num_folds)]
            for ci in range(self.n_classes):
                ids = self.idx[self.labels == ci]
                ids = rng.permutation(ids)
                for j, gid in enumerate(ids):
                    folds[j % num_folds].append(int(gid))
            te = np.sort(np.array(folds[fold]))
            tr = np.sort(np.array([g for j in range(num_folds) if j != fold
                                   for g in folds[j]]))
            return tr, te, f'{num_folds}-fold fold{fold}'
        if mode == 'session':
            assert holdout_session in set(self.sessions), holdout_session
            te = self.idx[self.sessions == holdout_session]
            tr = self.idx[self.sessions != holdout_session]
            return np.sort(tr), np.sort(te), f'unseen-session {holdout_session}'
        raise ValueError(mode)


class Room515Dataset(torch.utils.data.Dataset):
    "样本 = (amp (128,300) f32, label int, scene 'room515')。"

    def __init__(self, corpus: Room515HAR, indices):
        self.corpus = corpus
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        gi = int(self.indices[i])
        amp = np.array(self.corpus.csi[gi])                  # (128,300) copy
        return {'csi': amp,
                'label': int(self.corpus.labels[gi]),
                'scene': 'room515',
                'global_idx': gi}


def room515_collate(batch):
    "原始值堆叠（陷阱 9）。csi (B,128,300) float32。"
    return {
        'csi': torch.FloatTensor(np.stack([b['csi'] for b in batch])),
        'label': torch.LongTensor([b['label'] for b in batch]),
        'scene': [b['scene'] for b in batch],
        'global_idx': torch.LongTensor([b['global_idx'] for b in batch]),
    }

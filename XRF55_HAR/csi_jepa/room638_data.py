"""room638_data：Intel5300 room638 真实 HAR 数据集（Phase PC-HAR，PROJECT_LOG §12.8/D67）。

消费 build_room638_cache.py 的缓存（data/room638_cache/）：
  csi_amp.npy (N, 90, 1600) f32 幅度（3 RX × 30 SC，未归一化——陷阱 9）
  labels.npy  (N,) int32（13 类索引，暴力 = -1）
  task13_mask.npy (N,) bool（True = 属于 13 类 HAR 任务）
  meta.json   逐样本记录 + TX/RX 位置（机理解释用，非模型输入）

场景支路：全数据集共享同一清理点云 data/room638_map/map_cleaned.pcd（封门+剔外，
build_room638_map.py 产物）——每样本场景 tokens 相同（"已知环境"条件化口径）。

划分：按 task13 类分层、seed 固定的 train/test 85/15（一次划分多方法共用——
Phase A mirror 口径，last-model headline）。short 文件已在缓存构建时过滤。
"""
import json
import os

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # XRF55_HAR
CACHE = os.path.join(REPO, '..', 'data', 'room638_cache')
MAP_PCD = os.path.join(REPO, '..', 'data', 'room638_map', 'map_cleaned.pcd')

# 重复变体合并（人工口径 2026-12-02：kicksim1–3→kicksim、punchsim1–3→punchsim、
# kickleft/right→kick、punchleft/right→punch；kicksim 与 kick 为不同情境，不互并）
ACTION_MERGE = {
    'kicksim1': 'kicksim', 'kicksim2': 'kicksim', 'kicksim3': 'kicksim',
    'punchsim1': 'punchsim', 'punchsim2': 'punchsim', 'punchsim3': 'punchsim',
    'kickleft': 'kick', 'kickright': 'kick',
    'punchleft': 'punch', 'punchright': 'punch',
}
# 修正后标准任务（18 类，全部 1108 样本入任务）；B=单人 / C=双人 归属
TASK18 = ['standstill', 'walk', 'sit', 'standup', 'wave', 'bend', 'jump',
          'kicksim', 'punchsim',
          'approach', 'leave', 'handshake', 'highfive', 'pointleft', 'pointright',
          'push', 'kick', 'punch']
DOMAIN18 = {**{n: 'B' for n in TASK18[:9]}, **{n: 'C' for n in TASK18[9:]}}
DOMAIN13 = {**{n: 'B' for n in TASK18[:7]}, **{n: 'C' for n in TASK18[7:]}}

# 重复变体合并（人工口径 2026-12-02：kicksim1–3→kicksim、punchsim1–3→punchsim、

class Room638HAR:
    """缓存装载 + 分层划分。不含任何归一化（channel_std 在模型内 buffer）。"""

    def __init__(self, cache_dir=CACHE, domain='all', violence='include',
                 session=None):
        """两个正交参数（人工要求可配置）：
          domain='all'|'B'|'C'   任务域
          violence='include'|'exclude'
            include（修正后标准）：暴力保留、变体合并（kicksim1–3→kicksim 等）
              → 18 类（all）/ 9 类（B/C）
            exclude（首轮误口径，仅复现用）：暴力排除 → 13 类（all）/ 7 类（B）/ 6 类（C）"""
        self.cache_dir = cache_dir
        self.csi = np.load(os.path.join(cache_dir, 'csi_amp.npy'), mmap_mode='r')
        self.labels = np.load(os.path.join(cache_dir, 'labels.npy'))
        self.mask13 = np.load(os.path.join(cache_dir, 'task13_mask.npy'))
        with open(os.path.join(cache_dir, 'meta.json')) as f:
            self.meta = json.load(f)
        ses = np.array([m['session'] for m in self.meta['samples']])
        actions = [ACTION_MERGE.get(m['action'], m['action'])
                   for m in self.meta['samples']]
        if violence == 'include':
            self.class_names = [n for n in TASK18
                                if domain == 'all' or DOMAIN18[n] == domain]
        else:                                # exclude：13/7/6 类
            self.class_names = [n for n in self.meta['task13_names']
                                if domain == 'all' or DOMAIN13[n] == domain]
        self.n_classes = len(self.class_names)
        remap = {n: i for i, n in enumerate(self.class_names)}
        idx = np.arange(len(self.labels))
        if domain != 'all':
            idx = idx[ses == domain]
        if violence == 'exclude':
            idx = idx[self.mask13[idx]]
        self.labels = self.labels.copy()
        for i in idx:
            self.labels[i] = remap[actions[i]]
        self.idx = np.sort(idx)              # 任务样本的全局索引
        with open(MAP_PCD) as f:             # 只读头部校验存在性
            first = f.readline()
        assert first.startswith('#'), f'{MAP_PCD} 非 PCD'

    def load_map_points(self):
        "清理版环境点云 (M,4) [x,y,z,intensity]（模型只用 xyz）。"
        pts = []
        with open(MAP_PCD) as f:
            header = True
            for line in f:
                if header:
                    if line.startswith('DATA'):
                        header = False
                    continue
                v = line.split()
                pts.append([float(v[0]), float(v[1]), float(v[2]), float(v[3])])
        return np.asarray(pts, dtype=np.float32)

    def stratified_split(self, train_frac=0.85, seed=3407):
        "按类分层 train/test（task13 样本内）。返回 (train_idx, test_idx) 全局索引。"
        rng = np.random.RandomState(seed + 17)
        tr, te = [], []
        for ci in range(self.n_classes):
            ids = self.idx[self.labels[self.idx] == ci]
            ids = rng.permutation(ids)
            k = int(round(len(ids) * train_frac))
            tr += ids[:k].tolist()
            te += ids[k:].tolist()
        return np.sort(np.array(tr)), np.sort(np.array(te))


class Room638Dataset(torch.utils.data.Dataset):
    "样本 = (amp (90,1600) f32, label int, scene 'room638')。"

    def __init__(self, corpus: Room638HAR, indices):
        self.corpus = corpus
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        gi = int(self.indices[i])
        amp = np.array(self.corpus.csi[gi])                  # (90, 1600) f32 copy
        return {'csi': amp,
                'label': int(self.corpus.labels[gi]),
                'scene': 'room638',
                'global_idx': gi}


def room638_collate(batch):
    "原始值堆叠（陷阱 9）。csi (B,90,1600) float32。"
    return {
        'csi': torch.FloatTensor(np.stack([b['csi'] for b in batch])),
        'label': torch.LongTensor([b['label'] for b in batch]),
        'scene': [b['scene'] for b in batch],
        'global_idx': torch.LongTensor([b['global_idx'] for b in batch]),
    }

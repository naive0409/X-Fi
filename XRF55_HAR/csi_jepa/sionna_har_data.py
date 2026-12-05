"""sionna_har_data：sionna_har_dataset 单人 HAR 语料（Phase HAR-SYN，PROJECT_LOG D74）。

消费 sionna_har_dataset/sequences/（只读）：
  csi.npz    csi (T,2,1,128) complex128（逐帧、2 RX × 128 SC）+ csi_nohuman (2,128)
  meta.json  room / subjects / activities / persons / rf{fc 2.452G, 128 SC, 100 Hz}

任务区 = seq_id < 840（实测口径：全单人、10 类 × 84 完全均衡；840–1379 多人区
v1 为空室基线复刻、人体效应缺失（har_build.py "v1 多人暂用基线"），1380+ 为
PI 补充区——本轮均不用，见 D74）。

CSI 表示（D74 决定）：幅度 |CSI| -> (256, 300) f32，通道 rx-major（RX0 的
128 SC + RX1 的 128 SC）；T 统一 300，267 帧 walk 系序列以该序列自身逐通道
均值填充（避免 channel_std 归一后填充区呈非常数偏置）。数据层零归一化
（陷阱 9）；channel_std 统计量由下游脚本按 train split 装入模型 buffer。

场景支路：每序列房间 -> ../data/har_env_pc/scene_<id>.npz（export_har_env_pc.py
产物；xyz_fps 2048 点优先，与 pc_data.scene_env_points 同约定）。
"""
import glob
import json
import os

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # XRF55_HAR
SEQ_DIR = os.path.join(REPO, '..', 'sionna_har_dataset', 'sequences')
ENV_DIR = os.path.join(REPO, '..', 'data', 'har_env_pc')
HAR_ZONE_SEQS = 840                   # HAR 任务区边界（实测：84×10 均衡）
T_CANON = 300                         # 3s × 100Hz 标称帧数
# 与 sionna_gen/har_build.ACTIVITIES 同序（标签索引稳定）
ACTIVITIES = ['walk', 'walk_slow', 'jog', 'stand_idle', 'wave', 'type_keyboard',
              'sit_down', 'stand_up', 'fall', 'bend_pickup']


class SionnaHarCorpus:
    """HAR 区装载 + 分层划分。不含任何归一化（陷阱 9）。"""

    def __init__(self, seq_dir=SEQ_DIR, env_dir=ENV_DIR, n_har=HAR_ZONE_SEQS):
        self.seq_dir, self.env_dir = seq_dir, env_dir
        self.samples = []                 # dict(seq_id, room, key, label, csi_path)
        for d in sorted(glob.glob(os.path.join(seq_dir, 'seq_*')))[:n_har]:
            seq_id = int(os.path.basename(d).split('_')[1])
            with open(os.path.join(d, 'meta.json')) as f:
                m = json.load(f)
            act = m['activities'][0]
            assert act in ACTIVITIES, f'seq_{seq_id}: 未知活动 {act}'
            self.samples.append({'seq_id': seq_id, 'room': int(m['room']),
                                 'key': f'scene_{int(m["room"])}',
                                 'label': ACTIVITIES.index(act),
                                 'csi_path': os.path.join(d, 'csi.npz')})
        self.class_names = list(ACTIVITIES)
        self.n_classes = len(ACTIVITIES)
        self.rooms = sorted({s['room'] for s in self.samples})
        # fp 脚本同构：scenes 下标 = scenario id（onehot 用；key 供点云装载）
        self.scene_id = {f'scene_{r}': i for i, r in enumerate(self.rooms)}
        self.scenes = [{'key': f'scene_{r}'} for r in self.rooms]
        print(f'sionna_har HAR 区: {len(self.samples)} 序列 × {self.n_classes} 类, '
              f'{len(self.rooms)} 房间')

    def labels(self):
        return np.array([s['label'] for s in self.samples])

    def stratified_split(self, train_frac=0.85, seed=3407):
        "按类分层 train/test。返回 (train_idx, test_idx)——corpus.samples 下标。"
        labels = self.labels()
        rng = np.random.RandomState(seed + 17)          # room638 同款偏移
        tr, te = [], []
        for ci in range(self.n_classes):
            ids = np.flatnonzero(labels == ci)
            ids = rng.permutation(ids)
            k = int(round(len(ids) * train_frac))
            tr += ids[:k].tolist()
            te += ids[k:].tolist()
        return np.sort(np.array(tr)), np.sort(np.array(te))

    def scene_env_points(self, scene_idx):
        "房间点云：xyz_fps 优先（pc_data.scene_env_points 同约定）。"
        path = os.path.join(self.env_dir,
                            self.scenes[scene_idx]['key'] + '.npz')
        with np.load(path) as f:
            return np.asarray(f['xyz_fps'] if 'xyz_fps' in f.files else f['xyz'],
                              dtype=np.float32)


def load_amp(csi_path):
    "csi.npz -> (256,300) f32 幅度（rx-major；267 帧逐通道均值填充到 300）。"
    with np.load(csi_path) as f:
        csi = f['csi']                               # (T,2,1,128) complex128
    amp = np.abs(csi[:, :, 0, :]).astype(np.float32)  # (T,2,128)
    amp = amp.reshape(amp.shape[0], -1).T             # (256,T) rx-major
    t = amp.shape[1]
    if t < T_CANON:              # walk 系 267 帧：逐通道均值填充
        pad = np.repeat(amp.mean(axis=1, keepdims=True), T_CANON - t, axis=1)
        amp = np.concatenate([amp, pad], axis=1)
    return np.ascontiguousarray(amp[:, :T_CANON])


class SionnaHarDataset(torch.utils.data.Dataset):
    "样本 = dict(csi (256,300) f32 幅度, label, scenario, scene_key, seq_id)。"

    def __init__(self, corpus: SionnaHarCorpus, indices):
        self.corpus = corpus
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        s = self.corpus.samples[int(self.indices[i])]
        return {'csi': load_amp(s['csi_path']),
                'label': s['label'],
                'scenario': self.corpus.scene_id[s['key']],
                'scene_key': s['key'],
                'seq_id': s['seq_id']}


def sionna_har_collate(batch):
    "原值堆叠（陷阱 9）。csi (B,256,300) float32。"
    return {'csi': torch.FloatTensor(np.stack([b['csi'] for b in batch])),
            'label': torch.LongTensor([b['label'] for b in batch]),
            'scenario': torch.LongTensor([b['scenario'] for b in batch]),
            'scene_key': [b['scene_key'] for b in batch],
            'seq_id': torch.LongTensor([b['seq_id'] for b in batch])}

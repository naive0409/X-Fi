"""sionna_har_v2_pc_data：v2 语料的 PCSIJEPA 预训适配（复制 v1 方法，D84）。

PC_pc_sionna（2500 定位语料预训）同款方法复制到 sionna_har_dataset_v2：
  - scenes = 3756 个生产（房间级 env_pc：data/har_env_pc/scene_<room>.npz，
    与下游 --scene-mode pc 同一来源；同房间多生产共享 env）
  - 样本 = (生产, 窗口)：csi = 窗切片 rx0+rx1 幅度 (256,300) f32（与下游
    V2WindowDataset 逐位同款）
  - tokenizer 几何与下游一致（patch_c 32 / patch_t 30 → 8×10 = 80 tokens），
    v2 预训 ckpt 可近全量迁移进下游 PCSIJEPA（v1 ckpt 是 (1,8) 网格，迁移
    时 tokenizer 权重形状不匹配被跳过）
  - 划分：生产级 85/15（seed 3407+17，与下游 V2WindowDataset 同种子同
    逻辑——预训语料缺省只含 train 生产，零测试泄漏；include_test=True
    可显式纳入 test 生产窗口（无标签 SSL，协议声明）
"""
import glob
import json
import os
from collections import OrderedDict

import numpy as np

try:                     # 生成机（sionna env）无 torch——仅 Dataset 类需要
    import torch
except ImportError:      # 语料类（纯 numpy）仍可独立冒烟
    torch = None

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # XRF55_HAR
ROOT = os.path.dirname(REPO)                                         # X-Fi
SEQ_DIR = os.path.join(ROOT, 'sionna_har_dataset_v2', 'productions')
WIN_DIR = os.path.join(ROOT, 'sionna_har_dataset_v2', 'windows')
ENV_DIR = os.path.join(ROOT, '..', 'data', 'har_env_pc')


def load_windows_index(win_dir=WIN_DIR):
    "(prod, [窗口列表]) 有序映射——按 (prod, t0) 去重（README §6）。"
    wins = {}
    for f in sorted(glob.glob(os.path.join(win_dir, '*.jsonl'))):
        with open(f) as fh:
            for line in fh:
                w = json.loads(line)
                wins[(w['prod'], w['t0_frame'])] = w
    by_prod = OrderedDict()
    for (prod, t0), w in sorted(wins.items()):
        by_prod.setdefault(prod, []).append((t0, w))
    return by_prod


class SionnaHarV2PCSceneCorpus:
    """v2 生产的 PCSIJEPA 预训语料（duck-interface 同 PCSceneCorpus）。

    scenes = train-split 生产（include_test=True 显式纳入 test 生产窗口，
    无标签 SSL 协议声明）；stratify 生产级 85/15（种子与下游一致）。
    """

    def __init__(self, seq_dir=SEQ_DIR, win_dir=WIN_DIR, env_dir=ENV_DIR,
                 train_frac=0.85, seed=3407, split='prod',
                 include_test=False, max_prods=None):
        self.seq_dir, self.win_dir, self.env_dir = seq_dir, win_dir, env_dir
        self.by_prod = load_windows_index(win_dir)
        prods = sorted(self.by_prod.keys())
        if max_prods:
            prods = prods[:max_prods]

        # ---- 生产级划分（与下游 V2WindowDataset 同种子同逻辑）
        rng = np.random.RandomState(seed + 17)
        tr_prods, te_prods = [], []
        strata = OrderedDict()
        for p in prods:
            ws = self.by_prod[p]
            key = (('pplcnt', ws[0][1]['count']) if any(x[1]['count'] > 1
                                                        for x in ws)
                   else ('single', ws[0][1]['identities'][0]))
            strata.setdefault(key, []).append(p)
        for key in sorted(strata, key=lambda k: tuple(map(str, k))):
            ids = np.array(sorted(strata[key]))
            ids = rng.permutation(ids)
            k = int(round(len(ids) * train_frac))
            tr_prods += ids[:k].tolist()
            te_prods += ids[k:].tolist()
        self.train_prod_ids = sorted(int(p) for p in tr_prods)
        self.test_prod_ids = sorted(int(p) for p in te_prods)
        use = set(self.train_prod_ids + (self.test_prod_ids
                                         if include_test else []))
        self.include_test = bool(include_test)

        # ---- scenes：生产即场景（env 按房间共享）
        self.scenes = []
        self.prod_ids = []
        for p in prods:
            if p not in use:
                continue
            room = self.by_prod[p][0][1]['room']
            self.scenes.append({'key': f'scene_{room}', 'prod': int(p),
                                'room': int(room),
                                'env_path': os.path.join(
                                    self.env_dir, f'scene_{room}.npz')})
            self.prod_ids.append(int(p))
        self.scene_id = {s['key']: i for i, s in enumerate(self.scenes)}
        self._lengths = None
        self._env_cache = {}

    def windows_of(self, prod):
        "该生产的窗口 (t0, w) 列表。"
        return self.by_prod.get(int(prod), [])

    def lengths(self):
        "逐生产窗口数（内存表，不碰磁盘）。"
        if self._lengths is None:
            self._lengths = [len(self.windows_of(s['prod']))
                             for s in self.scenes]
        return self._lengths

    def global_index(self):
        "[(scene_idx, win_idx)] 扁平样本表。"
        out = []
        for si, s in enumerate(self.scenes):
            for wi in range(len(self.windows_of(s['prod']))):
                out.append((si, wi))
        return out

    def scene_env_points(self, scene_idx):
        "房间 env_pc（xyz_fps 优先；实例级缓存）。"
        p = self.scenes[scene_idx]['env_path']
        if p not in self._env_cache:
            path = p
            if not os.path.exists(path):
                # 回退：2500 库场景目录内的 env_pc（本机无 data/har_env_pc 时）
                room = self.scenes[scene_idx]['room']
                path = os.path.join(ROOT, 'sionna_dataset', 'dataset',
                                    f'scene_{room}', 'env_pc.npz')
            with np.load(path) as f:
                self._env_cache[p] = np.asarray(
                    f['xyz_fps'] if 'xyz_fps' in f.files else f['xyz'],
                    dtype=np.float32)
        return self._env_cache[p]

    def split(self, mode='prod', test_scenes=None):
        "(train_idx, test_idx, note)——窗口索引的划分（按生产分组）。"
        rng = np.random.RandomState(3407 + 17)
        by_room = OrderedDict()
        for si, s in enumerate(self.scenes):
            by_room.setdefault(s['key'], []).append(si)
        if mode == 'room':
            rooms = sorted(by_room)
            held = set(rng.permutation(rooms)[:80].tolist())
            tr, te = [], []
            for r, sis in by_room.items():
                (te if r in held else tr).extend(sis)
            return tr, te, f'loso-room {len(held)} 间留出'
        tr, te = [], []
        rng2 = np.random.RandomState(3407 + 17)
        for r, sis in by_room.items():
            ids = np.array(sorted(sis))
            ids = rng2.permutation(ids)
            k = int(round(len(ids) * 0.85))
            tr += ids[:k].tolist()
            te += ids[k:].tolist()
        return tr, te, '生产分层 85/15'

    # ---- P1 目标（逐生产 8 频带平均幅度 (1,8)；窗口现算，最多抽 4 窗）
    def scene_p1(self, scene_idx):
        s = self.scenes[scene_idx]
        wins = self.windows_of(s['prod'])
        vals = []
        for t0, w in wins[:4]:
            with np.load(os.path.join(self.seq_dir,
                                      f'prod_{s["prod"]:05d}', 'csi.npz')) as f:
                csi = f['csi'][t0:t0 + 300]
            amp = np.abs(csi[:, :2, :]).astype(np.float32)
            amp = amp.reshape(amp.shape[0], -1).T           # (256, 300)
            bands = amp.reshape(8, 32, amp.shape[1]).mean(axis=1)  # (8, 300)
            vals.append(bands.mean(axis=1))
        return np.asarray(np.mean(vals, axis=0), dtype=np.float32)[None, :]


if torch is not None:
    class SionnaHarV2PCDataset(torch.utils.data.Dataset):
        """逐窗口样本：csi (256,300) f32 幅度（raw 口径；与下游同布局）。"""

        def __init__(self, corpus, samples, cache_max_gb=6.0):
            self.corpus = corpus
            self.samples = np.asarray(samples, dtype=object)
            self._cache = OrderedDict()                  # prod -> csi 数组
            self._cache_bytes = 0
            self._cache_max_bytes = int(cache_max_gb * 1e9)

        def _prod_csi(self, prod):
            if prod in self._cache:
                self._cache.move_to_end(prod)
                return self._cache[prod]
            path = os.path.join(self.corpus.seq_dir,
                                f'prod_{prod:05d}', 'csi.npz')
            with np.load(path) as f:
                csi = f['csi']                           # (T, n_rx, 128) c64
            self._cache[prod] = csi
            if len(self._cache) > self._cache_max_bytes:
                self._cache.popitem(last=False)
            return csi

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, i):
            si, wi = self.samples[i]
            s = self.corpus.scenes[int(si)]
            t0, w = self.corpus.windows_of(s['prod'])[wi]
            csi = self._prod_csi(s['prod'])[int(t0):int(t0) + 300]
            amp = np.abs(csi[:, :2, :]).astype(np.float32)      # (300,2,128)
            amp = np.ascontiguousarray(
                amp.reshape(amp.shape[0], -1).T)                # (256,300)
            return {'csi': amp,
                    'label_xy': np.zeros(2, dtype=np.float32),
                    'scenario': int(si),
                    't_idx': int(wi),
                    'scene_key': f"prod_{s['prod']:05d}"}


def pc_collate(batch):
    "原值堆叠（陷阱 9）。csi (B,256,300) float32；label_xy 占位零。"
    import torch
    return {'csi': torch.FloatTensor(np.stack([b['csi'] for b in batch])),
            'label_xy': torch.FloatTensor(np.stack([b['label_xy']
                                                    for b in batch])),
            'scenario': torch.LongTensor([b['scenario'] for b in batch]),
            't_idx': torch.LongTensor([b['t_idx'] for b in batch]),
            'scene_key': [b['scene_key'] for b in batch]}

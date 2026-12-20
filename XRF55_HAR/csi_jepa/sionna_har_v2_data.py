"""sionna_har_v2_data：sionna_har_dataset_v2 三任务语料（Phase HAR-SYN v2，D75）。

消费 sionna_har_dataset_v2/（只读；命名约定 2026-12-05：pplcnt=people counting、
pplid=people identification、pc 专指点云）：
  productions/prod_*/csi.npz   csi (T,7,128) c64，T=600（fall 300）；n_rx 全库恒 7
  windows/w_*.jsonl            训练窗口索引（3s 窗 stride 0.5s；不落盘，即席切片）
  baselines/room<r>_L<l>.npz   空室基线三件套（本 reader 不消费）

三任务口径（同一窗口索引、同一生产级划分）：
  har    单人窗（count==1）-> 10 类活动标签
  pplcnt 全部窗 -> 人数 4 类（count 1-4 -> 0-3；类不平衡 91:3:3:3 由下游加权 CE 处理）
  pplid  单人窗 -> 42 类身份（排序名单索引；实测每身份恰 404 窗）

划分红线（README §6）：窗口重叠 250/300 帧，必须按生产单元切——production_split
对全部 3096 生产做一次 85/15（seed 3407），三任务共用同一份 test 生产集；
分层键 = 单人生产 (标签组, 身份)、pplcnt 生产 n_persons（组由窗口标签集派生，
不读 meta.json：fall 单窗 / sit 双标签 / 其余单标签；pi 组并入同标签单人流）。

CSI 表示与 v1 逐位同款：切窗 [t0:t0+300]（全库窗口恰 300 帧零填充），幅度 |·|
取 rx0+rx1 -> (256,300) f32 rx-major；数据层零归一化（陷阱 9），channel_std
统计量由下游脚本按 train 子样装入（含磁盘缓存）。
"""
import glob
import json
import os
import sys
from collections import OrderedDict

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # XRF55_HAR
ROOT = os.path.dirname(REPO)
SEQ_DIR = os.path.join(ROOT, 'sionna_har_dataset_v2', 'productions')
WIN_DIR = os.path.join(ROOT, 'sionna_har_dataset_v2', 'windows')
ENV_DIR = os.path.join(REPO, '..', 'data', 'har_env_pc')
T_CANON = 300                          # 3s × 100Hz，全库窗口恰此长
N_RX_USED = 2                          # 与 v1 口径一致：rx0+rx1
TASKS = ('har', 'pplcnt', 'pplid')
# 与 sionna_gen/har_build.ACTIVITIES 同序（标签索引稳定）
ACTIVITIES = ['walk', 'walk_slow', 'jog', 'stand_idle', 'wave', 'type_keyboard',
              'sit_down', 'stand_up', 'fall', 'bend_pickup']
# PI 基座级协议：近重复基座对（体型三元组欧氏距离 <0.03，D81b 体型分析）——
# 剔除每对第二成员（pplid_base=True 时生效）；d0/d1 抽样合并为同基座类
PI_DROP_NEAR_DUP_BASES = {'female_adult_police_02',
                          'original_male_adult_construction_03',
                          'original_male_adult_police_04'}


def load_windows(win_dir=WIN_DIR):
    "跨 12 个 jsonl 装载窗口索引，按 (prod, t0_frame) 去重（README §6）。"
    wins = {}
    for f in sorted(glob.glob(os.path.join(win_dir, '*.jsonl'))):
        with open(f) as fh:
            for line in fh:
                w = json.loads(line)
                wins[(w['prod'], w['t0_frame'])] = w
    return sorted(wins.values(), key=lambda w: (w['prod'], w['t0_frame']))


def _prod_strat_key(prod_windows):
    "生产级分层键（不读 meta.json，由窗口标签集派生）。"
    if any(w['count'] > 1 for w in prod_windows):
        return ('pplcnt', prod_windows[0]['count'])       # pplcnt 生产按人数
    labels = {a for w in prod_windows for a in w['activities']}
    if 'fall' in labels:
        grp = 'fall'
    elif {'sit_down', 'stand_up'} <= labels:
        grp = 'sit'                                       # 完整坐-起周期（双标签整体）
    else:
        grp = 'single'                                    # cycle/bend/pi 并入同标签单人流
    return (grp, prod_windows[0]['identities'][0])


class SionnaHarV2Corpus:
    """窗口装载 + 生产级划分 + 任务标签。不含任何归一化（陷阱 9）。"""

    def __init__(self, task='har', seq_dir=SEQ_DIR, win_dir=WIN_DIR,
                 env_dir=ENV_DIR, train_frac=0.85, seed=3407, pc_balanced=False,
                 delta_baseline=False, room_holdout=0, input_mode='raw',
                 awgn_snr_db=None, pplid_base=False, baseline_source='rt',
                 env_source='xyz', link_geom=False, input_repr='amp'):
        assert task in TASKS, task
        assert input_mode in ('raw', 'dev', 'detrend'), input_mode
        assert baseline_source in ('rt', 'fm'), baseline_source
        assert env_source in ('xyz', 'mat8'), env_source
        assert input_repr in ('amp', 'reim'), input_repr
        self.task, self.seq_dir, self.env_dir = task, seq_dir, env_dir
        self.delta_baseline = bool(delta_baseline)   # Δcsi = 窗 − 空室基线（已知空室先验；仅诊断口径）
        self.baseline_source = baseline_source       # 'rt'=RT 空室基线（诊断）| 'fm'=代理预测（可部署，D86）
        self.env_source = env_source                 # 'xyz'=3D 条件化（旧）| 'mat8'=8D 材质辐射点云（D86 追加组）
        self.link_geom = bool(link_geom)             # D：[tx,rx0,rx1] 9 维拼分类头
        self.fm_pred_dir = os.path.join(REPO, '..', 'data', 'fm_baseline_pred')
        self.room_holdout = int(room_holdout)        # >0 = 留房划分（未见房间泛化口径）
        self.pplid_base = bool(pplid_base)           # PI 基座级标签（合并 d0/d1 抽样；剔除近重复基座）
        # 数据版本（信道装配 chver，读首个生产 meta）——channel_std 缓存名
        # 必须区分数据版本：D83b 事故 = 旧 chver3 缓存被 chver4 重跑复用，
        # 归一化统计与新数据失配（下游降幅被污染）
        self.chver = 1
        try:
            probe_meta = os.path.join(self.seq_dir, 'prod_00000', 'meta.json')
            if os.path.exists(probe_meta):
                with open(probe_meta) as f:
                    self.chver = int(json.load(f).get('chver', 1))
        except Exception:
            pass
        # input_mode 口径（train/serving 一致性：部署时必须同样可得）：
        #   'raw'     原始物理 CSI（静态场完美可记忆——D75 raw 域失败口径）
        #   'dev'     接收机等效观测层（har_receiver：栅格偏移+射频响应+相位；
        #             D81 实测 har 0.141≈raw——nuisance 随机化 ≠ 去除，假设证伪）
        #   'detrend' 逐窗复数均值减除（部署可得的 DC 去除——显式去静态；准静态
        #             身体阴影同被移除，stand_idle 类按"低动态能量"线索残存）
        self.input_mode = input_mode
        self.awgn_snr_db = awgn_snr_db
        # CSI 表示：'amp'=幅度 (256,T)（原协议，相位丢弃）| 'reim'=复数线性表示
        # (512,T)（rx-major [re|im]×2RX——相位信息完整携带，2p 可分性相位探针 D87）
        self.input_repr = input_repr
        wins = load_windows(win_dir)
        by_prod = OrderedDict()
        for w in wins:
            by_prod.setdefault(w['prod'], []).append(w)

        # ---- 生产级划分（全生产一次，三任务共用同一份 test 生产集）
        rng = np.random.RandomState(seed + 17)
        tr_prods, te_prods = [], []
        if self.room_holdout > 0:
            # loso-room：留出 N 间全新房间做 test（未见房间泛化口径；房间可交换，
            # 采样矩阵保证活动/人数/身份跨房间近均匀——覆盖度冒烟核验）
            all_rooms = sorted({w['room'] for ws in by_prod.values() for w in ws})
            held = set(rng.permutation(all_rooms)[:self.room_holdout].tolist())
            for pid, ws in by_prod.items():
                (te_prods if ws[0]['room'] in held else tr_prods).append(pid)
            self.held_rooms = sorted(held)
        else:
            strata = OrderedDict()
            for pid, ws in by_prod.items():
                strata.setdefault(_prod_strat_key(ws), []).append(pid)
            for key in sorted(strata, key=lambda k: tuple(map(str, k))):
                ids = np.array(sorted(strata[key]))
                ids = rng.permutation(ids)
                k = int(round(len(ids) * train_frac))
                tr_prods += ids[:k].tolist()
                te_prods += ids[k:].tolist()
        self.train_prods = set(int(p) for p in tr_prods)
        self.test_prods = set(int(p) for p in te_prods)

        # ---- 任务窗口与标签
        if task == 'har':
            keep = lambda w: w['count'] == 1
            label = lambda w: ACTIVITIES.index(w['activities'][0])
            self.class_names = list(ACTIVITIES)
        elif task == 'pplcnt':
            keep = lambda w: True
            label = lambda w: w['count'] - 1                  # 1-4 人 -> 0-3
            self.class_names = ['1p', '2p', '3p', '4p']
        else:                                                 # pplid
            if self.pplid_base:
                ident = lambda w: w['identities'][0].split('__')[0]
                # 基座级：近重复基座对（含其全部 d0/d1 窗口）整体剔除——
                # 否则这些窗口的标签映射会 KeyError（D82 首轮训练机 bug）
                keep = lambda w: (w['count'] == 1
                                  and ident(w) not in PI_DROP_NEAR_DUP_BASES)
            else:
                ident = lambda w: w['identities'][0]
                keep = lambda w: w['count'] == 1
            ids = sorted({ident(w) for w in wins if keep(w)})
            idx = {n: i for i, n in enumerate(ids)}
            label = lambda w: idx[ident(w)]
            self.class_names = ids
        self.n_classes = len(self.class_names)
        self.samples = []
        for w in wins:
            if not keep(w):
                continue
            self.samples.append({'prod': w['prod'], 't0': w['t0_frame'],
                                 'room': w['room'], 'layout': w['layout'],
                                 'label': label(w),
                                 'key': (f"scene_{w['room']}_L{w['layout']}"
                                         if self.env_source == 'mat8'
                                         else f"scene_{w['room']}"),
                                 'split': 'train' if w['prod'] in self.train_prods
                                 else 'test'})
        if task == 'pplcnt' and pc_balanced:
            # 生产级平衡子样：1 人窗抽到与单类多人窗同规模（train 68 / test 12 生产）
            rng_b = np.random.RandomState(seed + 23)
            for split, n_keep in (('train', 68), ('test', 12)):
                single_prods = sorted({s['prod'] for s in self.samples
                                       if s['split'] == split and s['label'] == 0})
                keep_p = set(rng_b.permutation(single_prods)[:n_keep].tolist())
                self.samples = [s for s in self.samples
                                if s['split'] != split or s['label'] != 0
                                or s['prod'] in keep_p]
            print('pplcnt pc_balanced: 1 人窗生产级子样 68/12 生产')

        # ---- 房间/场景表（xyz：room 级共享；mat8：布局感知 (room,layout) 级）
        if self.env_source == 'mat8':
            pairs = sorted({(s['room'], s['layout']) for s in self.samples})
            self.scene_id = {f'scene_{r}_L{l}': i for i, (r, l) in enumerate(pairs)}
            self.scenes = [{'key': f'scene_{r}_L{l}', 'room': r, 'layout': l}
                           for r, l in pairs]
            self.rooms = sorted({r for r, _ in pairs})
        else:
            self.rooms = sorted({s['room'] for s in self.samples})
            self.scene_id = {f'scene_{r}': i for i, r in enumerate(self.rooms)}
            self.scenes = [{'key': f'scene_{r}'} for r in self.rooms]
        n_tr = sum(1 for s in self.samples if s['split'] == 'train')
        mode = f'loso-room {self.room_holdout} 间留出' if self.room_holdout > 0 \
            else f'生产分层 {len(self.train_prods)}/{len(self.test_prods)}'
        print(f'sionna_har_v2 {task}: {len(self.samples)} 窗 × {self.n_classes} 类 '
              f'（train {n_tr} / test {len(self.samples) - n_tr}），'
              f'{len(self.rooms)} 房间，划分 = {mode}')

    def labels(self):
        return np.array([s['label'] for s in self.samples])

    def splits(self):
        "返回 (train 下标数组, test 下标数组)。"
        idx = np.arange(len(self.samples))
        tr = idx[np.array([s['split'] == 'train' for s in self.samples])]
        te = idx[np.array([s['split'] == 'test' for s in self.samples])]
        return tr, te

    def scene_env_points(self, scene_idx):
        "场景点云：xyz=房间 3D（xyz_fps 优先）；mat8=8D 材质辐射点云（D86 追加组）。"
        sc = self.scenes[scene_idx]
        if self.env_source == 'mat8':
            room, layout = sc['room'], sc['layout']
            path = os.path.join(REPO, '..', 'data', 'har_env_pc_mat',
                                f'scene_{room}.npz')
            with np.load(path) as f:
                pts = np.asarray(f['xyz_mat_fps'], dtype=np.float32)   # (2048,6)
            b = self._fm_geometry(room, layout)                        # tx (3,), rx (7,3)
            # ChannelFM-GT 式辐射强度（Eq.2 逐点形式）：水平距收发节点 ≤R_h 处取节点高度
            R_H, z_tx, z_rx = 5.0, float(b['tx'][2]), float(b['rx'][0][2])
            i_tx = np.where(np.hypot(pts[:, 0] - b['tx'][0],
                                     pts[:, 1] - b['tx'][1]) <= R_H, z_tx, 0.0)
            i_rx = np.where(np.hypot(pts[:, 0] - b['rx'][0][0],
                                     pts[:, 1] - b['rx'][0][1]) <= R_H, z_rx, 0.0)
            return np.concatenate([pts, i_tx[:, None], i_rx[:, None]],
                                  axis=1).astype(np.float32)           # (2048,8)
        path = os.path.join(self.env_dir, sc['key'] + '.npz')
        with np.load(path) as f:
            return np.asarray(f['xyz_fps'] if 'xyz_fps' in f.files else f['xyz'],
                              dtype=np.float32)

    def _fm_geometry(self, room, layout):
        "RT 基线实例的收发坐标（几何量，与基线来源无关）。"
        path = os.path.join(os.path.dirname(self.seq_dir), 'baselines',
                            f'room{room}_L{layout}.npz')
        with np.load(path) as f:
            return {'tx': np.asarray(f['tx'], dtype=np.float64),
                    'rx': np.asarray(f['rx'], dtype=np.float64)}

    def link_geom_vec(self, room, layout):
        "D：[tx(3), rx0(3), rx1(3)] 原始米制 9 维（分类头侧归一化由头部/卷积处理）。"
        g = self._fm_geometry(room, layout)
        return np.concatenate([g['tx'], g['rx'][0], g['rx'][1]]).astype(np.float32)

    def baseline_csi(self, room, layout):
        "空室基线 (7,128) c64：rt=RT 求解（诊断）；fm=代理预测（可部署，D86）。"
        if self.baseline_source == 'fm':
            path = os.path.join(self.fm_pred_dir, f'room{room}_L{layout}.npz')
        else:
            path = os.path.join(os.path.dirname(self.seq_dir), 'baselines',
                                f'room{room}_L{layout}.npz')
        with np.load(path) as f:
            return np.asarray(f['csi'])


class V2WindowDataset(torch.utils.data.Dataset):
    "样本 = dict(csi (256,300) f32 幅度, label, scenario, scene_key, prod, t0)。"

    def __init__(self, corpus: SionnaHarV2Corpus, indices, cache_prods=64):
        self.corpus = corpus
        self.indices = np.asarray(indices, dtype=np.int64)
        self._cache = OrderedDict()                       # 生产级 LRU（Deflated 4.3MB/生产）
        self._base_cache = {}                             # 基线 (7,128)，每 (room,layout) 7KB 全缓存
        self._cap = cache_prods

    def _prod_csi(self, prod):
        if prod in self._cache:
            self._cache.move_to_end(prod)
            return self._cache[prod]
        path = os.path.join(self.corpus.seq_dir, f'prod_{prod:05d}', 'csi.npz')
        with np.load(path) as f:
            csi = f['csi']                                # (T,7,128) c64
        self._cache[prod] = csi
        if len(self._cache) > self._cap:
            self._cache.popitem(last=False)
        return csi

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        s = self.corpus.samples[int(self.indices[i])]
        csi = self._prod_csi(s['prod'])[s['t0']:s['t0'] + T_CANON]
        mode = getattr(self.corpus, 'input_mode', 'raw')
        if mode == 'detrend':                             # 逐窗复数均值减除（部署可得去静态）
            csi = csi - csi.mean(axis=0, keepdims=True)
        elif mode == 'dev':
            if ROOT not in sys.path:
                sys.path.insert(0, ROOT)
            from sionna_gen.har_receiver import apply_receiver_layer, window_rng
            csi = apply_receiver_layer(csi, window_rng(s['prod'], s['t0']))
        if self.corpus.delta_baseline:                    # Δcsi：减同 (room,layout) 空室基线
            bkey = (s['room'], s['layout'])
            if bkey not in self._base_cache:
                self._base_cache[bkey] = self.corpus.baseline_csi(*bkey)
            csi = csi - self._base_cache[bkey][None, :, :]   # (300,7,128) 全宽广播
        if self.corpus.awgn_snr_db is not None:
            if ROOT not in sys.path:
                sys.path.insert(0, ROOT)
            from sionna_gen.har_receiver import add_awgn, window_rng
            rng = window_rng(s['prod'], s['t0'], seed=777)   # 噪声种子独立于观测层
            csi = add_awgn(csi, self.corpus.awgn_snr_db, rng)
        if self.corpus.input_repr == 'reim':
            # 复数线性表示：rx-major [re|im]——相位信息完整携带（D87 相位探针）
            feats = []
            for r in range(N_RX_USED):
                c = csi[:, r, :]
                feats.append(c.real)
                feats.append(c.imag)
            feat = np.concatenate(feats, axis=1).T        # (512,T)
            return {'csi': np.ascontiguousarray(
                        feat[:, :T_CANON].astype(np.float32)),
                    'label': s['label'],
                    'scenario': self.corpus.scene_id[s['key']],
                    'scene_key': s['key'],
                    'prod': s['prod'], 't0': s['t0']}
        amp = np.abs(csi[:, :N_RX_USED, :]).astype(np.float32)   # (300,2,128)
        amp = amp.reshape(amp.shape[0], -1).T                    # (256,300) rx-major
        return {'csi': np.ascontiguousarray(amp[:, :T_CANON]),
                'label': s['label'],
                'scenario': self.corpus.scene_id[s['key']],
                'scene_key': s['key'],
                'prod': s['prod'], 't0': s['t0'],
                **({'link_geom': self.corpus.link_geom_vec(s['room'], s['layout'])}
                   if self.corpus.link_geom else {})}


def sionna_har_v2_collate(batch):
    "原值堆叠（陷阱 9）。csi (B,256,300) float32。"
    out = {'csi': torch.FloatTensor(np.stack([b['csi'] for b in batch])),
           'label': torch.LongTensor([b['label'] for b in batch]),
           'scenario': torch.LongTensor([b['scenario'] for b in batch]),
           'scene_key': [b['scene_key'] for b in batch],
           'prod': torch.LongTensor([b['prod'] for b in batch])}
    if 'link_geom' in batch[0]:
        out['link_geom'] = torch.FloatTensor(np.stack([b['link_geom']
                                                       for b in batch]))
    return out

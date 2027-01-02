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
                 env_source='xyz', link_geom=False, input_repr='amp',
                 ant_mode='all', sc_mode='full', cache_dir=None, mat_dir=None,
                 n_rx_used=2, env_mat_stats=None, dual_eval=False,
                 include_classes=None):
        assert task in TASKS, task
        assert input_mode in ('raw', 'dev', 'detrend'), input_mode
        assert baseline_source in ('rt', 'fm'), baseline_source
        assert env_source in ('xyz', 'pc_tx', 'mat6', 'mat7', 'mat8'), env_source
        assert input_repr in ('amp', 'reim'), input_repr
        assert ant_mode in ('all', 'ant0'), ant_mode
        assert sc_mode in ('full', 'mid128'), sc_mode
        self.task, self.seq_dir, self.env_dir = task, seq_dir, env_dir
        self.delta_baseline = bool(delta_baseline)   # Δcsi = 窗 − 空室基线（已知空室先验；仅诊断口径）
        self.baseline_source = baseline_source       # 'rt'=RT 空室基线（诊断）| 'fm'=代理预测（可部署，D86）
        self.env_source = env_source                 # 'xyz'=3D 条件化（旧）| 'mat8'=8D 材质辐射点云（D86 追加组）
        self.link_geom = bool(link_geom)             # D：[tx,rx0,rx1] 9 维拼分类头
        self.ant_mode, self.sc_mode = ant_mode, sc_mode   # v3 4D：天线/子载波选择臂
        self.n_rx_used = int(n_rx_used)              # α-1：使用前 n_rx 个 RX（缺省 2=v1 口径；可 4/7）
        assert 1 <= self.n_rx_used <= 7, n_rx_used
        self.cache_dir = cache_dir                   # v3 未压缩 .npy 缓存（rx01/rx07；mmap 读）
        self.mat_dir = mat_dir
        self._mat_norm = None
        if env_mat_stats:
            with np.load(env_mat_stats) as f:
                self._mat_norm = (f['mean'].astype(np.float32),
                                  f['std'].astype(np.float32))
        self.fm_pred_dir = os.path.join(REPO, '..', 'data', 'fm_baseline_pred')
        self.room_holdout = int(room_holdout)        # >0 = 留房划分（未见房间泛化口径）
        self.dual_eval = bool(dual_eval)             # D100：单次训练 + seen/unseen 双评测
        self.include_classes = (list(include_classes)
                                if include_classes else None)   # 典型动作子集（D100 分类法）
        self.pplid_base = bool(pplid_base)           # PI 基座级标签（合并 d0/d1 抽样；剔除近重复基座）
        # 数据版本（信道装配 chver，读首个生产 meta）——channel_std 缓存名
        # 必须区分数据版本：D83b 事故 = 旧 chver3 缓存被 chver4 重跑复用，
        # 归一化统计与新数据失配（下游降幅被污染）
        self.chver = 1
        self.n_sub, self.n_ant = 128, 1
        self.n_rx_total = 7
        try:
            probe_meta = os.path.join(self.seq_dir, 'prod_00000', 'meta.json')
            if os.path.exists(probe_meta):
                with open(probe_meta) as f:
                    _m0 = json.load(f)
                self.chver = int(_m0.get('chver', 1))
                _rf = _m0.get('rf', {})             # v3：n_subcarriers=256 / ula=4
                self.n_sub = int(_rf.get('n_subcarriers', 128))
                self.n_ant = int(_rf.get('ula', 1))
                self.n_rx_total = len(_m0.get('rx_xyz', [])) or 7
        except Exception:
            pass
        assert self.n_rx_used <= self.n_rx_total, \
            f'n_rx_used={self.n_rx_used} > 数据 RX 数 {self.n_rx_total}'
        assert sc_mode != 'mid128' or self.n_sub == 256, \
            f'sc_mode=mid128 仅适用于 256 子载波数据（n_sub={self.n_sub}）'
        # 选择臂派生（v3 4D 才实际生效；v2 3D 数据下为恒等：1 天线 × 128 SC）
        self.ant_idx = (np.arange(1) if (ant_mode == 'ant0' or self.n_ant == 1)
                        else np.arange(self.n_ant))
        self.n_ant_sel = len(self.ant_idx)
        self.sc_slice = (slice(64, 192) if (sc_mode == 'mid128'
                                            and self.n_sub == 256)
                         else slice(None))
        self.n_sc_sel = 128 if sc_mode == 'mid128' else self.n_sub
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
        if self.room_holdout > 0 and self.dual_eval:
            # D100 单次训练双评测：留出 N 间房 = test_unseen（房间、布局全新）；
            # 其余房间内生产分层切 train / test_seen（房间见过、轨迹未见）。
            # 同一模型同权重复评两套 test——替代旧 prod/room 两次训练协议。
            all_rooms = sorted({w['room'] for ws in by_prod.values() for w in ws})
            held = set(rng.permutation(all_rooms)[:self.room_holdout].tolist())
            te_unseen_prods = []
            rest = OrderedDict()
            for pid, ws in by_prod.items():
                if ws[0]['room'] in held:
                    te_unseen_prods.append(pid)
                else:
                    rest.setdefault(_prod_strat_key(ws), []).append(pid)
            for key in sorted(rest, key=lambda k: tuple(map(str, k))):
                ids = np.array(sorted(rest[key]))
                ids = rng.permutation(ids)
                k = int(round(len(ids) * train_frac))
                tr_prods += ids[:k].tolist()
                te_prods += ids[k:].tolist()
            self.held_rooms = sorted(held)
            self.test_unseen_prods = set(int(p) for p in te_unseen_prods)
            self.test_prods = set(int(p) for p in te_prods)
        elif self.room_holdout > 0:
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
            if self.include_classes:
                assert set(self.include_classes) <= set(ACTIVITIES), \
                    f'include_classes 含未知动作: {self.include_classes}'
                keep = lambda w: (w['count'] == 1
                                  and w['activities'][0] in self.include_classes)
                sidx = {c: i for i, c in enumerate(self.include_classes)}
                label = lambda w: sidx[w['activities'][0]]
                self.class_names = list(self.include_classes)
            else:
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
            if self.dual_eval and self.room_holdout > 0:
                sp = ('train' if w['prod'] in self.train_prods
                      else ('test_unseen' if w['prod'] in self.test_unseen_prods
                            else 'test_seen'))
            else:
                sp = 'train' if w['prod'] in self.train_prods else 'test'
            self.samples.append({'prod': w['prod'], 't0': w['t0_frame'],
                                 'room': w['room'], 'layout': w['layout'],
                                 'label': label(w),
                                 'key': (f"scene_{w['room']}_L{w['layout']}"
                                         if self.env_source in ('pc_tx', 'mat7', 'mat8')
                                         else f"scene_{w['room']}"),
                                 'map_key': f"{w['room']}_{w['layout']}",
                                 'split': sp})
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
        if self.env_source in ('pc_tx', 'mat7', 'mat8'):
            pairs = sorted({(s['room'], s['layout']) for s in self.samples})
            self.scene_id = {f'scene_{r}_L{l}': i for i, (r, l) in enumerate(pairs)}
            self.scenes = [{'key': f'scene_{r}_L{l}', 'room': r, 'layout': l}
                           for r, l in pairs]
            self.rooms = sorted({r for r, _ in pairs})
        else:
            self.rooms = sorted({s['room'] for s in self.samples})
            self.scene_id = {f'scene_{r}': i for i, r in enumerate(self.rooms)}
            self.scenes = [{'key': f'scene_{r}'} for r in self.rooms]
        n_tr = sum(1 if s['split'] == 'train' else 0 for s in self.samples)
        n_seen = sum(1 if s['split'] == 'test_seen' else 0 for s in self.samples)
        n_unseen = sum(1 if s['split'] == 'test_unseen' else 0 for s in self.samples)
        n_test = len(self.samples) - n_tr
        if self.dual_eval and self.room_holdout > 0:
            mode = (f'双评测（留房 {self.room_holdout} → test_unseen {n_unseen} 窗；'
                    f'留房外生产分层 → test_seen {n_seen} 窗）')
            print(f'sionna_har_v2 {task}: {len(self.samples)} 窗 × {self.n_classes} 类 '
                  f'（train {n_tr} / test_seen {n_seen} / test_unseen {n_unseen}），'
                  f'{len(self.rooms)} 房间（留出 {len(getattr(self, "held_rooms", []))}），'
                  f'划分 = {mode}')
        else:
            mode = f'loso-room {self.room_holdout} 间留出' if self.room_holdout > 0 \
                else f'生产分层 {len(self.train_prods)}/{len(self.test_prods)}'
            print(f'sionna_har_v2 {task}: {len(self.samples)} 窗 × {self.n_classes} 类 '
                  f'（train {n_tr} / test {n_test}），'
                  f'{len(self.rooms)} 房间，划分 = {mode}')
        if self.include_classes:
            print(f'include_classes（典型子集）: {self.class_names} '
                  f'（全表 {len(ACTIVITIES)} 类）')

    def labels(self):
        return np.array([s['label'] for s in self.samples])

    def splits(self):
        "返回 (train, test)；dual_eval 时 (train, test_seen, test_unseen)。"
        idx = np.arange(len(self.samples))
        tr = idx[np.array([s['split'] == 'train' for s in self.samples])]
        if self.dual_eval and self.room_holdout > 0:
            ts = idx[np.array([s['split'] == 'test_seen' for s in self.samples])]
            tu = idx[np.array([s['split'] == 'test_unseen' for s in self.samples])]
            return tr, ts, tu
        te = idx[np.array([s['split'] == 'test' for s in self.samples])]
        return tr, te

    def feat_channels(self):
        "特征通道数：n_rx_used × n_ant_sel × n_sc_sel（amp）；reim ×2。默认(2RX)：256 / 512。"
        c = self.n_rx_used * self.n_ant_sel * self.n_sc_sel
        return c * 2 if self.input_repr == 'reim' else c

    def scene_env_points(self, scene_idx):
        """场景点云：xyz=房间 3D；pc_tx=xyz+I_tx(4D)；mat6=6D 材质；
        mat7=6D+I_tx(7D)；mat8=6D+I_tx+I_rx(8D)（附加列按训练集统计标准化）。"""
        sc = self.scenes[scene_idx]
        pts = None
        norm_log = True
        if self.env_source == 'pc_tx':
            room, layout = sc['room'], sc['layout']
            p = os.path.join(self.env_dir, f'scene_{room}.npz')
            with np.load(p) as f:
                xyz = np.asarray(f['xyz_fps'] if 'xyz_fps' in f.files else f['xyz'],
                                 dtype=np.float32)                   # (2048,3)
            b = self._fm_geometry(room, layout)
            R_H, z_tx = 5.0, float(b['tx'][2])
            i_tx = np.where(np.hypot(xyz[:, 0] - b['tx'][0],
                                     xyz[:, 1] - b['tx'][1]) <= R_H, z_tx, 0.0)
            pts = np.concatenate([xyz, i_tx[:, None]], axis=1).astype(np.float32)
            norm_log = False                    # 唯一附加列是 I_tx（非 σ）
        elif self.env_source == 'mat6':
            room = int(str(sc['key']).split('_')[1])
            mat_dir = self.mat_dir or os.path.join(REPO, '..', 'data',
                                                   'har_env_pc_mat_5g')
            path = os.path.join(mat_dir, f'scene_{room}.npz')
            with np.load(path) as f:
                pts = np.asarray(f['xyz_mat_fps'], dtype=np.float32)  # (2048,6)
        elif self.env_source in ('mat7', 'mat8'):
            room, layout = sc['room'], sc['layout']
            mat_dir = self.mat_dir or os.path.join(REPO, '..', 'data',
                                                   'har_env_pc_mat')
            path = os.path.join(mat_dir, f'scene_{room}.npz')
            with np.load(path) as f:
                pts6 = np.asarray(f['xyz_mat_fps'], dtype=np.float32)   # (2048,6)
            b = self._fm_geometry(room, layout)                        # tx (3,), rx (7,3)
            # ChannelFM-GT 式辐射强度（Eq.2 逐点形式）：水平距收发节点 ≤R_h 处取节点高度
            R_H, z_tx, z_rx = 5.0, float(b['tx'][2]), float(b['rx'][0][2])
            i_tx = np.where(np.hypot(pts6[:, 0] - b['tx'][0],
                                     pts6[:, 1] - b['tx'][1]) <= R_H, z_tx, 0.0)
            if self.env_source == 'mat7':
                pts = np.concatenate([pts6, i_tx[:, None]], axis=1).astype(np.float32)
            else:
                i_rx = np.where(np.hypot(pts6[:, 0] - b['rx'][0][0],
                                         pts6[:, 1] - b['rx'][0][1]) <= R_H, z_rx, 0.0)
                pts = np.concatenate([pts6, i_tx[:, None], i_rx[:, None]],
                                     axis=1).astype(np.float32)       # (2048,8)
        if pts is not None:
            if self._mat_norm is not None:
                from csi_jepa.pointcloud import apply_feat_norm
                m, s = self._mat_norm
                if self.env_source == 'pc_tx':
                    # I_tx 的统计是 stats 第 4 列（index 3）
                    pts = apply_feat_norm(pts, m[3:4], s[3:4], log_sigma=False)
                else:
                    pts = apply_feat_norm(pts, m, s, log_sigma=True)
            return pts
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


def _rng_randint(rng, lo, hi):
    "兼容 Generator(integers) / RandomState(randint)。"
    if hasattr(rng, 'integers'):
        return int(rng.integers(lo, hi))
    return int(rng.randint(lo, hi))


def _rng_normal32(rng, shape):
    "float32 标准正态：Generator 原生 dtype（~2× RandomState float64 快）。"
    if hasattr(rng, 'standard_normal'):
        try:
            return rng.standard_normal(shape, dtype=np.float32)
        except TypeError:
            pass
    return rng.normal(size=shape).astype(np.float32)


def augment_window(csi, rng, acfg):
    """训练增强（作用于复数 csi 窗 (T, n_rx[, n_ant], K)；α-3；不改标签语义）。

    acfg（dict，缺省/0=关）：
      time_roll: int       沿时间轴随机圆移 ±frames
      sub_shift: float     沿子载波随机平移 ±bin（线性插值）
      gain_db: float       per-(rx,ant) 链随机增益 ±dB
      awgn_snr: [lo, hi]   随机 SNR 注入复高斯噪声（相对窗均值功率）
      freq_mask: int       最多 M 个频块置零；freq_mask_width: int（SC 宽）
      time_mask: int       最多 M 个时间块置零；time_mask_width: int（帧宽）
    返回新数组（不改入参；mmap 只读切片安全）。
    性能：全部运算保持 complex64（float64 权重/噪声会把整个 17MB 窗提升为
    complex128，7-RX 下每样本 ~450ms → 优化后 ~150ms）。"""
    if not acfg:
        return csi
    c = np.array(csi, copy=True)
    T = c.shape[0]
    if acfg.get('time_roll', 0):
        r = int(acfg['time_roll'])
        sh = _rng_randint(rng, -r, r + 1)
        if sh:
            c = np.roll(c, sh, axis=0)
    if acfg.get('sub_shift', 0.0):
        d = float(acfg['sub_shift'])
        delta = float(rng.uniform(-d, d))
        if abs(delta) > 1e-6:
            # 线性插值平移 ±<1 bin：等价于沿 SC 轴按 |delta| 与相邻 bin 混合 +
            # 边界钳制（原 take_along_axis 实现含 float64 提升，较慢）
            a = np.float32(abs(delta))
            if delta > 0:
                out = c * np.float32(1.0 - a)
                out[..., 1:] += c[..., :-1] * a
                out[..., 0] = c[..., 0]
            else:
                out = c * np.float32(1.0 - a)
                out[..., :-1] += c[..., 1:] * a
                out[..., -1] = c[..., -1]
            c = out
    gdb = float(acfg.get('gain_db', 0.0))
    if gdb > 0:
        if c.ndim == 4:
            g = rng.uniform(-gdb, gdb, size=(1, c.shape[1], c.shape[2], 1))
        elif c.ndim == 3:
            g = rng.uniform(-gdb, gdb, size=(1, c.shape[1], 1))
        else:
            g = rng.uniform(-gdb, gdb, size=(1, 1))
        g32 = (10.0 ** (np.asarray(g, dtype=np.float64) / 20.0)).astype(
            np.float32)
        c = c * g32
    snr = acfg.get('awgn_snr')
    if snr:
        lo, hi = float(snr[0]), float(snr[1])
        s = float(rng.uniform(lo, hi))
        p = float(np.mean(c.real ** 2 + c.imag ** 2))
        std = np.float32(np.sqrt(p / 10 ** (s / 10.0) / 2.0))
        nr = _rng_normal32(rng, c.shape)
        ni = _rng_normal32(rng, c.shape)
        c = c + std * (nr + 1j * ni)
    K = c.shape[-1]
    fm = int(acfg.get('freq_mask', 0) or 0)
    if fm > 0:
        w = int(acfg.get('freq_mask_width', 16))
        for _ in range(_rng_randint(rng, 0, fm + 1)):
            st = _rng_randint(rng, 0, max(1, K - w + 1))
            c[..., st:st + w] = 0
    tm = int(acfg.get('time_mask', 0) or 0)
    if tm > 0:
        w = int(acfg.get('time_mask_width', 15))
        for _ in range(_rng_randint(rng, 0, tm + 1)):
            st = _rng_randint(rng, 0, max(1, T - w + 1))
            c[st:st + w] = 0
    return c


def select_and_feat(corpus, csi):
    """窗口 CSI（已变换）→ 特征 (C, 300) f32（v2 3D 与 v3 4D 同一入口）。

    取前 n_rx_used 个 RX（默认 2=v1 口径；α-1 可 4/7）→ （4D 时按
    corpus.ant_idx / corpus.sc_slice 选天线/子载波）→ amp（|·|；通道序
    rx→ant→sc）/ reim（per-(rx,ant) [re(SC), im(SC)]）。"""
    c = csi[:, :corpus.n_rx_used]
    assert c.shape[1] == corpus.n_rx_used, (
        f'数据/缓存仅 {c.shape[1]} RX < n_rx_used={corpus.n_rx_used}'
        f'（n_rx>2 需要 rx07_cache）')
    if c.ndim == 4:
        c = c[:, :, corpus.ant_idx, :]
        c = c[..., corpus.sc_slice]
    if corpus.input_repr == 'reim':
        parts = []
        if c.ndim == 3:                                  # (T, 2, K)
            for r in range(c.shape[1]):
                parts += [c[:, r, :].real, c[:, r, :].imag]
        else:                                            # (T, 2, A, K)
            for r in range(c.shape[1]):
                for a in range(c.shape[2]):
                    parts += [c[:, r, a, :].real, c[:, r, a, :].imag]
        feat = np.concatenate(parts, axis=1).T           # (C, T)
    else:
        amp = np.abs(c).astype(np.float32)               # (T, 2[, A], K)
        feat = amp.reshape(amp.shape[0], -1).T           # (C, T) rx→ant→sc
    return np.ascontiguousarray(feat[:, :T_CANON].astype(np.float32))


def load_window_csi(corpus, sample):
    "单窗原始 CSI 切片（stats 用；优先 rx01 mmap 缓存；仅含 delta 基线减法）。"
    s = sample
    cache = getattr(corpus, 'cache_dir', None)
    if cache:
        path = os.path.join(cache, f"prod_{s['prod']:05d}.npy")
        csi = np.load(path, mmap_mode='r')[s['t0']:s['t0'] + T_CANON]
    else:
        path = os.path.join(corpus.seq_dir, f"prod_{s['prod']:05d}", 'csi.npz')
        with np.load(path) as f:
            csi = f['csi'][s['t0']:s['t0'] + T_CANON]
    if corpus.delta_baseline:
        base = corpus.baseline_csi(s['room'], s['layout'])
        if base.shape[0] != csi.shape[1]:                # 缓存只载 rx0+rx1
            base = base[:csi.shape[1]]
        csi = csi - base[None]
    return csi


class V2WindowDataset(torch.utils.data.Dataset):
    "样本 = dict(csi (C,300) f32 特征, label, scenario, scene_key, prod, t0)。"

    def __init__(self, corpus: SionnaHarV2Corpus, indices, cache_prods=64,
                 augment=None):
        self.corpus = corpus
        self.indices = np.asarray(indices, dtype=np.int64)
        self._cache = OrderedDict()                       # 生产级 LRU
        self._base_cache = {}                             # 基线，每 (room,layout) 全缓存
        self._cap = cache_prods
        self.augment = augment                            # α-3：训练增强 dict（None=关）

    def _prod_csi(self, prod):
        if prod in self._cache:
            self._cache.move_to_end(prod)
            return self._cache[prod]
        cache = getattr(self.corpus, 'cache_dir', None)
        if cache:                                         # v3 rx01 .npy（mmap 按需读）
            path = os.path.join(cache, f'prod_{prod:05d}.npy')
            csi = np.load(path, mmap_mode='r')            # (T,2,4,256) c64
        else:
            path = os.path.join(self.corpus.seq_dir, f'prod_{prod:05d}', 'csi.npz')
            with np.load(path) as f:
                csi = f['csi']                            # (T,7[,4],K) c64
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
        nrx = getattr(self.corpus, 'n_rx_used', None)
        if nrx is not None and csi.shape[1] > nrx:
            csi = csi[:, :nrx]        # 只保留所选 RX（Δ/增强/select 同口径；省 CPU）
        if self.corpus.delta_baseline:                    # Δcsi：减同 (room,layout) 空室基线
            bkey = (s['room'], s['layout'])
            if bkey not in self._base_cache:
                self._base_cache[bkey] = self.corpus.baseline_csi(*bkey)
            base = self._base_cache[bkey]
            if base.shape[0] != csi.shape[1]:             # 缓存只载 rx0+rx1
                base = base[:csi.shape[1]]
            csi = csi - base[None]                         # 3D/4D 全宽广播
        if self.corpus.awgn_snr_db is not None:
            if ROOT not in sys.path:
                sys.path.insert(0, ROOT)
            from sionna_gen.har_receiver import add_awgn, window_rng
            rng = window_rng(s['prod'], s['t0'], seed=777)   # 噪声种子独立于观测层
            csi = add_awgn(csi, self.corpus.awgn_snr_db, rng)
        if self.augment:                                  # α-3 训练增强（仅 train loader）
            _seed = int(torch.randint(0, 2 ** 31 - 1, (1,)).item())
            csi = augment_window(csi, np.random.default_rng(_seed), self.augment)
        return {'csi': select_and_feat(self.corpus, csi),
                'label': s['label'],
                'scenario': self.corpus.scene_id[s['key']],
                'scene_key': s['key'],
                'map_key': s['map_key'],
                'prod': s['prod'], 't0': s['t0'],
                **({'link_geom': self.corpus.link_geom_vec(s['room'], s['layout'])}
                   if self.corpus.link_geom else {})}


def sionna_har_v2_collate(batch):
    "原值堆叠（陷阱 9）。csi (B,256,300) float32。"
    out = {'csi': torch.FloatTensor(np.stack([b['csi'] for b in batch])),
           'label': torch.LongTensor([b['label'] for b in batch]),
           'scenario': torch.LongTensor([b['scenario'] for b in batch]),
           'scene_key': [b['scene_key'] for b in batch],
           'map_key': [b['map_key'] for b in batch],
           'prod': torch.LongTensor([b['prod'] for b in batch])}
    if 'link_geom' in batch[0]:
        out['link_geom'] = torch.FloatTensor(np.stack([b['link_geom']
                                                       for b in batch]))
    return out

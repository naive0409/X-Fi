"""har_build：HAR v2 感知语料编排器（生产单元 -> 烘焙 -> CSI -> 窗口切片）。

v2 设计（2026-12-05 定稿；探针 1-5 依据）：
  生产单元 production = (身份 × 活动 × 房间布局实例 × 层级 × 速度 × 镜像)。
  常规生产烘 6s（=7 窗 stride 0.5s）；fall 事件对齐烘 3s（=1 窗，保标签
  纯度）。窗口不落盘，由 windows/*.jsonl 索引（读者按 (prod, t0) 切片）
  ——train/test 划分按生产单元切，防重叠窗泄漏。
  信道（统一解析模型，探针4 定案）：
    CSI = 空室基线（含静态漫散射，散射系数 0.4）
          + Σ人 [表面 40 点 Fresnel 散射 Γ(θ,f) + LOS 阻挡衰减]
    LOS 阻挡作用在真实直射径上（los=True−False 差分提取，探针1：与自由
    空间预测比值 1.00）。
    全场景逐帧人体 RT 默认关闭（strong_rt=False）：探针4 实测人体 specular
    扰动在 2M/4M/8M 采样下两两差 >200%，路径计数随采样增长、场和不收敛
    ——解析模型是唯一稳定选项。探针5：无房间局部场景人体扰动恒为零
    （无墙面把射线送回 RX），"局部 RT 覆盖层"方案不成立。
  多人：逐人扰动求和——修复 v1 多人序列无人体效应（纯基线）缺陷
  设备：TX/RX 高度 U(0.8,1.6)m 按布局实例抽取（每房间 2 实例，材质 ±20%
        抖动同实例）；RX = 全部墙位候选（剔除距 TX<2m）
  动作：walk/jog/walk_slow 沿随机折线跟随（步速保持片段原速）；sit 吸附
        可坐家具（无椅则地面坐）；bend 吸附家具/地面；fall 事件对齐切窗；
        wave/stand_idle/type 原生不足时 pingpong 填充；速度 {0.8,1.0,1.25}×；
        LOS 线镜像 ×2
  调度：成本估计 LPT 均衡分配（v1 静态均分拖尾 1.86×）+ 生产级断点续跑

阶段：
  --plan                采样矩阵 + LPT 分配 -> plan.json
  --phase baselines     空室基线（GPU 串行 ~0.9h，每实例 3 solve）
  --phase produce       生产（--worker k 并行；CPU 为主，基线缺失时兜底
                        现解）

v1 → v2 的重要缺陷修复（v1 数据仍可用但几何标签不保证）：
  bake 的 joint_trajectory 曾存未缩放/未摆位的骨架局部坐标 -> 信道模型
  看到的人体在错误位置（站位分层从未生效）；RT 注入二次摆位。v2 全部
  世界系化。

用法（conda run -n sionna，GPU 任务先 nvidia-smi）:
  python -m sionna_gen.har_build --config sionna_gen/har_esp32_v2.yaml --plan
  python -m sionna_gen.har_build --config ... --phase baselines
  python -m sionna_gen.har_build --config ... --phase produce --worker 0
"""
import argparse
import glob
import json
import os
import shutil
import time

import numpy as np

from .config import HarGenConfig, load_har_config
from .har_bake import (ASSET_ROOT, bake_sequence, list_clips,
                       scan_pelvis_curve)
from .har_channel import body_channel_model, los_blockage_series
from .har_rt import (baseline_solve, baseline_paths_solve, device_layout,
                     los_corridor_point, solve_frames, subcarrier_freqs)
from .trajectory import blocker_boxes, point_free, segment_free

# 活动组（采样矩阵结构）
LOCO_CLASSES = ('walk', 'walk_slow', 'jog')          # A 组：路径跟随
CYCLE_CLASSES = ('stand_idle', 'wave', 'type_keyboard')  # A 组：pingpong/长片段
PINGPONG_CLASSES = ('stand_idle', 'wave', 'type_keyboard')
BEND_CLASS = 'bend_pickup'                            # C 组
FALL_CLASS = 'fall'                                   # D 组
SIT_ACTIVITY = 'sit_cycle'                            # B 组内部键（坐+起共享烘焙）
NOMINAL_SPEED = {'walk': 1.3, 'walk_slow': 0.7, 'jog': 2.4}   # m/s 折线长度估计


# ---------------------------------------------------------------- 身份池
def _mesh_extent(usd_path, height_axis):
    "网格 rest 包围盒三轴跨度（脚本用：不做骨骼解析）。"
    from pxr import Usd, UsdGeom
    st = Usd.Stage.Open(usd_path, Usd.Stage.LoadNone)
    lo = np.full(3, 1e9)
    hi = np.full(3, -1e9)
    for p in st.Traverse():
        if not p.IsA(UsdGeom.Mesh):
            continue
        pts = np.asarray([(v[0], v[1], v[2]) for v in
                          UsdGeom.Mesh(p).GetPointsAttr().Get()])
        lo = np.minimum(lo, pts.min(axis=0))
        hi = np.maximum(hi, pts.max(axis=0))
    order = [0, 2, 1] if height_axis == 1 else [0, 1, 2]   # -> (宽, 高, 深)
    ext = hi - lo
    return (ext[order[0]], ext[order[1]], ext[order[2]])


def identity_table(cfg):
    """身份池 = 21 个 RL 体型比例 × cfg.id_draws 组人体测量学抽样
    （各轴 ±cfg.anthro_jitter，钳 0.85–1.15）。缩放参数化 biped（RL retarget
    WIP 的兜底路线，见 SIONNA_PIPELINE.md）。"""
    from .har_retarget import rl_characters
    base_path = os.path.join(ASSET_ROOT,
                             'Characters/biped_demo/biped_demo_meters.usd')
    base = np.asarray(_mesh_extent(base_path, height_axis=1))   # biped Y-up
    rng = np.random.RandomState(cfg.seed_base * 7919 + 13)
    tab = {}
    for name, c in rl_characters().items():
        ext = np.asarray(_mesh_extent(c['usd'], height_axis=2))  # RL Z-up
        s0 = np.array([min(max(ext[k] / base[k], 0.85), 1.15)
                       for k in range(3)])
        for d in range(cfg.id_draws):
            s = np.clip(s0 * rng.uniform(1 - cfg.anthro_jitter,
                                         1 + cfg.anthro_jitter, size=3),
                        0.85, 1.15)
            key = f'{name}__d{d}'
            tab[key] = {'usd': base_path,
                        'scale_xyz': tuple(round(float(x), 4) for x in s),
                        'gender': c.get('gender'),
                        'height_m': round(float(base[1] * s[1]), 3),
                        'rig': 'scaled-biped', 'base': name}
    return tab


# ---------------------------------------------------------------- 房间与实例
def available_rooms(cfg):
    "量产库中实际存在的房间 id 列表（排序）。"
    root = cfg.scene_root
    ids = []
    for p in glob.glob(os.path.join(root, 'scene_*', 'metadata.json')):
        sid = os.path.basename(os.path.dirname(p)).split('_')[-1]
        ids.append(int(sid))
    return sorted(ids)


def room_instances(cfg):
    "布局实例 = n_rooms 房间 × n_layouts 布局（收发高度+材质抖动按实例确定）。"
    rooms = available_rooms(cfg)
    if not rooms:
        raise SystemExit(f'{cfg.scene_root} 下无量产房间——先完成 2500 定位语料')
    rng = np.random.RandomState(cfg.seed_base * 1_000_003)
    room_ids = list(rng.choice(rooms, size=min(cfg.n_rooms, len(rooms)),
                               replace=False))
    return [{'room': int(r), 'layout': li}
            for r in room_ids for li in range(cfg.n_layouts)]


def layout_of(cfg, inst, meta):
    "实例的收发配置与材质抖动（确定性种子派生）。"
    rng = np.random.RandomState(cfg.seed_base * 6151
                                + inst['room'] * 31 + inst['layout'])
    lay = device_layout(meta, rng)
    jseed = np.random.RandomState(cfg.seed_base * 947
                                  + inst['room'] * 37 + inst['layout'])
    lay['mat_jitter'] = {
        k: (float(jseed.uniform(1 - cfg.mat_jitter, 1 + cfg.mat_jitter)),
            float(jseed.uniform(1 - cfg.mat_jitter, 1 + cfg.mat_jitter)))
        for k in ('concrete', 'brick', 'wood', 'glass', 'metal', 'plaster')}
    return lay


def baseline_path(cfg, inst):
    return os.path.join(cfg.out_root, 'baselines',
                        f"room{inst['room']}_L{inst['layout']}.npz")


def baseline_paths_path(cfg, inst):
    return os.path.join(cfg.out_root, 'baselines',
                        f"room{inst['room']}_L{inst['layout']}_paths.npz")


def load_baseline_paths(cfg, inst, scene_xml=None):
    "实例的逐路径导出（specular；缺失且给 scene_xml 时现解）。None = 无遮挡。"
    path = baseline_paths_path(cfg, inst)
    if os.path.exists(path):
        with np.load(path) as z:
            return {k: z[k] for k in ('a', 'tau', 'vert')}
    if scene_xml is None:
        return None
    scene_dir = os.path.join(cfg.scene_root, f"scene_{inst['room']}")
    with open(os.path.join(scene_dir, 'metadata.json')) as f:
        meta = json.load(f)
    lay = layout_of(cfg, inst, meta)
    res = baseline_paths_solve(scene_xml, lay,
                               os.path.join(cfg.out_root, 'baselines'),
                               sps=cfg.baseline_sps,
                               mat_jitter=lay['mat_jitter'], verbose=True)
    np.savez_compressed(path, a=res['a'], tau=res['tau'], vert=res['vert'])
    return {'a': res['a'], 'tau': res['tau'], 'vert': res['vert']}


def load_or_solve_baseline(cfg, inst, meta, scene_xml, verbose=False):
    "实例基线缓存（csi / csi_spec / los_csi / tx / rx）。"
    path = baseline_path(cfg, inst)
    if os.path.exists(path):
        with np.load(path) as z:
            return {'csi': z['csi'], 'csi_spec': z['csi_spec'],
                    'los_csi': z['los_csi'],
                    'tx': tuple(z['tx']), 'rx': [tuple(r) for r in z['rx']]}
    lay = layout_of(cfg, inst, meta)
    res = baseline_solve(scene_xml, lay, os.path.join(cfg.out_root, 'baselines'),
                         sps=cfg.baseline_sps, mat_jitter=lay['mat_jitter'],
                         verbose=verbose, fc_hz=cfg.rf_fc_hz,
                         n_sub=cfg.rf_n_sub, ula=cfg.rf_ula)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        np.savez_compressed(f, csi=res['csi'], csi_spec=res['csi_spec'],
                            los_csi=res['los_csi'],
                            tx=np.asarray(lay['tx']),
                            rx=np.asarray(lay['rx']))
    os.replace(tmp, path)
    return {'csi': res['csi'], 'csi_spec': res['csi_spec'],
            'los_csi': res['los_csi'], 'tx': lay['tx'], 'rx': lay['rx']}


# ---------------------------------------------------------------- 站位采样
def _los_angle(meta, lay):
    ap = meta['aps'][0]
    return np.arctan2(lay['rx'][0][1] - ap['y'], lay['rx'][0][0] - ap['x'])


def _xy2(p):
    "dict{x,y}|tuple -> (x, y)。"
    if isinstance(p, dict):
        return (float(p['x']), float(p['y']))
    return (float(p[0]), float(p[1]))


def reflect_pt(tx_xy, rx_xy, pt):
    "点对 LOS 水平线（tx->rx）的反射。"
    o = np.asarray(_xy2(tx_xy), dtype=np.float64)
    u = np.asarray(_xy2(rx_xy), dtype=np.float64) - o
    un = u / max(np.linalg.norm(u), 1e-9)
    v = np.asarray(pt, dtype=np.float64) - o
    proj = float(np.dot(v, un))
    perp = v - proj * un
    return (float(o[0] + proj * un[0] - perp[0]),
            float(o[1] + proj * un[1] - perp[1]))


def mirror_placement(pl, meta, lay):
    "镜像增广：站位/路径/朝向对 LOS 线反射（层级不变；网格不翻转——近对称）。"
    phi = _los_angle(meta, lay)
    out = dict(pl)
    if out.get('path_wps'):
        out['path_wps'] = [reflect_pt(meta['aps'][0], lay['rx'][0], p)
                           for p in out['path_wps']]
    if out.get('spot') is not None:
        out['spot'] = reflect_pt(meta['aps'][0], lay['rx'][0], out['spot'])
        out['yaw'] = float((2 * phi - out['yaw'] + np.pi) % (2 * np.pi) - np.pi)
    return out


def corridor_spot(meta, lay, tier, rng, clearance_extra=0.0, other_spots=()):
    "层级走廊采样站位（含避障与多人间距重试）。"
    from .trajectory import blocker_boxes, point_free
    boxes = blocker_boxes(meta, 0.2 + clearance_extra)
    w, d = meta['room']['w'], meta['room']['d']
    for _ in range(60):
        x, y = los_corridor_point(meta, lay['rx'][0], tier, rng)
        if (point_free(x, y, boxes, w, d)
                and all(np.hypot(x - q[0], y - q[1]) >= 1.2
                        for q in other_spots)):
            return (x, y)
    return ((meta['room']['w'] / 2 + len(other_spots)),
            meta['room']['d'] / 2)                        # 兜底：房心附近


def free_spot(meta, rng, other_spots=()):
    "均匀自由站位（PC 多人的非首位人员）。"
    from .trajectory import blocker_boxes, point_free
    boxes = blocker_boxes(meta, 0.2)
    w, d = meta['room']['w'], meta['room']['d']
    for _ in range(60):
        x = float(rng.uniform(0.6, w - 0.6))
        y = float(rng.uniform(0.6, d - 0.6))
        if (point_free(x, y, boxes, w, d)
                and all(np.hypot(x - q[0], y - q[1]) >= 1.2
                        for q in other_spots)):
            return (x, y)
    return corridor_spot(meta, lay_rx0_hint(meta), 'mid', rng, other_spots=other_spots)


def lay_rx0_hint(meta):
    "free_spot 兜底用（无布局时以 rx=(w/2, d/2) 近似）。"
    return ((meta['room']['w'] / 2, meta['room']['d'] / 2, 1.2),)


def sample_path(meta, lay, tier, rng, length_hint):
    """行走折线：首点 = 层级走廊站位（层级对路径类生效——pilot 发现层级的
    站位语义曾整段丢失），后续顶点 2.5–4.5m 随机自由段；失败兜底 LOS 中点
    直线。"""
    from .trajectory import blocker_boxes, point_free, segment_free
    boxes = blocker_boxes(meta, 0.45)
    w, d = meta['room']['w'], meta['room']['d']
    for _try in range(60):
        p0 = corridor_spot(meta, lay, tier, rng)
        if not point_free(p0[0], p0[1], boxes, w, d):
            continue
        wps = [p0]
        remaining = length_hint
        while remaining > 1.2 and len(wps) < 5:
            ok = False
            for _ in range(40):
                ang = float(rng.uniform(0, 2 * np.pi))
                seg = float(rng.uniform(2.5, 4.5))
                q = (wps[-1][0] + seg * np.cos(ang),
                     wps[-1][1] + seg * np.sin(ang))
                if (0.4 <= q[0] <= w - 0.4 and 0.4 <= q[1] <= d - 0.4
                        and point_free(q[0], q[1], boxes, w, d)
                        and segment_free(wps[-1], q, boxes, w, d)):
                    wps.append(q)
                    remaining -= seg
                    ok = True
                    break
            if not ok:
                break
        if remaining <= 1.2 or len(wps) >= 3:
            return [(float(p[0]), float(p[1])) for p in wps]
    mid = los_corridor_point(meta, lay['rx'][0], tier, rng)
    ang = float(rng.uniform(0, 2 * np.pi))
    L = max(3.0, length_hint)
    return [mid, (mid[0] + L * np.cos(ang), mid[1] + L * np.sin(ang))]


def short_path_from(meta, rng, spot, length):
    "从站位出发的短直线（PC 行走者；失败返回 None = 原地）。"
    boxes = blocker_boxes(meta, 0.45)
    w, d = meta['room']['w'], meta['room']['d']
    for _ in range(40):
        ang = float(rng.uniform(0, 2 * np.pi))
        tgt = (spot[0] + length * np.cos(ang), spot[1] + length * np.sin(ang))
        if (0.3 <= tgt[0] <= w - 0.3 and 0.3 <= tgt[1] <= d - 0.3
                and point_free(tgt[0], tgt[1], boxes, w, d)
                and segment_free(spot, tgt, boxes, w, d)):
            return [tuple(map(float, spot)), (float(tgt[0]), float(tgt[1]))]
    return None


def sittable_furniture(meta, rng, z_lo=0.35, z_hi=0.75):
    "可坐家具 -> 邻座站位（footprint 边缘外 ~0.3m，朝家具）。"
    w, d = meta['room']['w'], meta['room']['d']
    boxes = blocker_boxes(meta, 0.0)
    out = []
    for it in meta['items']:
        if it['kind'] != 'furniture':
            continue
        z1 = it['z_range'][1]
        if not (z_lo <= z1 <= z_hi):
            continue
        fp = np.asarray(it['footprint'], dtype=np.float64)[:, :2]
        c = fp.mean(axis=0)
        dirv = np.array([w / 2 - c[0], d / 2 - c[1]])
        nv = float(np.linalg.norm(dirv))
        if nv < 1e-6:
            continue
        dirv /= nv
        r = float(np.linalg.norm(fp - c, axis=1).max())
        p = c + dirv * (r + 0.30)
        if point_free(p[0], p[1], boxes, w, d):
            out.append({'spot': (float(p[0]), float(p[1])),
                        'yaw': float(np.arctan2(c[1] - p[1], c[0] - p[0])),
                        'clip_hint': 'Chair' if z1 <= 0.55 else 'Stool',
                        'z_top': float(z1)})
    return out


def lean_furniture(meta, rng, z_lo=0.4, z_hi=1.2):
    "弯腰取物目标家具（任意高度 0.4–1.2m）。"
    return sittable_furniture(meta, rng, z_lo, z_hi)


# ---------------------------------------------------------------- 采样矩阵
def plan_sequences(cfg, characters):
    "采样矩阵 -> 生产 spec 列表（确定性，seed_base 派生；含 LPT worker 分配）。"
    rng = np.random.RandomState(cfg.seed_base * 1_000_003)
    insts = room_instances(cfg)
    ids = sorted(characters)
    mirrors = (1, 0) if cfg.mirror else (0,)
    specs = []

    def pick_inst():
        i = insts[int(rng.randint(len(insts)))]
        return {'room': i['room'], 'layout': i['layout']}

    def add(**kw):
        kw['tier'] = str(rng.choice(['strong', 'mid', 'weak'],
                                    p=list(cfg.tier_probs)))
        specs.append(kw)

    # A 组：循环类（loco + cycle），每类每身份 速度×镜像 ×1 实例
    for act in LOCO_CLASSES + CYCLE_CLASSES:
        for ident in ids:
            for speed in cfg.speed_factors:
                for mir in mirrors:
                    add(group='cycle', activity=act, identity=ident,
                        speed=float(speed), mirror=mir, **pick_inst())
    # B 组：坐起周期（sit_down/stand_up 共享烘焙，窗标签按相位拆分）
    for ident in ids:
        for speed in cfg.speed_factors:
            for mir in mirrors:
                for _ in range(cfg.sit_rooms_per_id):
                    add(group='sit', activity=SIT_ACTIVITY, identity=ident,
                        speed=float(speed), mirror=mir, **pick_inst())
    # C 组：弯腰取物
    for ident in ids:
        for speed in cfg.speed_factors:
            for mir in mirrors:
                for _ in range(cfg.bend_rooms_per_id):
                    add(group='bend', activity=BEND_CLASS, identity=ident,
                        speed=float(speed), mirror=mir, **pick_inst())
    # D 组：跌倒
    for ident in ids:
        for speed in cfg.speed_factors:
            for mir in mirrors:
                for _ in range(cfg.fall_rooms_per_id):
                    add(group='fall', activity=FALL_CLASS, identity=ident,
                        speed=float(speed), mirror=mir, **pick_inst())
    # E 组：PC 多人（人数 {2,3,4}）
    for count in cfg.pc_counts:
        for _ in range(cfg.pc_per_count):
            chars = [str(x) for x in rng.choice(ids, size=count,
                                                replace=len(ids) < count)]
            persons = [{'activity': str(rng.choice(['walk', 'stand_idle'])),
                        'identity': c} for c in chars]
            add(group='pc', activity='multi', identity=chars[0],
                speed=1.0, mirror=int(rng.rand() < 0.5), persons=persons,
                **pick_inst())
    # F 组：PI 补充（跨房间跨站位上下文）
    for ident in ids:
        for mir in mirrors:
            for _ in range(cfg.pi_prods_per_id):
                add(group='pi',
                    activity=str(rng.choice(['walk', 'walk_slow',
                                             'stand_idle'])),
                    identity=ident, speed=1.0, mirror=mir, **pick_inst())

    for i, s in enumerate(specs):
        s['seq_id'] = i
        s['est_s'] = estimate_seconds(s, cfg)
    assign_lpt(specs, cfg.workers)
    return specs


def estimate_seconds(spec, cfg):
    "LPT 用成本估计（秒）：烘焙 CPU + 解析模型（人体 RT 默认关闭——探针4）。"
    n_persons = len(spec['persons']) if spec.get('persons') else 1
    n_bake = int(round(production_bake_s(spec, cfg) * cfg.fps_out))
    t = n_bake * n_persons * 0.15 + 10.0 + n_bake * 0.004 * n_persons
    return t


def assign_lpt(specs, n_workers):
    "LPT：按估计成本降序放入当前最闲的 worker。"
    import heapq
    loads = [(0.0, k) for k in range(max(1, int(n_workers)))]
    heapq.heapify(loads)
    for s in sorted(specs, key=lambda x: -x['est_s']):
        load, k = heapq.heappop(loads)
        s['worker'] = k
        heapq.heappush(loads, (load + s['est_s'], k))


# ---------------------------------------------------------------- 片段与窗口
def pick_cycle_clip(cfg, act, speed, bake_s, rng):
    "循环类片段：路径类要求原生时长 >= bake_s/speed + 1s；不足时 pingpong 填充。"
    variants = list_clips().get(act, [])
    if act in LOCO_CLASSES:
        need = bake_s / speed + 1.0
        ok = [c for c in variants if clip_duration(c) >= need]
        pool = ok or [max(variants, key=clip_duration)]
        clip = pool[int(rng.randint(len(pool)))]
        dur = clip_duration(clip)
        t0 = float(rng.uniform(0, max(0.0, dur - bake_s / speed)))
        return clip, (t0, t0 + bake_s / speed), {'pingpong': False,
                                                 'speed_f': 1.0}
    clip = variants[int(rng.randint(len(variants)))]
    dur = clip_duration(clip)
    span = min(dur, bake_s / speed)
    t0 = float(rng.uniform(0, max(0.0, dur - span)))
    # pingpong 仅在原生时长不足时启用（长片段取普通窗，避免倒放）
    pp = act in PINGPONG_CLASSES and dur < bake_s / speed - 0.1
    return clip, (t0, t0 + span), {'pingpong': pp, 'speed_f': float(speed)}


_DUR_CACHE = {}


def clip_duration(clip):
    if clip not in _DUR_CACHE:
        from .har_bake import clip_stage_info
        try:
            _DUR_CACHE[clip] = clip_stage_info(clip)['duration_s']
        except Exception:
            _DUR_CACHE[clip] = 0.0
    return _DUR_CACHE[clip]


def pelvis_curve(clip):
    "全片段骨盆高度曲线（缓存；片段直读，秒）。"
    key = ('curve', clip)
    if key not in _DUR_CACHE:
        _DUR_CACHE[key] = scan_pelvis_curve(None, clip)
    return _DUR_CACHE[key]


def event_window(clip, kind, bake_s, speed, rng):
    """事件类窗口：跌倒 = 骨盆最低点事件对齐；弯腰 = pingpong 填充；
    坐起周期 = 最低点前 2.5s 起。返回 (clip, window, extra, t_min_local)。"""
    times, ys = pelvis_curve(clip)
    ys = np.asarray(ys)
    dur = times[-1]
    t_min = float(times[int(np.argmin(ys))])
    if kind == 'fall':
        half_lo, half_hi = 1.0 * speed, 2.0 * speed
        t0, t1 = t_min - half_lo, t_min + half_hi
    elif kind == 'bend':
        span = min(dur, bake_s / speed)
        t0 = float(rng.uniform(0, max(0.0, dur - span)))
        return clip, (t0, t0 + span), {'pingpong': True, 'speed_f': speed}, None
    else:                                        # sit 周期
        # 过渡点对称窗（±3.0s）：相位拆分后 sit/stand 窗数均衡（v2 终检发现
        # 2.5/3.5 不对称窗致 sit_down 672 vs stand_up 2856 失衡）
        t0, t1 = t_min - 3.0 * speed, t_min + 3.0 * speed
    if t0 < 0.0:                                 # 起点钳制，保窗长
        t0, t1 = 0.0, min(dur, t1 - t0)
    t1 = min(t1, dur)
    t0 = max(0.0, t1 - (bake_s / speed)) if t1 - t0 > bake_s / speed else t0
    return clip, (round(t0, 3), round(t1, 3)), {'pingpong': False,
                                                'speed_f': 1.0}, t_min


# ---------------------------------------------------------------- 生产执行
def body_area(identity, characters, cfg):
    "身份有效人体轮廓面积（m²，随体型宽×高比例缩放）。"
    from .har_channel import BODY_AREA_M2
    s = characters[identity]['scale_xyz']
    return BODY_AREA_M2 * float(s[0]) * float(s[1])


def placement_for(spec, person, meta, lay, rng, cfg, bake_s, other_spots=()):
    "站位/路径采样（含层级走廊、家具吸附、镜像）。"
    act = person['activity']
    tier = spec['tier']
    pl = None
    if spec['group'] == 'sit':
        chairs = sittable_furniture(meta, rng)
        if chairs:
            ch = chairs[int(rng.randint(len(chairs)))]
            pl = {'spot': ch['spot'], 'yaw': ch['yaw'],
                  'clip_hint': ch['clip_hint']}
        else:
            pl = {'spot': corridor_spot(meta, lay, tier, rng),
                  'yaw': float(rng.uniform(0, 2 * np.pi)),
                  'clip_hint': 'Ground'}
    elif act == BEND_CLASS:
        targets = lean_furniture(meta, rng)
        if targets and rng.rand() < 0.7:
            t = targets[int(rng.randint(len(targets)))]
            pl = {'spot': t['spot'], 'yaw': t['yaw']}
        else:
            pl = {'spot': corridor_spot(meta, lay, tier, rng),
                  'yaw': float(rng.uniform(0, 2 * np.pi))}
    elif act in LOCO_CLASSES:
        length = NOMINAL_SPEED[act] * spec['speed'] * bake_s * 1.15
        pl = {'path_wps': sample_path(meta, lay, tier, rng, length)}
    elif act == FALL_CLASS:
        pl = {'spot': corridor_spot(meta, lay, tier, rng,
                                    clearance_extra=0.6),
              'yaw': float(rng.uniform(0, 2 * np.pi))}
    else:                                        # cycle / pi / pc-idle
        pl = {'spot': corridor_spot(meta, lay, tier, rng,
                                    other_spots=other_spots),
              'yaw': float(rng.uniform(0, 2 * np.pi))}
    if spec.get('mirror'):
        pl = mirror_placement(pl, meta, lay)
    return pl


def effective_activity(spec, person):
    "烘焙活动键（pc 的人有各自活动；sit_cycle -> 片段池键 sit_down）。"
    act = person['activity']
    return 'sit_down' if act == SIT_ACTIVITY else act


def production_bake_s(spec, cfg):
    "生产烘焙时长：fall 事件对齐 3s，其余 6s。"
    return cfg.fall_bake_s if spec['group'] == 'fall' else cfg.bake_s_cycle


def choose_clip_and_window(spec, person, pl, cfg, rng):
    "返回 (clip, window, bake_kwargs, t_min_local)。"
    act = effective_activity(spec, person)
    bake_s = production_bake_s(spec, cfg)
    if act in LOCO_CLASSES or act in CYCLE_CLASSES:
        clip, window, kw = pick_cycle_clip(cfg, act, spec['speed'], bake_s, rng)
        return clip, window, kw, None
    variants = list_clips().get(act, [])
    hint = pl.get('clip_hint')
    if hint:
        pool = [c for c in variants if hint in os.path.basename(c)]
        variants = pool or variants
    clip = variants[int(rng.randint(len(variants)))]
    return event_window(clip, spec['group'], bake_s, spec['speed'], rng)


def run_production(spec, cfg, characters, verbose=True):
    "生产单元：站位采样 -> 烘焙 -> CSI -> 窗口索引。返回 (ok, qc, timing)。"
    seq_id = spec['seq_id']
    prod_dir = os.path.join(cfg.out_root, 'productions', f'prod_{seq_id:05d}')
    meta_path = os.path.join(prod_dir, 'meta.json')
    csi_path = os.path.join(prod_dir, 'csi.npz')
    spec_fp = json.dumps({**{k: spec[k] for k in
                             ('group', 'activity', 'identity', 'room',
                              'layout', 'tier', 'speed', 'mirror')},
                          'chver': getattr(cfg, 'channel_version', 1)},
                         sort_keys=True)
    m_old = None
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                m_old = json.load(f)
            if m_old.get('spec_fp') == spec_fp and os.path.exists(csi_path):
                return True, [], {}
            print(f'[redo] prod_{seq_id:05d} spec 变更或产物残缺，重做')
        except Exception:
            print(f'[redo] prod_{seq_id:05d} meta 损坏，重做')
    os.makedirs(prod_dir, exist_ok=True)

    scene_dir = os.path.join(cfg.scene_root, f"scene_{spec['room']}")
    scene_xml = os.path.join(scene_dir, 'scene.xml')
    with open(os.path.join(scene_dir, 'metadata.json')) as f:
        meta = json.load(f)
    inst = {'room': spec['room'], 'layout': spec['layout']}
    lay = layout_of(cfg, inst, meta)
    rng = np.random.RandomState(cfg.seed_base * 1_000_003 + seq_id)
    strong = spec['tier'] == 'strong' and cfg.strong_rt
    bake_s = (cfg.fall_bake_s if spec['group'] == 'fall'
              else cfg.bake_s_cycle)
    n_frames = int(round(bake_s * cfg.fps_out))

    persons_spec = spec.get('persons') or [
        {'activity': spec['activity'], 'identity': spec['identity']}]

    # 站位（多人首位走廊层级位，其余按层级走廊采样并保持间距；行走者短路径）
    # D83 修正：非首位曾用均匀自由站位——实测 74% 落在离 LOS >2m 的弱暴露区
    # （p50 3.6m），"多出来的人"对链路几乎不可见 → 2p 类按构造塌陷
    placements, taken = [], []
    for pi, ps in enumerate(persons_spec):
        if spec['group'] == 'pc':
            t_p = (spec['tier'] if pi == 0 else
                   str(rng.choice(['strong', 'mid', 'weak'],
                                  p=list(cfg.tier_probs))))
            spot = corridor_spot(meta, lay, t_p, rng, other_spots=taken)
            if ps['activity'] in LOCO_CLASSES:
                wp = short_path_from(meta, rng, spot, 3.5)
                pl = ({'path_wps': wp} if wp
                      else {'spot': spot,
                            'yaw': float(rng.uniform(0, 2 * np.pi))})
            else:
                pl = {'spot': spot, 'yaw': float(rng.uniform(0, 2 * np.pi))}
            if spec.get('mirror'):
                pl = mirror_placement(pl, meta, lay)
        else:
            pl = placement_for(spec, ps, meta, lay, rng, cfg, bake_s,
                               other_spots=taken)
        if pl.get('spot'):
            taken.append(pl['spot'])
        pl['activity'] = ps['activity']
        pl['identity'] = ps['identity']
        placements.append(pl)

    # 信道重做快路径（channel_version 递增）：几何未变——复用已持久化的
    # 人体表面点与旧 meta 的站位/标签，免烘焙免站位重采样
    fast = (m_old is not None and not strong
            and all(os.path.exists(os.path.join(prod_dir, f'body_points_p{pi}.npy'))
                    for pi in range(len(m_old['persons'])))
            and len(m_old['persons']) == len(persons_spec))
    if fast:
        placements = []
        for pi, p_old in enumerate(m_old['persons']):
            placements.append({'activity': p_old['activity'],
                               'identity': p_old['identity'],
                               'spot': p_old.get('spot'),
                               'path_wps': p_old.get('path_wps')})

    # 烘焙（快路径跳过）
    t0 = time.perf_counter()
    bake_dirs, bake_metas, windows_info = [], [], []
    qc = []
    bake_metas_fast = []
    for pi, pl in enumerate(placements):
        if fast:
            bake_metas_fast.append({'pl': pl})
            continue
        ident = characters[pl['identity']]
        clip, window, kw, t_min = choose_clip_and_window(spec, pl, pl, cfg, rng)
        frames_dir = os.path.join(prod_dir, f'bake_p{pi}')
        bmeta = bake_sequence(
            ident['usd'], clip, frames_dir, fps_out=cfg.fps_out,
            n_frames=n_frames, window=window,
            place_xy=tuple(pl['spot']) if pl.get('spot') else (0.0, 0.0),
            place_yaw=float(pl.get('yaw', 0.0)),
            scale_xyz=ident['scale_xyz'], verbose=False,
            path_wps=pl.get('path_wps'),
            pingpong=kw.get('pingpong', False),
            speed_f=kw.get('speed_f', 1.0))
        bake_dirs.append(frames_dir)
        bake_metas.append({'bmeta': bmeta, 't_min': t_min, 'clip': clip,
                           'window': window, 'pl': pl})

    # CSI
    freqs = subcarrier_freqs(cfg.rf_fc_hz, cfg.rf_n_sub)
    base = load_or_solve_baseline(cfg, inst, meta, scene_xml)
    n_rx = len(base['rx'])
    if fast:
        bps = [np.load(os.path.join(prod_dir, f'body_points_p{pi}.npy'))
               for pi in range(len(placements))]
    else:
        bps = [np.load(os.path.join(bd, 'body_points.npy')) for bd in bake_dirs]
    T = min(b.shape[0] for b in bps)
    t1 = time.perf_counter()
    # 天线维归一：基线 (n_rx, n_ant, F)（chver4 时 n_ant=1，存盘为 (n_rx, F)）
    F_n = len(freqs)
    base_csi = base['csi'].reshape(n_rx, -1, F_n)
    n_ant = base_csi.shape[1]
    base_spec = base['csi_spec'].reshape(n_rx, n_ant, F_n)
    base_los = base['los_csi'].reshape(n_rx, n_ant, F_n)
    if strong:
        csi_rt, t_rt = solve_frames(scene_xml, bake_dirs, lay, prod_dir,
                                    sps=cfg.rt_sps, verbose=False,
                                    fc_hz=cfg.rf_fc_hz, n_sub=cfg.rf_n_sub,
                                    ula=cfg.rf_ula)
        csi_rt = np.asarray(csi_rt).reshape(T, n_rx, n_ant, F_n)[:T]
        csi = csi_rt + (base['csi'].reshape(n_rx, n_ant, F_n)
                        - base_spec)[None, :, :, :]
        for pi in range(len(bps)):
            for ri, r in enumerate(base['rx']):
                att = los_blockage_series(base['tx'], r, bps[pi][:T])
                csi[:, ri, :, :] += np.outer(
                    att - 1.0, base_los[ri][0]).reshape(T, n_ant, F_n)
        timing_rt = {'rt_s': round(time.perf_counter() - t1, 2),
                     'per_frame_ms': t_rt.get('per_frame_ms')}
    else:
        csi = np.broadcast_to(base_csi, (T, n_rx, n_ant, F_n)).copy()
        paths_data = (load_baseline_paths(cfg, inst, scene_xml)
                      if cfg.path_occlusion else None)
        if paths_data is None and cfg.path_occlusion and verbose:
            print('  [warn] 路径导出缺失，多径遮挡跳过')
        for pi in range(len(bps)):
            a_body = body_area(placements[pi]['identity'], characters, cfg)
            for ri, r in enumerate(base['rx']):
                csi[:, ri, :, :] += body_channel_model(
                    base['tx'], r, bps[pi][:T], freqs,
                    los_csi=base_los[ri][0], a_body=a_body,
                    body_fidelity=cfg.body_fidelity,
                    cal_d=cfg.body_diffuse_cal)[:, None, :]
                if paths_data is not None:
                    from sionna_gen.har_channel import path_occlusion_perturb
                    csi[:, ri, :, :] += path_occlusion_perturb(
                        base['tx'], r, paths_data['a'][ri],
                        paths_data['tau'][ri], paths_data['vert'][ri],
                        bps[pi][:T], freqs)[:, None, :]
        timing_rt = {'model_s': round(time.perf_counter() - t1, 2)}

    # QC（快路径：几何未变，沿用旧 QC 记录）
    if fast:
        qc = list(m_old.get('qc', []))
    else:
        for pi, bm in enumerate(bake_metas):
            b = bm['bmeta']
            sc = characters[placements[pi]['identity']]['scale_xyz']
            if (bm['pl']['activity'] == SIT_ACTIVITY
                    and min(b['pelvis_z']) > 0.75 * sc[1]):
                qc.append(f'p{pi} sit 未达坐深 (pelvis {min(b["pelvis_z"]):.2f})')
            if bm['pl']['activity'] == FALL_CLASS:
                zb = min(bb['min'][2] for bb in b['bbox'])
                if zb > 0.45:
                    qc.append(f'p{pi} fall 未触地 (min z {zb:.2f})')
            zmin = min(bb['min'][2] for bb in b['bbox'])
            if zmin < -0.08:
                qc.append(f'p{pi} 人体入地 (min z {zmin:.2f})')
    if not np.isfinite(csi).all():
        qc.append('CSI 含 NaN/Inf')
    if csi.shape[0] < n_frames * 0.8:
        qc.append(f'帧数不足 {csi.shape[0]}/{n_frames}')

    # 窗口标签
    win_len = int(round(cfg.window_s * cfg.fps_out))
    stride = int(round(cfg.window_stride_s * cfg.fps_out))
    offs = list(range(0, T - win_len + 1, stride)) or [0]
    for bm in bake_metas:
        bm['f_min'] = (None if bm['t_min'] is None else int(round(
            (bm['t_min'] - bm['window'][0])
            / max(bm['window'][1] - bm['window'][0], 1e-6) * bm['bmeta']['n_frames'])))

    # 产物整理（快路径无烘焙产物）：关节/表面点移到生产根目录，PLY 清理
    for pi, bd in enumerate(bake_dirs):
        for name, dst in (('joint_trajectory.npy', f'joints_p{pi}.npy'),
                          ('body_points.npy', f'body_points_p{pi}.npy')):
            src = os.path.join(bd, name)
            if os.path.exists(src):
                shutil.move(src, os.path.join(prod_dir, dst))
        shutil.rmtree(bd, ignore_errors=True)

    if fast:
        windows = m_old.get('windows', [])
    else:
        windows = []
        for a0 in offs:
            acts, idents = [], []
            for pi, bm in enumerate(bake_metas):
                pl = bm['pl']
                if spec.get('group') == 'sit':
                    center = a0 + win_len // 2
                    a = ('sit_down' if bm['f_min'] is None
                         or center < bm['f_min'] else 'stand_up')
                else:
                    a = pl['activity']
                acts.append(a)
                idents.append(pl['identity'])
            w = {'prod': seq_id, 't0_frame': int(a0), 'n_frames': win_len,
                 'activities': sorted(set(acts)),
                 'identities': sorted(set(idents)),
                 'count': len(acts), 'tier': spec['tier'], 'room': spec['room'],
                 'layout': spec['layout'], 'speed': spec['speed'],
                 'mirror': spec['mirror']}
            windows.append(w)
    shard = os.path.join(cfg.out_root, 'windows',
                         f'w_{spec.get("worker", 0)}.jsonl')
    os.makedirs(os.path.dirname(shard), exist_ok=True)
    with open(shard, 'a') as f:
        for w in windows:
            f.write(json.dumps(w, ensure_ascii=False) + '\n')

    np.savez_compressed(csi_path, csi=csi.astype(np.complex64))
    if fast:
        persons_meta = m_old['persons']
    else:
        persons_meta = []
        for pi, bm in enumerate(bake_metas):
            b, pl = bm['bmeta'], bm['pl']
            persons_meta.append({
                'activity': pl['activity'], 'identity': pl['identity'],
                'gender': characters[pl['identity']].get('gender'),
                'scale_xyz': list(characters[pl['identity']]['scale_xyz']),
                'clip': os.path.basename(bm['clip']),
                'window_s': list(bm['window']), 'n_frames': b['n_frames'],
                'placement_mode': b['placement_mode'],
                'spot': list(pl['spot']) if pl.get('spot') else None,
                'path_wps': pl.get('path_wps'),
                'pelvis_z_min': min(b['pelvis_z']),
                'pelvis_z_max': max(b['pelvis_z'])})
    t_bake = round(time.perf_counter() - t0 - (timing_rt.get('rt_s', 0)
                                               + timing_rt.get('model_s', 0)), 2)
    out_meta = {'seq_id': seq_id, 'spec_fp': spec_fp, 'group': spec['group'],
                'tier': spec['tier'], 'room': spec['room'],
                'layout': spec['layout'],
                'chver': getattr(cfg, 'channel_version', 1),
                'path_occlusion': bool(cfg.path_occlusion),
                'room_size': meta['room'],
                'tx_xyz': list(base['tx']), 'rx_xyz': [list(r) for r in base['rx']],
                'n_frames': int(T), 'n_persons': len(persons_meta),
                'persons': persons_meta, 'windows': windows,
                'qc': qc, 'timing': {'bake_s': t_bake, **timing_rt},
                'rf': {'fc_hz': float(cfg.rf_fc_hz),
                       'n_subcarriers': int(cfg.rf_n_sub),
                       'ula': int(cfg.rf_ula),
                       'delta_f_hz': 312.5e3, 'fps': cfg.fps_out,
                       'body_fidelity': cfg.body_fidelity,
                       'baseline': os.path.relpath(baseline_path(cfg, inst))}}
    tmp = meta_path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(out_meta, f, ensure_ascii=False, indent=1, default=str)
    os.replace(tmp, meta_path)
    if verbose:
        print(f'prod_{seq_id:05d}: {spec["group"]}/{spec["activity"]} '
              f'{spec["tier"]} {len(bake_dirs)}人 room{spec["room"]} '
              f'{len(windows)}窗 QC:{";".join(qc) if qc else "PASS"}')
    return (not qc), qc, out_meta['timing']


# ---------------------------------------------------------------- 阶段入口
# ------------------------------------------------- G1 baselines_fm（代理基线扩产）
def fm_out_dir(cfg):
    return os.path.join(cfg.out_root, getattr(cfg, 'fm_out_dir', 'baselines_fm'))


def fm_baseline_path(cfg, room, layout):
    return os.path.join(fm_out_dir(cfg), f'room{room}_L{layout}.npz')


def v2_rooms_set(cfg, root=None):
    "已用房间集合（productions meta 的 room 字段；代理/下游零相交的核心）。"
    root = root or cfg.out_root
    rooms = set()
    for p in glob.glob(os.path.join(root, 'productions', 'prod_*',
                                    'meta.json')):
        try:
            with open(p) as f:
                rooms.add(int(json.load(f)['room']))
        except Exception:
            pass
    return rooms


def fm_layout_of(cfg, inst, meta):
    "fm 基线布局：收发高度同款确定性抽样；材质 fm_mat_jitter（本批 0 → ITU 标称）。"
    rng = np.random.RandomState(cfg.seed_base * 6151
                                + inst['room'] * 31 + inst['layout'])
    lay = device_layout(meta, rng)
    jm = float(getattr(cfg, 'fm_mat_jitter', 0.0))
    lay['mat_jitter'] = {k: (1.0 + jm * 0.0, 1.0 + jm * 0.0)
                         for k in ('concrete', 'brick', 'wood', 'glass',
                                   'metal', 'plaster')}   # jm=0 → 恒 (1,1)
    return lay


def fm_instances(cfg):
    """G1 实例清单：(a) 孪生 = fm_twin_source 语料的房间集（v2 400 间——
    换根时由 fm_twin_source 指回，否则 0）+ (b) 新房间池×fm_layouts
    （排除孪生房间与本 out_root 已用房间——代理训练与下游零相交）。"""
    twin_src = getattr(cfg, 'fm_twin_source', None) or cfg.out_root
    twin_rooms = sorted(v2_rooms_set(cfg, root=twin_src))
    exclude = set(twin_rooms) | v2_rooms_set(cfg)
    pool = [r for r in available_rooms(cfg) if r not in exclude]
    rng = np.random.RandomState(cfg.seed_base * 7919 + 101)
    fm_rooms = sorted(int(r) for r in
                      rng.permutation(pool)[:int(getattr(cfg, 'fm_n_rooms',
                                                         1000))])
    insts = []
    for r in twin_rooms:
        for l in range(2):                       # 孪生：与下游语料同集
            insts.append({'room': int(r), 'layout': int(l), 'twin': True})
    for r in fm_rooms:
        for l in range(int(getattr(cfg, 'fm_layouts', 10))):
            insts.append({'room': int(r), 'layout': int(l), 'twin': False})
    return insts, twin_rooms, fm_rooms


def phase_baselines_fm(cfg, shard=None, limit=None):
    """G1 baselines_fm：无材质抖动空室基线扩产（主解 + specular + LOS 差分 +
    路径导出；求解设置与 chver=4 现有基线逐项一致，唯一例外 mat_jitter=0）。"""
    insts, twin_rooms, fm_rooms = fm_instances(cfg)
    if shard is not None:
        k, n_shard = shard
        insts = [i for idx, i in enumerate(insts) if idx % n_shard == k]
    if limit:
        insts = insts[:limit]
    out_dir = fm_out_dir(cfg)
    os.makedirs(out_dir, exist_ok=True)
    print(f'[fm] 实例 {len(insts)}（孪生 {len(twin_rooms)} 间 × 2 + 新池 '
          f'{len(fm_rooms)} 间 × {cfg.fm_layouts}），输出 {out_dir}，'
          f'mat_jitter={cfg.fm_mat_jitter}', flush=True)
    t_all = time.perf_counter()
    recs = []
    n_fail = 0
    for n_done, inst in enumerate(insts):
        fpath = fm_baseline_path(cfg, inst['room'], inst['layout'])
        if os.path.exists(fpath):
            continue
        try:
            scene_dir = os.path.join(cfg.scene_root, f"scene_{inst['room']}")
            with open(os.path.join(scene_dir, 'metadata.json')) as f:
                meta = json.load(f)
            lay = fm_layout_of(cfg, inst, meta)
            scene_xml = os.path.join(scene_dir, 'scene.xml')
            res = baseline_solve(scene_xml, lay, out_dir, sps=cfg.baseline_sps,
                                 mat_jitter=lay['mat_jitter'], verbose=False,
                                 fc_hz=cfg.rf_fc_hz, n_sub=cfg.rf_n_sub,
                                 ula=cfg.rf_ula)
            pres = baseline_paths_solve(scene_xml, lay, out_dir,
                                        sps=cfg.baseline_sps,
                                        mat_jitter=lay['mat_jitter'],
                                        verbose=False,
                                        fc_hz=cfg.rf_fc_hz,
                                        n_sub=cfg.rf_n_sub, ula=cfg.rf_ula)
        except Exception as ex:
            # 单实例崩溃不丢整片（重跑同命令自动补；OOM 交给调度消化）
            print(f'[fm fail] room{inst["room"]}_L{inst["layout"]}: {ex!r:.100}',
                  flush=True)
            n_fail += 1
            continue
        np.savez_compressed(fpath, csi=res['csi'], csi_spec=res['csi_spec'],
                            los_csi=res['los_csi'], tx=np.asarray(lay['tx']),
                            rx=np.asarray(lay['rx']))
        np.savez_compressed(fpath.replace('.npz', '_paths.npz'), a=pres['a'],
                            tau=pres['tau'], vert=pres['vert'])
        recs.append({'room': int(inst['room']), 'layout': int(inst['layout']),
                     'file': os.path.basename(fpath),
                     'tx': [float(x) for x in lay['tx']],
                     'rx': [[float(x) for x in r] for r in lay['rx']],
                     'mat_jitter': float(cfg.fm_mat_jitter),
                     'twin': bool(inst['twin'])})
        if (n_done + 1) % 20 == 0:
            rate = (n_done + 1) / max(time.perf_counter() - t_all, 1) * 3600
            print(f'[fm shard{shard}] {n_done + 1}/{len(insts)}'
                  f'（{(time.perf_counter() - t_all) / 3600:.2f} h，'
                  f'≈{rate:.0f} 实例/h）', flush=True)
    mpath = os.path.join(out_dir, f'manifest_shard{shard}.json'
                         if shard is not None
                         else os.path.join(out_dir, 'manifest_shard0.json'))
    with open(mpath, 'w') as f:
        json.dump(recs, f, ensure_ascii=False)
    print(f'[fm shard{shard}] 完成：新建 {len(recs)}/{len(insts)}'
          f'（异常 {n_fail}），'
          f'耗时 {(time.perf_counter() - t_all) / 3600:.2f} h', flush=True)


def merge_fm_manifest(cfg):
    "合并分片 manifest → manifest.json + 验收统计（G1 §5）。"
    out_dir = fm_out_dir(cfg)
    insts = []
    for p in sorted(glob.glob(os.path.join(out_dir, 'manifest_shard*.json'))):
        with open(p) as f:
            insts += json.load(f)
    seen, uniq = set(), []
    for r in insts:
        key = (r['room'], r['layout'])
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    settings = {'fc_hz': float(cfg.rf_fc_hz), 'n_subcarriers': int(cfg.rf_n_sub),
                'ula': int(cfg.rf_ula),
                'delta_f_hz': 312.5e3, 'max_depth': 3,
                'samples_per_src': 1000000,
                'scattering_coefficient': 0.4, 'mat_jitter': 0.0,
                'n_rx': '6-8（墙位候选剔除距 TX<2m）',
                'solver': 'sionna-rt PathSolver deterministic',
                'rt_seed': 20261128, 'baseline_seed': 20261128,
                'channel_version': int(getattr(cfg, 'channel_version', 4))}
    with open(os.path.join(out_dir, 'manifest.json'), 'w') as f:
        json.dump({'settings': settings, 'instances': uniq}, f,
                  ensure_ascii=False, indent=1)
    rooms = sorted({r['room'] for r in uniq})
    v2r = v2_rooms_set(cfg)
    twins = sum(1 for r in uniq if r.get('twin'))
    print(f'manifest.json: {len(uniq)} 实例（孪生 {twins}） | 房间 {len(rooms)} | '
          f'与 v2 相交 {len(set(rooms) & v2r)} | 重复 (room,layout) '
          f'{len(insts) - len(uniq)} | mat_jitter 全 0: '
          f'{all(r["mat_jitter"] == 0.0 for r in uniq)}')
    return uniq


def phase_baselines_paths(cfg, limit=None, shard=None):
    "逐路径导出 solve（多径遮挡用；specular-only，与 csi_spec 同种子同设置）。"
    insts = room_instances(cfg)
    if shard is not None:
        k, n_shard = shard
        insts = [i for idx, i in enumerate(insts) if idx % n_shard == k]
    if limit:
        insts = insts[:limit]
    t_all = time.perf_counter()
    n = 0
    for inst in insts:
        if os.path.exists(baseline_paths_path(cfg, inst)):
            continue
        scene_dir = os.path.join(cfg.scene_root, f"scene_{inst['room']}")
        with open(os.path.join(scene_dir, 'metadata.json')) as f:
            meta = json.load(f)
        lay = layout_of(cfg, inst, meta)
        res = baseline_paths_solve(os.path.join(scene_dir, 'scene.xml'), lay,
                                   os.path.join(cfg.out_root, 'baselines'),
                                   sps=cfg.baseline_sps,
                                   mat_jitter=lay['mat_jitter'], verbose=True)
        np.savez_compressed(baseline_paths_path(cfg, inst), a=res['a'],
                            tau=res['tau'], vert=res['vert'])
        n += 1
        if n % 20 == 0:
            print(f'路径导出进度(shard{shard}) {n}/{len(insts)}'
                  f'（{(time.perf_counter()-t_all)/60:.0f} min）', flush=True)
    print(f'路径导出完成(shard{shard})：新建 {n}/{len(insts)}，'
          f'耗时 {(time.perf_counter() - t_all) / 60:.0f} min', flush=True)


def phase_baselines(cfg, limit=None, shard=None):
    """空室基线：每实例 3 solve（主/specular/LOS 差分）。瓶颈是场景加载
    （~15s，GPU 求解仅 ~4s）——支持分片并行（--baselines-shard k/N）。"""
    insts = room_instances(cfg)
    if shard is not None:
        k, n_shard = shard
        insts = [i for idx, i in enumerate(insts) if idx % n_shard == k]
    if limit:
        insts = insts[:limit]
    t_all = time.perf_counter()
    n = 0
    for inst in insts:
        if os.path.exists(baseline_path(cfg, inst)):
            continue
        scene_dir = os.path.join(cfg.scene_root, f"scene_{inst['room']}")
        with open(os.path.join(scene_dir, 'metadata.json')) as f:
            meta = json.load(f)
        load_or_solve_baseline(cfg, inst, meta,
                               os.path.join(scene_dir, 'scene.xml'),
                               verbose=True)
        n += 1
        if n % 20 == 0:
            print(f'基线进度(shard{shard}) {n}/{len(insts)}'
                  f'（{(time.perf_counter()-t_all)/60:.0f} min）', flush=True)
    print(f'基线完成(shard{shard})：新建 {n} / 分片 {len(insts)}，'
          f'耗时 {(time.perf_counter() - t_all) / 60:.0f} min', flush=True)


def phase_produce(cfg, worker=None, limit=None, verbose=True, plan_path=None):
    "生产阶段：worker 取 plan（缺省 out_root/plan.json，可用 --plan-path 指定"
    "增量计划如 plan_supp.json）中分配给自己的生产（断点续跑）。"
    plan_path = plan_path or os.path.join(cfg.out_root, 'plan.json')
    if not os.path.exists(plan_path):
        raise SystemExit('先运行 --plan 生成 plan.json（含 LPT worker 分配）')
    with open(plan_path) as f:
        specs = json.load(f)
    characters = identity_table(cfg)
    if worker is not None:
        specs = [s for s in specs if s.get('worker') == worker]
    if limit:
        specs = specs[:limit]
    t_all = time.perf_counter()
    n_ok = n_qc = n_fail = 0
    for i, s in enumerate(specs):
        try:
            ok, qc, _ = run_production(s, cfg, characters, verbose=verbose)
        except Exception as ex:
            # 单生产崩溃不拖垮 worker（D83b occ 首跑 12 worker 逐个全崩的教训）
            print(f'[fail] prod_{s["seq_id"]:05d} 异常: {ex!r:.300}', flush=True)
            n_fail += 1
            continue
        n_ok += int(ok)
        n_qc += int(not ok)
        if verbose and (i + 1) % 20 == 0:
            print(f'  worker{worker}: {i + 1}/{len(specs)} '
                  f'（{(time.perf_counter() - t_all) / 60:.0f} min）', flush=True)
    if n_fail:
        print(f'worker{worker} 异常生产 {n_fail} 个（重跑同命令可补）', flush=True)
    print(f'worker{worker} 完成: {len(specs)} 生产（QC PASS {n_ok} / '
          f'带 QC 项 {n_qc} / 异常 {n_fail}），'
          f'耗时 {(time.perf_counter() - t_all) / 3600:.2f} h')


def print_plan_stats(specs, cfg):
    acts = {}
    for s in specs:
        key = (s['group'], s['activity'])
        acts[key] = acts.get(key, 0) + 1
    n_strong = sum(1 for s in specs if s['tier'] == 'strong')
    print(f'生产单元: {len(specs)}（strong {n_strong} / mid '
          f'{sum(1 for s in specs if s["tier"] == "mid")} / weak '
          f'{sum(1 for s in specs if s["tier"] == "weak")}）')
    for (g, a), n in sorted(acts.items()):
        print(f'  {g:6s} {a:14s} {n}')
    est = sum(s['est_s'] for s in specs)
    loads = {}
    for s in specs:
        loads[s['worker']] = loads.get(s['worker'], 0.0) + s['est_s']
    print(f'估计总成本 {est / 3600:.1f} h；LPT worker 负载 '
          f'min {min(loads.values()) / 3600:.1f}h / max {max(loads.values()) / 3600:.1f}h'
          f'（{cfg.workers} 进程）')
    # 窗口数估计
    n_win = 0
    for s in specs:
        T = int(round(production_bake_s(s, cfg) * cfg.fps_out))
        win = int(round(cfg.window_s * cfg.fps_out))
        st = int(round(cfg.window_stride_s * cfg.fps_out))
        n_win += max(1, len(range(0, T - win + 1, st)))
    print(f'窗口序列估计: {n_win}')


def main():
    ap = argparse.ArgumentParser('HAR v2 感知语料编排器')
    ap.add_argument('--config', default=None)
    ap.add_argument('--plan', action='store_true')
    ap.add_argument('--phase', choices=['baselines', 'baselines-paths',
                                        'baselines-fm', 'baselines-fm-manifest',
                                        'produce'], default=None)
    ap.add_argument('--worker', type=int, default=None)
    ap.add_argument('--baselines-shard', default=None, metavar='K/N',
                    help='基线分片并行（K/N：第 K 片 / 共 N 片）')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--plan-path', default=None,
                    help='覆盖生产计划路径（缺省 out_root/plan.json；'
                         '增量补充计划传 plan_supp.json，不触碰原计划记录）')
    ap.add_argument('--verbose', action='store_true', default=True)
    args = ap.parse_args()

    cfg = load_har_config(args.config)
    if args.plan:
        characters = identity_table(cfg)
        specs = plan_sequences(cfg, characters)
        os.makedirs(cfg.out_root, exist_ok=True)
        with open(os.path.join(cfg.out_root, 'plan.json'), 'w') as f:
            json.dump(specs, f, ensure_ascii=False, indent=1)
        print(f'计划已写 {cfg.out_root}/plan.json')
        print_plan_stats(specs, cfg)
        return
    if args.phase == 'baselines':
        shard = None
        if args.baselines_shard:
            k, n = args.baselines_shard.split('/')
            shard = (int(k), int(n))
        phase_baselines(cfg, limit=args.limit, shard=shard)
    elif args.phase == 'baselines-paths':
        shard = None
        if args.baselines_shard:
            k, n = args.baselines_shard.split('/')
            shard = (int(k), int(n))
        phase_baselines_paths(cfg, limit=args.limit, shard=shard)
    elif args.phase == 'baselines-fm':
        shard = None
        if args.baselines_shard:
            k, n = args.baselines_shard.split('/')
            shard = (int(k), int(n))
        phase_baselines_fm(cfg, shard=shard, limit=args.limit)
    elif args.phase == 'baselines-fm-manifest':
        merge_fm_manifest(cfg)
    elif args.phase == 'produce':
        phase_produce(cfg, worker=args.worker, limit=args.limit,
                      verbose=args.verbose, plan_path=args.plan_path)


if __name__ == '__main__':
    main()

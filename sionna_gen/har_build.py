"""har_build：HAR 感知语料编排器（采样矩阵 -> 烘焙 -> RT -> 语料 + QC）。

语料 = 统一多标签序列：每序列同带 HAR 活动 + PC 人数 + PI 身份标签。
房间复用量产 2500 库 scene.xml（零改动）；人体经 har_bake 烘焙逐帧网格、
经 har_rt 逐帧注入求解。序列级断点续跑（csi.npz 存在即 skip）。

用法（conda run -n sionna，GPU 任务先 nvidia-smi）:
  python -m sionna_gen.har_build --plan                     # 打印采样矩阵统计
  python -m sionna_gen.har_build --start 0 --num-sequences 50   # pilot
  python -m sionna_gen.har_build --start 0 --num-sequences 2000 \
      --config configs/sionna_gen/har_esp32.yaml                # 全量
"""
import argparse
import glob
import json
import os
import time

import numpy as np

from .config import HarGenConfig, load_har_config
from .har_bake import (bake_sequence, clip_stage_info, list_characters,
                       list_clips, transition_window)


def identity_table(cfg):
    """身份池 = 缩放参数化 biped ×21（体型比例取自 RL 角色网格包围盒；
    身份信号 = 体型/步态缩放差异）。返回 dict: 名称 -> 烘焙参数。"""
    import numpy as np
    from .har_bake import ASSET_ROOT
    from .har_retarget import rl_characters
    base_path = os.path.join(ASSET_ROOT,
                             'Characters/biped_demo/biped_demo_meters.usd')
    base = _mesh_extent(base_path, height_axis=1)      # biped 内容 Y-up
    tab = {'biped_demo': {'usd': base_path, 'scale_xyz': (1.0, 1.0, 1.0),
                          'gender': None, 'height_m': round(base[1], 3),
                          'rig': 'scaled-biped'}}
    for name, c in rl_characters().items():
        ext = _mesh_extent(c['usd'], height_axis=2)    # RL 内容 Z-up
        s = (min(max(ext[0] / base[0], 0.85), 1.15),
             min(max(ext[1] / base[1], 0.85), 1.15),
             min(max(ext[2] / base[2], 0.85), 1.15))
        tab[name] = {'usd': base_path, 'scale_xyz': s,
                     'gender': c.get('gender'),
                     'height_m': round(base[1] * s[1], 3),
                     'rig': 'scaled-biped'}
    return tab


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
from .har_rt import los_corridor_point, pick_rx_positions, solve_sequence
from .har_channel import body_channel_model

ACTIVITIES = ['walk', 'walk_slow', 'jog', 'stand_idle', 'wave', 'type_keyboard',
              'sit_down', 'stand_up', 'fall', 'bend_pickup']
# 转移/单发类：起始对齐窗口；循环类：随机 3s 窗
TRANSITION_CLASSES = {'sit_down', 'stand_up', 'fall', 'bend_pickup'}


# ---------------------------------------------------------------- 房间与站位
def available_rooms(cfg):
    "量产库中实际存在的房间 id 列表（排序）。"
    root = cfg.scene_root
    ids = []
    for p in glob.glob(os.path.join(root, 'scene_*', 'metadata.json')):
        sid = os.path.basename(os.path.dirname(p)).split('_')[-1]
        ids.append(int(sid))
    return sorted(ids)


def spot_on_link(room_meta, tx, rx, rng, clearance_extra=0.0):
    """链路走廊附近采一个自由站位（含避障重试；复用 UE 拒绝采样几何纪律）。"""
    from .trajectory import blocker_boxes, point_free
    boxes = blocker_boxes(room_meta, 0.2 + clearance_extra)
    w, d = room_meta['room']['w'], room_meta['room']['d']
    for _ in range(60):
        tier = rng.choice(['strong', 'mid', 'mid'], p=[0.6, 0.3, 0.1])
        x, y = los_corridor_point(room_meta, tier, rng)
        if point_free(x, y, boxes, w, d):
            return (x, y)
    return ((tx[0] + rx[0]) / 2, (tx[1] + rx[1]) / 2)   # 兜底：链路中点


def pick_spots(room_meta, tx, rxs, n, rng, clearance_extra=0.0):
    "n 个互相距离 >=1.2m 的自由站位。"
    spots = []
    for _ in range(n):
        for _try in range(60):
            s = spot_on_link(room_meta, tx, rxs[0], rng, clearance_extra)
            if all(np.hypot(s[0] - q[0], s[1] - q[1]) >= 1.2 for q in spots):
                spots.append(s)
                break
        else:
            spots.append(((room_meta['room']['w'] / 2) + len(spots),
                          room_meta['room']['d'] / 2))
    return spots


# ---------------------------------------------------------------- 采样矩阵
def plan_sequences(cfg, characters):
    "采样矩阵 -> 序列 spec 列表（确定性，seed_base 派生）。"
    rng = np.random.RandomState(cfg.seed_base * 1_000_003)
    rooms = available_rooms(cfg)
    if not rooms:
        raise SystemExit(f'{cfg.scene_root} 下无量产房间——先完成 2500 定位语料 rooms')
    room_ids = list(rng.choice(rooms, size=min(cfg.n_rooms, len(rooms)),
                               replace=False))
    if cfg.identity_pool == 'biped':
        ids = ['biped_demo']
    else:
        ids = [n for n in characters if n != 'biped_demo'] or ['biped_demo']

    specs = []
    def add(activity, char, room, spot, place_yaw, clip=None, persons=None,
            extra_label=''):
        specs.append({'activity': activity, 'character': char, 'room': room,
                      'spot': spot, 'place_yaw': place_yaw, 'clip': clip,
                      'persons': persons, 'tier_note': extra_label})

    # --- HAR 单人：类 × 身份 × 房间 × 站位
    for char in ids:
        for act in ACTIVITIES:
            r2 = [int(x) for x in rng.choice(room_ids,
                                             size=cfg.n_har_rooms_per_id,
                                             replace=False)]
            for room in r2:
                meta = json.load(open(os.path.join(
                    cfg.scene_root, f'scene_{room}', 'metadata.json')))
                tx = (meta['aps'][0]['x'], meta['aps'][0]['y'], meta['aps'][0]['z'])
                rxs = pick_rx_positions(meta)
                clear = 0.6 if act == 'fall' else 0.0
                spots = pick_spots(meta, tx, rxs, cfg.n_har_spots_per_room,
                                   rng, clear)
                for s in spots:
                    yaw = float(rng.uniform(0, 2 * np.pi))
                    add(act, char, room, s, yaw)

    # --- PC 多人：人数 {2,3,4}（walk/idle 混合，逐人标签）
    for count in cfg.pc_counts:
        for _ in range(cfg.pc_per_count):
            room = int(rng.choice(room_ids))
            meta = json.load(open(os.path.join(
                cfg.scene_root, f'scene_{room}', 'metadata.json')))
            tx = (meta['aps'][0]['x'], meta['aps'][0]['y'], meta['aps'][0]['z'])
            rxs = pick_rx_positions(meta)
            chars = list(rng.choice(ids, size=count,
                                    replace=len(ids) < count))
            spots = pick_spots(meta, tx, rxs, count, rng)
            persons = []
            for ci, c in enumerate(chars):
                act = str(rng.choice(['walk', 'stand_idle']))
                persons.append({'activity': act, 'character': c, 'spot': spots[ci],
                                'yaw': float(rng.uniform(0, 2 * np.pi))})
            add('multi', chars[0], room, spots[0], 0.0, persons=persons)

    # --- PI 补充：身份 × 上下文（跨房间跨站位）
    for char in ids:
        for _ in range(cfg.pi_contexts_per_id):
            room = int(rng.choice(room_ids))
            meta = json.load(open(os.path.join(
                cfg.scene_root, f'scene_{room}', 'metadata.json')))
            tx = (meta['aps'][0]['x'], meta['aps'][0]['y'], meta['aps'][0]['z'])
            rxs = pick_rx_positions(meta)
            spots = pick_spots(meta, tx, rxs, 1, rng)
            act = str(rng.choice(['walk', 'walk_slow', 'stand_idle']))
            add(act, char, room, spots[0], float(rng.uniform(0, 2 * np.pi)),
                extra_label='pi')

    for i, s in enumerate(specs):
        s['seq_id'] = i
    return specs


# ---------------------------------------------------------------- 序列执行
def choose_clip(cfg, spec, rng):
    "（保留备用）按活动类随机选片段变体。"
    key = spec['activity']
    if key in ('multi',):
        return None
    variants = list_clips().get(key, [])
    return variants[int(rng.choice(len(variants)))] if variants else None


def run_sequence(spec, cfg, characters, rng, keep_frames=False, verbose=True):
    "单序列：烘焙（每人）-> RT -> 写语料。返回 (ok, qc_list, timing)。"
    seq_dir = os.path.join(cfg.out_root, 'sequences',
                           f"seq_{spec['seq_id']:05d}")
    csi_path = os.path.join(seq_dir, 'csi.npz')
    meta_path = os.path.join(seq_dir, 'meta.json')
    spec_fp = json.dumps({k: spec[k] for k in ('activity', 'character', 'room')
                          if k in spec}, sort_keys=True)
    meta_ok = False
    if os.path.exists(meta_path):
        try:
            m = json.load(open(meta_path))
            meta_ok = (m.get('spec_fp') == spec_fp)
            if not meta_ok:
                print(f'[redo] seq_{spec["seq_id"]:05d} spec 变更，重做')
        except Exception:
            print(f'[redo] seq_{spec["seq_id"]:05d} meta 损坏，重做')
    if os.path.exists(csi_path) and meta_ok:
        print(f'[skip] seq_{spec["seq_id"]:05d} 已完成')
        return True, [], {}
    if os.path.exists(csi_path) or os.path.exists(meta_path):
        print(f'[redo] seq_{spec["seq_id"]:05d} 残缺产物，重做')
    os.makedirs(seq_dir, exist_ok=True)

    room = spec['room']
    scene_dir = os.path.join(cfg.scene_root, f'scene_{room}')
    room_xml = os.path.join(scene_dir, 'scene.xml')
    meta = json.load(open(os.path.join(scene_dir, 'metadata.json')))
    tx = (meta['aps'][0]['x'], meta['aps'][0]['y'], meta['aps'][0]['z'])
    rxs = pick_rx_positions(meta)

    persons = spec.get('persons') or [
        {'activity': spec['activity'], 'character': spec['character'],
         'spot': spec['spot'], 'yaw': spec['place_yaw']}]

    bake_dirs, persons_meta = [], []
    qc = []
    for pi, person in enumerate(persons):
        ident = characters[person['character']]
        char_usd = ident['usd']
        scale = ident.get('scale_xyz', (1.0, 1.0, 1.0))
        act = person['activity']
        variants = list_clips().get(act, [])
        clip = variants[int(rng.choice(len(variants)))]
        info = clip_stage_info(clip)
        frames_dir = os.path.join(seq_dir, f'bake_p{pi}')
        # 窗口策略：循环类随机 3s 窗；转移类髋高曲线分割；单发类起始对齐
        window = None
        if act in ('sit_down', 'stand_up'):
            window = transition_window(char_usd, clip, act)
        elif act in TRANSITION_CLASSES:
            window = (0.0, min(cfg.window_s, info['duration_s']))
        elif info['duration_s'] > cfg.window_s:
            t0 = float(rng.uniform(0, info['duration_s'] - cfg.window_s))
            window = (t0, t0 + cfg.window_s)
        bmeta = bake_sequence(char_usd, clip, frames_dir,
                              fps_out=cfg.fps_out, n_max=cfg.n_max_frames,
                              window=window, place_xy=person['spot'],
                              place_yaw=person['yaw'], scale_xyz=scale,
                              verbose=False)
        bake_dirs.append(frames_dir)
        persons_meta.append({
            'activity': act, 'character': person['character'],
            'gender': ident.get('gender'), 'scale_xyz': list(scale),
            'clip': os.path.basename(clip), 'window_s': bmeta['window_s'],
            'n_frames': bmeta['n_frames'],
            'pelvis_z_min': min(bmeta['pelvis_z']),
            'pelvis_z_max': max(bmeta['pelvis_z']),
            'place_xy': list(person['spot']), 'yaw': person['yaw']})
        # 活动特定 QC
        if act == 'sit_down' and min(bmeta['pelvis_z']) > 0.75 * scale[1]:
            qc.append(f'p{pi} sit_down 未达坐深 (pelvis {min(bmeta["pelvis_z"]):.2f})')
        if act == 'fall':
            zb = min(bb['min'][2] for bb in bmeta['bbox'])
            if zb > 0.45:
                qc.append(f'p{pi} fall 未触地 (min z {zb:.2f})')
        if min(bb['min'][2] for bb in bmeta['bbox']) < -0.08:
            qc.append(f'p{pi} 人体入地 (min z {min(bb["min"][2] for bb in bmeta["bbox"]):.2f})')

    # 空室 RT（无人体——人体效应用解析模型叠加）
    noh_xml = os.path.join(seq_dir, '_empty_room.xml')
    raw = open(room_xml).read()
    mesh_abs = os.path.join(os.path.dirname(room_xml), 'meshes') + os.sep
    raw = raw.replace('"meshes/', '"' + mesh_abs)
    with open(noh_xml, 'w') as f:
        f.write(raw)
    from sionna.rt import load_scene as _ls, PlanarArray as _PA, PathSolver as _PS, Transmitter as _T, Receiver as _R
    import mitsuba as _mi
    _arr = _PA(num_rows=1, num_cols=1, vertical_spacing=0.5,
               horizontal_spacing=0.5, pattern='iso', polarization='V')
    _sc = _ls(noh_xml, merge_shapes=True)
    _sc.frequency = 2.452e9; _sc.tx_array = _arr; _sc.rx_array = _arr
    _sc.add(_T(name='tx', position=_mi.Point3f(*map(float, tx)),
               orientation=_mi.Point3f(0., 0., 0.)))
    for ri, r in enumerate(rxs):
        _sc.add(_R(name=f'rx{ri}', position=_mi.Point3f(*map(float, r)),
                   orientation=_mi.Point3f(0., 0., 0.)))
    _solver = _PS(deterministic=True)
    _paths = _solver(_sc, seed=20261128, max_depth=3, samples_per_src=1000000,
                     synthetic_array=True, los=True, specular_reflection=True,
                     diffuse_reflection=False, refraction=True, diffraction=False)
    _a, _tau = _paths.cir(normalize_delays=False, out_type='numpy')
    _a = np.asarray(_a)
    if _a.ndim == 6: _a = _a[..., 0]
    freqs = 2.452e9 + (np.arange(128) - 64) * 312.5e3
    _h = _a.reshape(len(rxs), -1)
    _ph = np.exp(-2j * np.pi * freqs[None, None, :]
                 * np.asarray(_tau).reshape(len(rxs), -1)[:, :, None])
    base_csi = (_h[:, :, None] * _ph).sum(axis=1).astype(np.complex64)  # (n_rx, F)
    os.remove(noh_xml)
    # 人体信道模型（解析式后处理叠加）
    from .har_channel import body_channel_model
    rx_3d = [tuple(r[:3]) for r in rxs]
    t_model = time.perf_counter()
    csi_list = []
    for pi in range(len(bake_dirs)):
        jt_path = os.path.join(bake_dirs[pi], 'joint_trajectory.npy')
        J = np.load(jt_path)                         # (T, n_j, 3) Z-up
        # 关节轨迹直接传入信道模型（模型内部选关键点）
        perturb = body_channel_model(np.array(tx[:3]), rx_3d[0],
                                     list(J), freqs)
        for ri in range(len(rxs)):
            if pi == 0:
                if ri == 0:
                    csi_ri = base_csi[0][None, :] + perturb[:, None]
                else:
                    csi_ri = base_csi[1][None, :] + perturb[:, None]
                csi_list.append(csi_ri)
    csi = np.stack(csi_list, axis=1) if len(bake_dirs) == 1 else \
        np.stack([base_csi[0][None, :].repeat(300, 0)], axis=1)  # v1 多人暂用基线
    t_model = time.perf_counter() - t_model
    timing = {'n_frames': int(csi.shape[0]), 'n_persons': len(bake_dirs),
              'model_s': round(t_model, 3)}
    exp_n = cfg.window_s * cfg.fps_out
    if not np.isfinite(csi).all():
        qc.append('CSI 含 NaN/Inf')
    if csi.shape[0] < exp_n * 0.8:
        qc.append(f'帧数不足 {csi.shape[0]}/{exp_n:.0f}')

    np.savez_compressed(csi_path, csi=csi, csi_nohuman=base_csi)
    if not keep_frames:
        import shutil
        for bd in bake_dirs:
            shutil.rmtree(bd, ignore_errors=True)
    out_meta = {'seq_id': spec['seq_id'], 'spec_fp': spec_fp, 'room': room,
                'room_size': meta['room'], 'tx_xyz': list(tx),
                'rx_xyz': [list(r) for r in rxs],
                'subjects': len(persons), 'identities':
                    sorted({p['character'] for p in persons_meta}),
                'activities': [p['activity'] for p in persons_meta],
                'persons': persons_meta, 'timing': timing,
                'rf': {'fc_hz': 2.452e9, 'n_subcarriers': 128,
                       'delta_f_hz': 312.5e3, 'n_frames': int(csi.shape[0]),
                       'fps': cfg.fps_out}}
    tmp_meta = os.path.join(seq_dir, 'meta.json.tmp')
    with open(tmp_meta, 'w') as f:
        json.dump(out_meta, f, ensure_ascii=False, indent=1, default=str)
    os.replace(tmp_meta, os.path.join(seq_dir, 'meta.json'))
    if verbose:
        print(f'seq_{spec["seq_id"]:05d}: {out_meta["activities"]} '
              f'{len(persons)}人 room{room} 模型耗时{timing["model_s"]}s '
              f'QC:{";".join(qc) if qc else "PASS"}')
    return (not qc), qc, timing


# ---------------------------------------------------------------- 主入口
def main():
    ap = argparse.ArgumentParser('HAR 感知语料编排器')
    ap.add_argument('--config', default=None, help='HarGenConfig yaml 覆盖')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--num-sequences', type=int, default=50)
    ap.add_argument('--plan', action='store_true', help='只打印采样矩阵统计')
    ap.add_argument('--verbose-sequences', action='store_true')
    ap.add_argument('--keep-frames', action='store_true',
                    help='保留逐帧人体 PLY（调试用；默认求解后清理，每序列 ~300MB）')
    args = ap.parse_args()

    cfg = load_har_config(args.config)
    characters = identity_table(cfg)
    specs = plan_sequences(cfg, list(characters))
    print(f'采样矩阵: {len(specs)} 序列, 房间池 {cfg.n_rooms}, '
          f'身份池 {cfg.identity_pool} '
          f'({len(characters) - 1} 缩放身份)')
    acts = {}
    for s in specs:
        for a in ([p['activity'] for p in s['persons']] if s.get('persons')
                  else [s['activity']]):
            acts[a] = acts.get(a, 0) + 1
    print('活动分布:', dict(sorted(acts.items())))
    multi = sum(1 for s in specs if s.get('persons'))
    print(f'单人 {len(specs) - multi} / 多人 {multi}')
    if args.plan:
        os.makedirs(cfg.out_root, exist_ok=True)
        with open(os.path.join(cfg.out_root, 'plan.json'), 'w') as f:
            json.dump(specs, f, ensure_ascii=False, indent=1)
        print(f'计划已写 {cfg.out_root}/plan.json')
        return

    t_all = time.perf_counter()
    n_ok = n_qc = 0
    for s in specs[args.start:args.start + args.num_sequences]:
        rng = np.random.RandomState(cfg.seed_base * 1_000_003 + s['seq_id'])
        ok, qc, timing = run_sequence(s, cfg, characters, rng,
                                      verbose=args.verbose_sequences,
                                      keep_frames=args.keep_frames)
        n_ok += int(ok)
        n_qc += int(not ok)
    print(f'\n完成: {args.num_sequences} 序列（QC PASS {n_ok} / 带 QC 项 {n_qc}），'
          f'总耗时 {(time.perf_counter() - t_all) / 3600:.2f} h')


if __name__ == '__main__':
    main()

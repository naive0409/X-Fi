"""har_rt：HAR 序列逐帧 RT（静态 TX/RX + 逐帧人体网格注入）。

gate 2/3 已验证的同一路径正式化：
  房间 = 量产 2500 库 scene.xml（人体注入，房间本体零改动）
  TX = 房间自带 aps[0] 位置（角落 2.12m）；RX = 相距最远的两个墙位候选 @1.5m
       （第二个 RX 与第一个同 solve，近零成本）
  RF = HAR 口径 2.452GHz / 128 × 312.5kHz（bin64 = DC @ fc，ESP32 HT40 实测对齐）
  人体 = 逐帧 PLY 经 XML 注入 + 站位矩阵（平移 + 朝向）
  材质 = 人体等效参数（自定义 RadioMaterial，失败回退 ITU wood 并记录）

站位分层（信号强度一阶因素，gate 2 实测远离链路则扰动 <1e-6）：
  tier 'strong' 视距线 ±0.5m 内 / 'mid' 0.5–2m / 'weak' >2m
"""
import json
import os
import time

import numpy as np

# HAR RF preset（ESP32 HT40 实测口径）
FC_HZ = 2.452e9
N_SUB = 128
DELTA_F_HZ = 312.5e3
WALL_RX_Z = 1.2           # 胸口高度——LOS 穿越人体躯干（HAR 感知口径）
SAMPLES_PER_SRC = 1_000_000     # 默认（gate2/3 验证口径）；共享 GPU 时可降
SOLVER_KW = dict(max_depth=3, samples_per_src=SAMPLES_PER_SRC, synthetic_array=True,
                 los=True, specular_reflection=True, diffuse_reflection=False,
                 refraction=True, diffraction=False)

# 人体等效材质（2.45GHz 肌肉等效文献均值量级；常数值近似，run 说明如实记录）
BODY_PERMITTIVITY = 45.0
BODY_CONDUCTIVITY = 1.5          # S/m

WALL_CANDIDATES_INSET = 0.5


def subcarrier_freqs():
    "f_k = fc + (k - 64) * Δf（bin64 = DC @ fc，ESP32 约定）。"
    return FC_HZ + (np.arange(N_SUB) - 64) * DELTA_F_HZ


def pick_rx_positions(room_meta):
    "相距最远的两个墙位候选（@1.5m），且远离 TX。"
    w, d = room_meta['room']['w'], room_meta['room']['d']
    tx = np.array([room_meta['aps'][0]['x'], room_meta['aps'][0]['y']])
    cands = [(WALL_CANDIDATES_INSET, WALL_CANDIDATES_INSET),
             (w - WALL_CANDIDATES_INSET, WALL_CANDIDATES_INSET),
             (WALL_CANDIDATES_INSET, d - WALL_CANDIDATES_INSET),
             (w - WALL_CANDIDATES_INSET, d - WALL_CANDIDATES_INSET),
             (w / 2, WALL_CANDIDATES_INSET), (w / 2, d - WALL_CANDIDATES_INSET),
             (WALL_CANDIDATES_INSET, d / 2), (w - WALL_CANDIDATES_INSET, d / 2)]
    best, best_d = None, -1.0
    for i in range(len(cands)):
        for jj in range(i + 1, len(cands)):
            score = min(np.hypot(cands[i][0] - tx[0], cands[i][1] - tx[1]),
                        np.hypot(cands[jj][0] - tx[0], cands[jj][1] - tx[1]))
            pair_d = np.hypot(cands[i][0] - cands[jj][0], cands[i][1] - cands[jj][1])
            if score > best_d:
                best_d, best = score, (cands[i], cands[jj])
    rx0, rx1 = best
    return (rx0[0], rx0[1], WALL_RX_Z), (rx1[0], rx1[1], WALL_RX_Z)


def los_corridor_point(room_meta, tier, rng):
    "TX-RX 视距线上/附近的一个人体站位（tier: strong/mid/weak）。"
    tx = np.array([room_meta['aps'][0]['x'], room_meta['aps'][0]['y']])
    rx0, rx1 = pick_rx_positions(room_meta)[:2]
    rx = np.array(rx0[:2])
    u = rx - tx
    t = float(rng.uniform(0.35, 0.65))               # 链路中段（避开贴墙端点）
    on_line = tx + t * u
    if tier == 'strong':
        off = float(rng.uniform(-0.10, 0.10))    # 人体中心贴 LOS——行走/摆臂稳定遮挡
    elif tier == 'mid':
        off = float(rng.choice([-1, 1]) * rng.uniform(0.3, 1.5))
    else:
        off = float(rng.choice([-1, 1]) * rng.uniform(1.5, 3.0))
    perp = np.array([-u[1], u[0]])
    perp = perp / max(np.linalg.norm(perp), 1e-9)
    p = on_line + off * perp
    return (float(p[0]), float(p[1]))


def solve_sequence(room_xml, persons, tx_xyz, rx_list, out_dir,
                   seed=20261128, freqs=None, verbose=True,
                   samples_per_src=None, body_mat='wood', body_perm=45.0,
                   body_cond=1.5):
    """逐帧多人体注入 + 双 RX solve。返回 (csi (T, len(rx), 128) c64,
    csi_nohuman (len(rx), 128), timing dict)。

    persons: [(frames_dir, place_xy, place_yaw), ...] —— 每人一个烘焙帧目录
    与站位；T = 各人帧数的最小值（逐帧对齐）。人体材质 = 人体等效参数
    （加载后程序化覆写，失败回退 wood 并记录）。"""
    import mitsuba as mi
    from sionna.rt import load_scene, PlanarArray, PathSolver, Transmitter, Receiver

    freqs = subcarrier_freqs() if freqs is None else freqs
    persons = [dict(p) if isinstance(p, dict) else dict(zip(
        ('frames_dir', 'place_xy', 'place_yaw'), p)) for p in persons]
    per_person = []
    for p in persons:
        fs = sorted(f for f in os.listdir(p['frames_dir'])
                    if f.startswith('frame_') and f.endswith('.ply'))
        per_person.append([(os.path.join(p['frames_dir'], f), p) for f in fs])
    n_frames = min(len(pp) for pp in per_person)
    os.makedirs(out_dir, exist_ok=True)
    room_xml_path = room_xml
    raw = open(room_xml_path).read()
    mesh_abs = os.path.join(os.path.dirname(room_xml_path), 'meshes') + os.sep
    raw = raw.replace('"meshes/', '"' + mesh_abs)
    # 人体材质定义插入到材质区（shapes 之前），shape 块插到 </scene> 前——
    # 材质定义在 shapes 之后会被 sionna 材质注册忽略，导致整场景为空
    mat_block = ('\t<bsdf type="itu-radio-material" id="mat-itu_wood_human">\n'
                 '\t\t<string name="type" value="{mat_name}"/>\n'
                 '\t\t<float name="thickness" value="0.1"/>\n'
                 '\t</bsdf>\n')
    mat_def = mat_block.format(mat_name=body_mat)
    BLOCK = ('\t<shape type="ply" id="human_frame_{pi}">\n'
             '\t\t<string name="filename" value="{ply}"/>\n'
             '\t\t<boolean name="face_normals" value="true"/>\n'
             '\t\t<transform name="to_world"><matrix value="{mat}"/></transform>\n'
             '\t\t<ref id="mat-itu_wood_human" name="bsdf"/>\n'
             '\t</shape>\n')
    arr = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5,
                      horizontal_spacing=0.5, pattern='iso', polarization='V')
    solver = PathSolver(deterministic=True)

    def frame_blocks(fi):
        blocks = []
        for pi in range(len(per_person)):
            ply, p = per_person[pi][fi]
            cy, sy = np.cos(p['place_yaw']), np.sin(p['place_yaw'])
            mat = ' '.join(f'{v:.6f}' for v in
                           [cy, -sy, 0, p['place_xy'][0],
                            sy, cy, 0, p['place_xy'][1], 0, 0, 1, 0, 0, 0, 0, 1])
            blocks.append(BLOCK.replace('{pi}', str(pi))
                          .replace('{ply}', ply).replace('{mat}', mat))
        return ''.join(blocks)

    def load_with_human(fi):
        xml = raw.replace('</scene>',
                               mat_def + frame_blocks(fi) + '</scene>')
        tmp = os.path.join(out_dir, f'_frame_{fi}.xml')
        with open(tmp, 'w') as f:
            f.write(xml)
        scene = load_scene(tmp, merge_shapes=True)
        os.remove(tmp)
        return scene

    def add_radios(scene):
        scene.frequency = FC_HZ
        scene.tx_array = arr
        scene.rx_array = arr
        scene.add(Transmitter(name='tx', position=mi.Point3f(*map(float, tx_xyz)),
                              orientation=mi.Point3f(0., 0., 0.)))
        for ri, r in enumerate(rx_list):
            scene.add(Receiver(name=f'rx{ri}',
                               position=mi.Point3f(*map(float, r)),
                               orientation=mi.Point3f(0., 0., 0.)))

    def set_body_material(scene):
        "人体等效参数覆写（加载后键名无 mat-itu_ 前缀）；失败回退 wood 并注明。"
        used = 'body'
        try:
            mats = scene.radio_materials
            keys = [k for k in mats if 'wood_human' in k]
            if keys:
                for k in keys:
                    mats[k].relative_permittivity = body_perm
                    mats[k].conductivity = body_cond
            else:
                used = 'wood(fallback: 人体材质键未找到)'
        except Exception as ex:
            used = f'wood(fallback: {ex!r:.80})'
        return used

    kw = dict(SOLVER_KW)
    if samples_per_src is not None:
        kw['samples_per_src'] = int(samples_per_src)

    def solve_csi(scene):
        paths = solver(scene, seed=seed, **kw)
        a, tau = paths.cir(normalize_delays=False, out_type='numpy')
        a = np.asarray(a)
        if a.ndim == 6:
            a = a[..., 0]
        h = a.reshape(len(rx_list), -1)                  # (n_rx, P)
        ph = np.exp(-2j * np.pi * freqs[None, None, :]
                    * np.asarray(tau).reshape(len(rx_list), -1)[:, :, None])
        return (h[:, :, None] * ph).sum(axis=1).astype(np.complex64)

    # 无人体基线（同收发）
    noh_xml = os.path.join(out_dir, '_no_human.xml')
    with open(noh_xml, 'w') as f:
        f.write(raw.replace('</scene>', mat_def + '</scene>'))
    scene = load_scene(noh_xml, merge_shapes=True)
    add_radios(scene)
    paths = solver(scene, seed=seed, **kw)
    a, tau = paths.cir(normalize_delays=False, out_type='numpy')
    a = np.asarray(a)
    if a.ndim == 6:
        a = a[..., 0]
    h = a.reshape(len(rx_list), -1)
    ph = np.exp(-2j * np.pi * freqs[None, None, :]
                * np.asarray(tau).reshape(len(rx_list), -1)[:, :, None])
    csi_nohuman = (h[:, :, None] * ph).sum(axis=1).astype(np.complex64)
    os.remove(noh_xml)

    csi_frames = []
    t_load = t_solve = 0.0
    body_mat_used = 'body'
    for fi in range(n_frames):
        t0 = time.perf_counter()
        scene = load_with_human(fi)
        add_radios(scene)
        body_mat_used = set_body_material(scene)
        t1 = time.perf_counter()
        c = solve_csi(scene)
        t2 = time.perf_counter()
        t_load += t1 - t0
        t_solve += t2 - t1
        csi_frames.append(c)
        if verbose and fi % 100 == 0:
            print(f'  frame {fi}/{n_frames}  load {(t1-t0)*1e3:.0f}ms '
                  f'solve {(t2-t1)*1e3:.0f}ms')
    csi = np.stack(csi_frames)                       # (T, n_rx, 128)
    timing = {'n_frames': n_frames, 'n_persons': len(persons),
              'per_frame_ms': round((t_load + t_solve) / max(n_frames, 1) * 1e3),
              'load_ms': round(t_load / max(n_frames, 1) * 1e3),
              'solve_ms': round(t_solve / max(n_frames, 1) * 1e3),
              'body_material': body_mat_used}
    if verbose:
        print(f'== {n_frames} 帧 x {len(persons)} 人, 单帧 {timing["per_frame_ms"]}ms '
              f'(load {timing["load_ms"]} + solve {timing["solve_ms"]}), '
              f'材质 {body_mat_used}')
    return csi, csi_nohuman, timing


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser('单序列 RT 自检')
    ap.add_argument('--room-scene', required=True)
    ap.add_argument('--frames-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-max', type=int, default=150)
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.room_scene, 'metadata.json')))
    tx = (meta['aps'][0]['x'], meta['aps'][0]['y'], meta['aps'][0]['z'])
    rx0, rx1 = pick_rx_positions(meta)
    csi, csi_noh, timing = solve_sequence(
        os.path.join(args.room_scene, 'scene.xml'), args.frames_dir,
        (meta['room']['w'] / 2, meta['room']['d'] / 2), 0.0, tx, [rx0, rx1],
        args.out, n_max=args.n_max)
    print('csi', csi.shape, 'no-human', csi_noh.shape)

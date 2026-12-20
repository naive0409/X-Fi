"""har_rt：HAR v2 RT 求解（空室基线复用 + strong 层逐帧人体 specular RT）。

v2 设计（探针 1/2/3 依据，2026-12-05）：
  设备布局：TX 高度 U(0.8,1.6)m（AP 水平位置不变），RX = 全部墙位候选
  （内缩 0.5m，剔除距 TX <2m 者——探针1 发现墙位候选可与 AP 角重合），
  各自高度 U(0.8,1.6)m；一次 solve 全部解出（Receiver 边际成本近零）。
  混合策略：逐帧人体 solve 仅 specular（确定性、无逐帧 MC 噪声）；
  墙面漫散射在空室基线一次性解出（静态、跨帧一致）——ITU 材质默认
  scattering_coefficient=0，diffuse_reflection=True 是空操作，漫散射
  需显式设散射系数（build 的基线阶段负责）。
  LOS 阻挡：PathSolver 的直射径不可被人体阻挡（ITU 薄墙模型），由解析
  模型按 los=True − los=False 差分提取的真实直射径幅度叠加（探针1：
  |h_los| 与自由空间预测比值 1.00）。
  人体 PLY 已是世界系（bake 内摆位），注入用恒等变换（v1 存在二次摆位
  缺陷：bake 与 XML 注入各摆位一次）。

RF 口径不变：fc 2.452GHz / 128 子载波 × 312.5kHz（bin64 = DC @ fc，
ESP32 HT40 实测对齐）。
"""
import os
import time

import numpy as np

FC_HZ = 2.452e9
N_SUB = 128
DELTA_F_HZ = 312.5e3
WALL_INSET = 0.5
TX_Z_RANGE = (0.8, 1.6)           # 设备高度范围（TX 不要太高——用户口径）
RX_Z_RANGE = (0.8, 1.6)
BODY_PERMITTIVITY = 45.0
BODY_CONDUCTIVITY = 1.5           # S/m
RT_SEED = 20261128
SCATTER_COEFF = 0.4               # 墙面/家具漫散射系数（ITU 默认 0 = 无漫散射）


def subcarrier_freqs(fc_hz=None, n_sub=None):
    "f_k = fc + (k - n/2) * Δf（bin n/2 = DC @ fc）；缺省 = chver4 口径。"
    fc = float(fc_hz) if fc_hz is not None else FC_HZ
    n = int(n_sub) if n_sub is not None else N_SUB
    return fc + (np.arange(n) - n // 2) * DELTA_F_HZ


def room_xml_raw(room_xml):
    "读 scene.xml 并把相对 mesh 路径改绝对（mitsuba 无工作目录概念）。"
    raw = open(room_xml).read()
    mesh_abs = os.path.join(os.path.dirname(room_xml), 'meshes') + os.sep
    return raw.replace('"meshes/', '"' + mesh_abs)


def wall_candidates(meta, min_tx_dist=2.0):
    "墙位候选（内缩 0.5m）水平坐标，剔除距 AP 水平 < min_tx_dist 者。"
    w, d = meta['room']['w'], meta['room']['d']
    ap = meta['aps'][0]
    cands = [(WALL_INSET, WALL_INSET), (w - WALL_INSET, WALL_INSET),
             (WALL_INSET, d - WALL_INSET), (w - WALL_INSET, d - WALL_INSET),
             (w / 2, WALL_INSET), (w / 2, d - WALL_INSET),
             (WALL_INSET, d / 2), (w - WALL_INSET, d / 2)]
    return [c for c in cands
            if np.hypot(c[0] - ap['x'], c[1] - ap['y']) >= min_tx_dist]


def pick_rx_positions(room_meta):
    "v1 兼容：相距最远的两个墙位候选 @1.2m。仅旧脚本使用。"
    cands = wall_candidates(room_meta)
    tx = np.array([room_meta['aps'][0]['x'], room_meta['aps'][0]['y']])
    best, best_d = None, -1.0
    for i in range(len(cands)):
        for jj in range(i + 1, len(cands)):
            score = min(np.hypot(cands[i][0] - tx[0], cands[i][1] - tx[1]),
                        np.hypot(cands[jj][0] - tx[0], cands[jj][1] - tx[1]))
            pair_d = np.hypot(cands[i][0] - cands[jj][0],
                              cands[i][1] - cands[jj][1])
            if score > best_d:
                best_d, best = score, (cands[i], cands[jj])
    rx0, rx1 = best
    return (rx0[0], rx0[1], 1.2), (rx1[0], rx1[1], 1.2)


def los_corridor_point(room_meta, rx_xy, tier, rng):
    "TX-RX 视距线上/附近的一个人体站位（tier: strong/mid/weak）。"
    tx = np.array([room_meta['aps'][0]['x'], room_meta['aps'][0]['y']])
    rx = np.asarray(rx_xy[:2], dtype=np.float64)
    u = rx - tx
    t = float(rng.uniform(0.35, 0.65))               # 链路中段（避开贴墙端点）
    on_line = tx + t * u
    if tier == 'strong':
        off = float(rng.uniform(-0.10, 0.10))    # 人体中心贴 LOS——稳定遮挡
    elif tier == 'mid':
        off = float(rng.choice([-1, 1]) * rng.uniform(0.3, 1.5))
    else:
        off = float(rng.choice([-1, 1]) * rng.uniform(1.5, 3.0))
    perp = np.array([-u[1], u[0]])
    perp = perp / max(np.linalg.norm(perp), 1e-9)
    p = on_line + off * perp
    return (float(p[0]), float(p[1]))


def device_layout(meta, rng):
    "房间布局实例的收发配置（TX 高度 + 各 RX 墙位高度独立抽样）。"
    ap = meta['aps'][0]
    return {'tx': (float(ap['x']), float(ap['y']),
                   float(rng.uniform(*TX_Z_RANGE))),
            'rx': [(float(x), float(y), float(rng.uniform(*RX_Z_RANGE)))
                   for x, y in wall_candidates(meta)]}


def solver_kw(diffuse=False, sps=1_000_000):
    return dict(max_depth=3, samples_per_src=int(sps), synthetic_array=True,
                los=True, specular_reflection=True, diffuse_reflection=diffuse,
                refraction=True, diffraction=False)


def _cir_to_csi(paths, n_rx, freqs, ula=1):
    """CIR -> 频域 CSI。ula=1 返回 (n_rx, F)；ula>1 返回 (n_rx, ula, F)。

    cir 输出布局跨调用不定（主解 (n_rx,ula,P[,1])、spec 解 (n_rx,P) 实测）
    ——按 size+tau 一致性归一。性能：按 (rx,ant) 幅度剪枝（保留 ≥max×1e-3
    或 top 4000 径）后逐 (rx,ant) 做频域转换——v3 (7,4,256SC×~2.8万径)
    全展开 ≈ 2 亿复元素 exp，单线程 ~2 min/实例（D89c 实测瓶颈）。"""
    a, tau = paths.cir(normalize_delays=False, out_type='numpy')
    a = np.asarray(a)
    if a.ndim == 6:
        a = a[..., 0]
    tau = np.asarray(tau).ravel()
    a = np.asarray(a).ravel()
    n_ula = int(ula)
    # 布局归一（候选 + tau 一致性消歧）
    cands = []
    if a.size % (n_rx * n_ula) == 0:
        cands.append((n_rx, n_ula, a.size // (n_rx * n_ula)))
    if a.size % n_rx == 0:
        cands.append((n_rx, 1, a.size // n_rx))
    chosen = None
    for shp in cands:
        n_el = shp[0] * shp[1] * shp[2]
        if tau.size in (n_el, shp[0] * shp[2] * n_ula, shp[0] * shp[2]):
            chosen = shp
            break
    if chosen is None:
        chosen = cands[-1]
    A = a.reshape(chosen).astype(np.complex64)          # (n_rx, ula, P)
    if tau.size == chosen[0] * chosen[1] * chosen[2]:
        T = tau.reshape(chosen)                       # 逐天线 tau
    else:
        T = tau.reshape(chosen[0], 1, chosen[2])      # 阵列级 tau
    freqs = np.asarray(freqs, dtype=np.float32)
    csi = np.zeros((chosen[0], chosen[1], len(freqs)), dtype=np.complex64)
    for rx in range(chosen[0]):
        for ant in range(chosen[1]):
            av = A[rx, 0 if A.shape[1] == 1 else ant]
            mx = np.abs(av).max()
            if mx <= 0:
                continue
            keep = np.abs(av) >= max(mx * 1e-3, 1e-30)
            if keep.sum() > 4000:
                idx = np.argsort(np.abs(av[keep]))[-4000:]
                keep_idx = np.where(keep)[0][idx]
                keep = np.zeros_like(keep)
                keep[keep_idx] = True
            av = av[keep]
            tv = T[rx, 0 if T.shape[1] == 1 else ant][keep]
            ph = np.exp((-2j * np.pi *
                         np.outer(tv, freqs)).astype(np.complex64))
            csi[rx, ant] = (av[:, None].astype(np.complex64) * ph).sum(axis=0)
    if n_ula == 1:
        csi = csi[:, 0, :]
    return csi


_HUMAN_MAT_ID = 'mat-itu_wood_human'
# 人体材质定义必须在 shapes 之前（材质块在 shapes 之后会被 sionna 注册
# 忽略，导致整场景为空——v1 教训）；shape 无 to_world（PLY 已世界系）
_HUMAN_MAT_XML = ('\t<bsdf type="itu-radio-material" id="%s">\n'
                  '\t\t<string name="type" value="wood"/>\n'
                  '\t\t<float name="thickness" value="0.1"/>\n'
                  '\t</bsdf>\n' % _HUMAN_MAT_ID)
_HUMAN_SHAPE_XML = ('\t<shape type="ply" id="human_p{pi}">\n'
                    '\t\t<string name="filename" value="{ply}"/>\n'
                    '\t\t<boolean name="face_normals" value="true"/>\n'
                    '\t\t<ref id="%s" name="bsdf"/>\n'
                    '\t</shape>\n' % _HUMAN_MAT_ID)


def _load_scene_with(raw, frame_plys, tmp_path):
    from sionna.rt import load_scene
    blocks = _HUMAN_MAT_XML + ''.join(
        _HUMAN_SHAPE_XML.format(pi=pi, ply=ply)
        for pi, ply in enumerate(frame_plys))
    with open(tmp_path, 'w') as f:
        f.write(raw.replace('</scene>', blocks + '</scene>'))
    scene = load_scene(tmp_path, merge_shapes=True)
    os.remove(tmp_path)
    return scene


def _add_radios(scene, layout, fc_hz=None, ula=None, tx_ula=1):
    import mitsuba as mi
    from sionna.rt import PlanarArray, Receiver, Transmitter
    fc = float(fc_hz) if fc_hz is not None else FC_HZ
    n_ula = max(1, int(ula) if ula is not None else 1)
    n_tx = max(1, int(tx_ula))
    lam_half = 0.5                                  # 间距以波长为单位（λ/2）
    arr_rx = PlanarArray(num_rows=1, num_cols=n_ula,
                         vertical_spacing=lam_half,
                         horizontal_spacing=lam_half,
                         pattern='iso', polarization='V')
    arr_tx = PlanarArray(num_rows=1, num_cols=n_tx,
                         vertical_spacing=lam_half,
                         horizontal_spacing=lam_half,
                         pattern='iso', polarization='V')
    scene.tx_array = arr_tx
    scene.rx_array = arr_rx
    scene.frequency = fc
    scene.add(Transmitter(name='tx', position=mi.Point3f(*map(float,
                                                                layout['tx'])),
                          orientation=mi.Point3f(0., 0., 0.)))
    for ri, r in enumerate(layout['rx']):
        scene.add(Receiver(name=f'rx{ri}',
                           position=mi.Point3f(*map(float, r)),
                           orientation=mi.Point3f(0., 0., 0.)))
    return len(layout['rx'])


def set_body_material(scene, perm=BODY_PERMITTIVITY, cond=BODY_CONDUCTIVITY):
    "人体等效参数覆写（加载后键名无 mat-itu_ 前缀）；失败回退 wood 并注明。"
    used = 'body'
    try:
        keys = [k for k in scene.radio_materials if 'wood_human' in k]
        if keys:
            for k in keys:
                scene.radio_materials[k].relative_permittivity = perm
                scene.radio_materials[k].conductivity = cond
        else:
            used = 'wood(fallback: 人体材质键未找到)'
    except Exception as ex:
        used = f'wood(fallback: {ex!r:.80})'
    return used


def set_scatter_coefficient(scene, coeff=SCATTER_COEFF):
    "墙面/家具漫散射系数（ITU 默认 0；vacuum/人体材质跳过）。返回改写键。"
    touched = []
    for k, mat in scene.radio_materials.items():
        low = k.lower()
        if 'vacuum' in low or 'human' in low:
            continue
        try:
            mat.scattering_coefficient = coeff
            touched.append(k)
        except Exception:
            pass
    return touched


def apply_mat_jitter(scene, jitter):
    """材质域随机化：jitter = {关键字: (εr 倍率, σ 倍率)}，按材料键子串
    匹配（键如 'itu_concrete' 含 'concrete'）。返回实际改写的键。"""
    touched = []
    for k, mat in scene.radio_materials.items():
        low = k.lower()
        if 'vacuum' in low or 'human' in low:
            continue
        for key, (fe, fs) in jitter.items():
            if key in low:
                if abs(fe - 1.0) < 1e-12 and abs(fs - 1.0) < 1e-12:
                    break                      # 因子恒 1（mat_jitter=0）→ 严格 no-op（G1）
                try:
                    # drjit 属性读数需 np.asarray 转换（直接 float() 会
                    # TypeError → 曾被 except 静默吞掉：材质抖动从未生效，
                    # D85 发现——现有全部基线本就是 ITU 标称材质）
                    eps = float(np.asarray(mat.relative_permittivity)
                                .ravel()[0])
                    sig = float(np.asarray(mat.conductivity).ravel()[0])
                    mat.relative_permittivity = eps * fe
                    mat.conductivity = sig * fs
                    touched.append(k)
                except Exception:
                    pass
                break
    return touched



def baseline_solve(room_xml, layout, out_dir, sps=1_000_000, seed=RT_SEED,
                   diffuse=True, scatter=True, mat_jitter=None, verbose=True,
                   fc_hz=None, n_sub=None, ula=1):
    """空室基线（无人体）：主 solve（diffuse+scatter）+ specular solve +
    LOS 差分 solve（los=False）。返回 dict:
      csi      (n_rx,F) 含漫散射基线（mid/weak 解析层叠加用）
      csi_spec (n_rx,F) 纯 specular 基线（strong 层静态漫散射 = csi−csi_spec）
      los_csi  (n_rx,F) 真实直射径 CSI（解析阻挡衰减作用其上）
      timing   各 solve 毫秒
    mat_jitter: 材质域随机化 {关键字: (εr 倍率, σ 倍率)}（探针3：散射系数
    0.4 下静态漫散射占 |CSI| 的 26–121%，每实例一份抖动）。"""
    from sionna.rt import PathSolver
    raw = room_xml_raw(room_xml)
    freqs = subcarrier_freqs(fc_hz, n_sub)
    os.makedirs(out_dir, exist_ok=True)
    # 临时 XML 按 pid 唯一（多进程并行基线共用 out_dir，同名会互删）
    scene = _load_scene_with(raw, [],
                             os.path.join(out_dir, f'_b_{os.getpid()}.xml'))
    n_rx = _add_radios(scene, layout, fc_hz=fc_hz, ula=ula)
    if scatter:
        set_scatter_coefficient(scene)
    if mat_jitter:
        apply_mat_jitter(scene, mat_jitter)
    solver = PathSolver(deterministic=True)
    timing = {}
    t0 = time.perf_counter()
    csi = _cir_to_csi(solver(scene, seed=seed, **solver_kw(diffuse, sps)),
                      n_rx, freqs, ula)
    timing['main_ms'] = round((time.perf_counter() - t0) * 1e3)
    t0 = time.perf_counter()
    csi_spec = _cir_to_csi(solver(scene, seed=seed, **solver_kw(False, sps)),
                           n_rx, freqs, ula)
    timing['spec_ms'] = round((time.perf_counter() - t0) * 1e3)
    t0 = time.perf_counter()
    kw = solver_kw(False, sps)
    kw['los'] = False
    los_off = _cir_to_csi(solver(scene, seed=seed, **kw), n_rx, freqs, ula)
    timing['los_ms'] = round((time.perf_counter() - t0) * 1e3)
    if verbose:
        print(f'  基线: main {timing["main_ms"]}ms spec {timing["spec_ms"]}ms '
              f'los {timing["los_ms"]}ms ({n_rx} RX)')
    return {'csi': csi, 'csi_spec': csi_spec, 'los_csi': csi_spec - los_off,
            'timing': timing}


def baseline_paths_solve(room_xml, layout, out_dir, sps=1_000_000, seed=RT_SEED,
                         mat_jitter=None, verbose=True,
                         fc_hz=None, n_sub=None, ula=1):
    """specular-only 求解 + 逐路径导出（多径遮挡用；与 baseline_solve 的
    csi_spec 同种子同设置（含材质抖动），求和应与 csi_spec 一致）。

    返回 dict: a (n_rx,P) c64 / tau (n_rx,P) f64 / vert (n_rx,P,D,3) f32
    （D=max_depth 交互点，零槽 = 无效）/ tx / rx。
    直射径（零有效交互点）不导出——其遮挡由 los_blockage_series 处理，
    避免双重计入。"""
    from sionna.rt import PathSolver
    raw = room_xml_raw(room_xml)
    os.makedirs(out_dir, exist_ok=True)
    scene = _load_scene_with(raw, [], os.path.join(out_dir,
                                                   f'_bp_{os.getpid()}.xml'))
    n_rx = _add_radios(scene, layout, fc_hz=fc_hz, ula=ula)
    set_scatter_coefficient(scene)
    if mat_jitter:
        apply_mat_jitter(scene, mat_jitter)
    solver = PathSolver(deterministic=True)
    paths = solver(scene, seed=seed, **solver_kw(False, sps))
    a, tau = paths.cir(normalize_delays=False, out_type='numpy')
    a = np.asarray(a)
    if a.ndim == 6:
        a = a[..., 0]                                     # 末维 = 极化
    a = np.asarray(a).reshape(n_rx, int(ula), -1).mean(axis=1)  # RX 天线均值 → (n_rx, P)
    tau = np.asarray(tau, dtype=np.float64).reshape(n_rx, -1)   # (n_rx, P)
    vert = np.asarray(paths.vertices, dtype=np.float32)   # (D, n_rx, 1, P, 3)
    vert = vert[:, :, 0].transpose(1, 0, 2, 3)            # (n_rx, D, P, 3)
    vert = vert.transpose(0, 2, 1, 3)                     # (n_rx, P, D, 3)
    # 无交互点的路径（直射径）标记：全零交互
    los_mask = (np.abs(vert) < 1e-9).all(axis=(-1, -2))   # (n_rx, P)
    a[los_mask] = 0                                       # 直射径从遮挡集剔除
    if verbose:
        print(f'  路径导出: {a.shape[1]} 路径/RX（直射径剔除 '
              f'{int(los_mask.sum())}）')
    return {'a': a, 'tau': tau, 'vert': vert,
            'tx': np.asarray(layout['tx']), 'rx': np.asarray(layout['rx']),
            'max_depth': 3}


def solve_frames(room_xml, frames_dirs, layout, out_dir, sps=1_000_000,
                 seed=RT_SEED, frame_ids=None, verbose=True,
                 perm=BODY_PERMITTIVITY, cond=BODY_CONDUCTIVITY,
                 fc_hz=None, n_sub=None, ula=1):
    """strong 层逐帧人体 specular RT（多人同帧注入；PLY 已世界系，恒等变换）。

    frames_dirs: [dir, ...] 每人一个烘焙帧目录（frame_XXXX.ply）
    返回 (csi (T, n_rx, F) complex64, timing)。T = 各人帧数最小值。"""
    from sionna.rt import PathSolver
    raw = room_xml_raw(room_xml)
    freqs = subcarrier_freqs(fc_hz, n_sub)
    per_person = []
    for fd in frames_dirs:
        fs = sorted(f for f in os.listdir(fd)
                    if f.startswith('frame_') and f.endswith('.ply'))
        per_person.append([os.path.join(fd, f) for f in fs])
    n_frames = min(len(pp) for pp in per_person)
    ids = list(range(n_frames)) if frame_ids is None else list(frame_ids)
    os.makedirs(out_dir, exist_ok=True)
    solver = PathSolver(deterministic=True)
    kw = solver_kw(False, sps)
    n_rx = len(layout['rx'])
    csi_frames = []
    t_load = t_solve = 0.0
    used = 'body'
    for fi in ids:
        t0 = time.perf_counter()
        plys = [pp[fi] for pp in per_person]
        scene = _load_scene_with(raw, plys,
                                 os.path.join(out_dir, f'_f_{fi}.xml'))
        n_rx = _add_radios(scene, layout, fc_hz=fc_hz, ula=ula)
        used = set_body_material(scene, perm, cond)
        t1 = time.perf_counter()
        csi_frames.append(_cir_to_csi(solver(scene, seed=seed, **kw),
                                      n_rx, freqs, ula))
        t2 = time.perf_counter()
        t_load += t1 - t0
        t_solve += t2 - t1
        if verbose and fi % 100 == 0:
            print(f'  frame {fi}/{len(ids)} load {(t1-t0)*1e3:.0f}ms '
                  f'solve {(t2-t1)*1e3:.0f}ms')
    timing = {'n_frames': len(ids), 'n_persons': len(frames_dirs),
              'per_frame_ms': round((t_load + t_solve) / max(len(ids), 1) * 1e3),
              'load_ms': round(t_load / max(len(ids), 1) * 1e3),
              'solve_ms': round(t_solve / max(len(ids), 1) * 1e3),
              'body_material': used}
    return np.stack(csi_frames), timing

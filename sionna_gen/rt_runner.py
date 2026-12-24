"""rt_runner：单场景 GPU 射追 -> dloc_cache 同构 CSI 缓存。

流程（Sionna RT 2.2 已核实 API）：
  load_scene(scene.xml) -> scene.frequency -> PlanarArray(AP 2x2 iso / UE 单天线 iso)
  -> 每 AP 一个 Transmitter、每 UE 一个 Receiver -> PathSolver(deterministic=True)
  -> paths.cfr(frequencies, normalize_delays=False, out_type="numpy")（每子载波频响
     H(f)=Σ a_i^b e^{-j2πfτ_i}，shape [rx, rx_ant, tx, tx_ant, t, f]）
  -> 缓存布局与 build_dloc_cache 逐位同构：CSI_<sc>.npy (N,32,234) float32，
     每 AP 8 行 = [ant0_re, ant0_im, ..., ant3_im]（ant-major、re/im-minor），
     不足 4 AP 补零；sidecar_<sc>.npz = labels/ap_centroids/valid_ap/n_ap/p1_stats
     （p1 只用前 90% 样本，与 DLoc 的 train 块纪律一致）。
子载波频点：f_k = fc + (k - (n-1)/2)·Δf（居中于 fc，Nexmon 口径）。
确定性：solver 级 deterministic=True + 每场景独立 seed（PathSolver 默认非确定，勿改回）。
"""
import csv
import json
import os
import time

import numpy as np

from .config import N_AP_SLOTS, BAND_W, N_BANDS, scene_seed

SUBCARRIERS_FILE = 'CSI_{}.npy'
SIDECAR_FILE = 'sidecar_{}.npz'


def subcarrier_frequencies(cfg):
    "f_k = fc + (k-(n-1)/2)·Δf，(n,) float64。"
    k = np.arange(cfg.n_subcarriers)
    return cfg.fc_hz + (k - (cfg.n_subcarriers - 1) / 2.0) * cfg.delta_f_hz


def trace_scene(scene_dir, dirs_map, cfg, overwrite=False):
    """单场景射追 + 缓存。返回 (csi_path, timing dict)；已有缓存则 skip。"""
    import mitsuba as mi
    from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver

    with open(os.path.join(scene_dir, 'metadata.json')) as f:
        meta = json.load(f)
    scenario = f"scene_{meta['scene_id']}"
    csi_path = os.path.join(dirs_map['cache'], SUBCARRIERS_FILE.format(scenario))
    side_path = os.path.join(dirs_map['cache'], SIDECAR_FILE.format(scenario))
    if os.path.exists(csi_path) and os.path.exists(side_path) and not overwrite:
        print(f'[skip] {scenario} 已有缓存')
        return csi_path, None

    scene = load_scene(os.path.join(scene_dir, 'scene.xml'), merge_shapes=True)
    scene.frequency = cfg.fc_hz
    scene.tx_array = PlanarArray(num_rows=cfg.tx_rows, num_cols=cfg.tx_cols,
                                 vertical_spacing=cfg.tx_spacing_wl,
                                 horizontal_spacing=cfg.tx_spacing_wl,
                                 pattern=cfg.tx_pattern, polarization=cfg.tx_polarization)
    scene.rx_array = PlanarArray(num_rows=cfg.rx_rows, num_cols=cfg.rx_cols,
                                 vertical_spacing=cfg.rx_spacing_wl,
                                 horizontal_spacing=cfg.rx_spacing_wl,
                                 pattern=cfg.rx_pattern, polarization=cfg.rx_polarization)
    for i, ap in enumerate(meta['aps']):
        scene.add(Transmitter(name=f'ap{i}',
                              position=mi.Point3f(float(ap['x']), float(ap['y']),
                                                  float(ap['z'])),
                              orientation=mi.Point3f(0.0, 0.0, 0.0)))
    for i, ue in enumerate(meta['ues']):
        scene.add(Receiver(name=f'ue{i}',
                           position=mi.Point3f(float(ue['x']), float(ue['y']),
                                               cfg.ue_height_m),
                           orientation=mi.Point3f(0.0, 0.0, 0.0)))

    seed = scene_seed(cfg, meta['scene_id'])
    solver = PathSolver(deterministic=True)
    t0 = time.perf_counter()
    paths = solver(scene,
                   max_depth=cfg.max_depth,
                   samples_per_src=cfg.samples_per_src,
                   synthetic_array=cfg.synthetic_array,
                   los=cfg.los,
                   specular_reflection=cfg.specular_reflection,
                   diffuse_reflection=cfg.diffuse_reflection,
                   refraction=cfg.refraction,
                   diffraction=cfg.diffraction,
                   seed=seed)
    t1 = time.perf_counter()
    freqs = subcarrier_frequencies(cfg)
    h_re, h_im = paths.cfr(frequencies=freqs,
                           normalize_delays=cfg.normalize_delays,
                           out_type='numpy')
    t2 = time.perf_counter()
    # [rx, rx_ant, tx, tx_ant, t(=1), f] -> 每 AP (n_ue, 4 ant, 234) 复数
    h_re = np.asarray(h_re)[:, 0, :, :, 0, :]
    h_im = np.asarray(h_im)[:, 0, :, :, 0, :]
    n_ue, n_ap, n_ant, n_sub = h_re.shape
    assert n_sub == cfg.n_subcarriers and n_ap == len(meta['aps']), \
        (h_re.shape, len(meta['aps']))

    labels = np.asarray([[u['x'], u['y']] for u in meta['ues']], dtype=np.float32)
    out = np.zeros((n_ue, N_AP_SLOTS * 2 * n_ant, n_sub), dtype=np.float32)
    for a in range(n_ap):
        inter = np.stack([h_re[:, a], h_im[:, a]], axis=2)   # (n_ue, 4, 2, 234)
        out[:, a * 8:(a + 1) * 8, :] = inter.reshape(n_ue, 8, n_sub)

    cents = np.zeros((N_AP_SLOTS, 2), dtype=np.float32)
    for i, ap in enumerate(meta['aps']):
        cents[i] = (ap['x'], ap['y'])
    valid = np.zeros(N_AP_SLOTS, dtype=bool)
    valid[:n_ap] = True

    # p1_stats (4,9)：逐 (AP,频带) 平均 |CSI|，只用前 90%（与 DLoc train 块纪律一致）
    n_train = int(round(n_ue * 0.9))
    mag = np.abs(out[:n_train])
    p1 = np.zeros((N_AP_SLOTS, N_BANDS), dtype=np.float32)
    for a in range(n_ap):
        rows = slice(a * 8, a * 8 + 8)
        p1[a] = mag[:, rows, :].reshape(n_train, 8, N_BANDS, BAND_W).mean(axis=(0, 1, 3))

    np.save(csi_path, out)
    np.savez(side_path, labels=labels, n_ap=n_ap, valid_ap=valid, ap_centroids=cents,
             p1_stats=p1)
    timing = {'scenario': scenario, 'solve_s': round(t1 - t0, 2),
              'cfr_s': round(t2 - t1, 2), 'n_ue': n_ue, 'n_ap': n_ap}
    print(f'{scenario}: solve {timing["solve_s"]}s, cfr {timing["cfr_s"]}s '
          f'-> CSI {out.shape}')
    return csi_path, timing


def append_timing(dirs_map, timing):
    "实测耗时追加 sionna_dataset/rt_timing.csv（估算表校准用）。"
    path = os.path.join(dirs_map['root'], 'rt_timing.csv')
    new = not os.path.exists(path)
    fields = ['scenario', 'mode', 'solve_s', 'cfr_s', 'prune_s', 'n_snapshots',
              'n_tx', 'human']
    new_row = {'scenario': timing.get('scenario'), 'mode': timing.get('mode', 'dloc'),
               'solve_s': timing.get('solve_s'), 'cfr_s': timing.get('cfr_s'),
               'prune_s': timing.get('prune_s'), 'n_snapshots': timing.get('n_ue'),
               'n_tx': timing.get('n_ap'), 'human': timing.get('human')}
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(new_row)


# =================================================================
# rooms10 对齐模式（Phase PC 主线）：单 TX-SISO × 轨迹快照
# =================================================================
C_M_S = 299_792_458.0


def _band_freqs(n_sub, delta_f, fc):
    "f_k = fc + (k-(n-1)/2)*delta_f（与 subcarrier_frequencies 同式，可变 n）。"
    k = np.arange(n_sub)
    return fc + (k - (n_sub - 1) / 2.0) * delta_f


def trace_scene_rooms10(scene_dir, dataset_dir, cfg, overwrite=False,
                        bandwidth_override=None):
    """单场景 rooms10 对齐射追 + dataset_10rooms 同构产物。

    solve A batched（T 个快照位置全作为 Receiver）；人体开时追加 T 次逐快照
    solve（人体 mesh 经 XML transform 注入场景——sionna-rt 2.2 不暴露路径折点
    坐标，场景内遮挡是唯一物理精确实现）。CSI 从系数/时延频域合成（cir<->csi
    严格互推由构造保证；**cir 不落盘**——用户决策：数据集不含 cir，系数仅在
    内存中用于 CSI 合成与统计，信道元数据在 link_summary.csv）。

    产物（dataset_dir/scene_<id>/radio/）：
      csi.npz          ideal_csi (T,n_ant,256) c64（n_ant=1 时 (T,256) 保持旧形）/
                       estimated_csi (4,T,n_ant,256) c64（n_ant=1 时 (4,T,256)）/
                       valid_snapshot (T,) / subcarrier_offsets_hz / subcarrier_hz /
                       pilot_symbols / noise_variance (4,) / target_snr_db / nmse_db /
                       metadata_json（含 bandwidth_preset/rx_array/channel_version）
      csi_<other>.npz  双口径另一 preset 同 schema（also_write_other_preset 时）
      link_summary.csv 镜像 10rooms 列（los/num_paths/first_path_delay_ns/
                       sum_path_gain_db/human 位姿/UE 坐标/时间戳）
      run.json         镜像 10rooms 键（+ rx_array/channel_version/human_blockage）
      （上级目录）sidecar_pc.npz：p1_stats (n_ant,8)（前 90% 快照）+
                       p2_stats (3,)（n_paths/first_delay_ns/mean_gain_db）

    多天线（v3 loc，cfg.rx_rows×cfg.rx_cols>1）：cir 布局按 har_rt._cir_to_csi
    同规则归一为 (n_rx,n_ant,P) + tau；逐快照按跨天线总能量保留 N_PATH_SLOTS
    径（保留天线维与 tau 对齐）；CSI 频域合成全程向量化（无逐链路循环）。

    返回 timing dict（append_timing 用）。"""
    import json as _json
    import mitsuba as mi
    from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver

    from .config import BANDWIDTH_PRESETS, N_PATH_SLOTS, scene_seed

    with open(os.path.join(scene_dir, 'metadata.json')) as f:
        meta = _json.load(f)
    scenario = f"scene_{meta['scene_id']}"
    radio_dir = os.path.join(dataset_dir, scenario, 'radio')
    os.makedirs(radio_dir, exist_ok=True)
    done_flag = os.path.join(radio_dir, 'run.json')
    if os.path.exists(done_flag) and not overwrite:
        print(f'[skip] {scenario} 已有 radio 产物')
        return None

    n_ant = int(cfg.rx_rows) * int(cfg.rx_cols)        # UE 天线数（ULA: 1×n_ula）
    preset_main = (bandwidth_override or getattr(cfg, 'bandwidth_preset', 'narrow'))
    also_other = bool(getattr(cfg, 'also_write_other_preset', True))
    preset_other = ({'narrow': 'wide', 'wide': 'narrow'}.get(preset_main)
                    if also_other else None)
    df_main = BANDWIDTH_PRESETS[preset_main]
    df_other = BANDWIDTH_PRESETS[preset_other] if preset_other else None
    freqs = _band_freqs(cfg.n_subcarriers, df_main, cfg.fc_hz)
    scatter_coeff = float(getattr(cfg, 'scatter_coeff', 0.0) or 0.0)
    channel_version = int(getattr(cfg, 'channel_version', 5))

    ap = meta['aps'][0]                                   # rooms10：恒单 TX
    traj = meta['trajectory']
    ue_xyz = np.asarray(traj['positions'], dtype=np.float64)          # (T, 3)
    capture_t = np.asarray(traj['capture_time_s'], dtype=np.float64)
    yaw_t = np.asarray(traj['heading_yaw_rad'], dtype=np.float64)
    tx_xyz = np.array([ap['x'], ap['y'], ap['z']])
    T = len(ue_xyz)

    seed = scene_seed(cfg, meta['scene_id'])
    solver = PathSolver(deterministic=True)
    t0 = time.perf_counter()

    def _new_scene(xml_path, rx_xyz):
        "加载场景 + 天线/单 TX + rx_xyz 逐行 Receiver（solveA 分块与人体逐快照共用）。"
        sc = load_scene(xml_path, merge_shapes=True)
        sc.frequency = cfg.fc_hz
        sc.tx_array = PlanarArray(num_rows=cfg.tx_rows, num_cols=cfg.tx_cols,
                                  vertical_spacing=cfg.tx_spacing_wl,
                                  horizontal_spacing=cfg.tx_spacing_wl,
                                  pattern=cfg.tx_pattern, polarization=cfg.tx_polarization)
        sc.rx_array = PlanarArray(num_rows=cfg.rx_rows, num_cols=cfg.rx_cols,
                                  vertical_spacing=cfg.rx_spacing_wl,
                                  horizontal_spacing=cfg.rx_spacing_wl,
                                  pattern=cfg.rx_pattern, polarization=cfg.rx_polarization)
        if scatter_coeff > 0:
            # 墙面/家具 scattering_coefficient（v3 物理升级 = 0.4；ITU 默认 0 无漫散射）
            from .har_rt import set_scatter_coefficient
            set_scatter_coefficient(sc, scatter_coeff)
        sc.add(Transmitter(name='tx', position=mi.Point3f(float(ap['x']), float(ap['y']),
                                                          float(ap['z'])),
                           orientation=mi.Point3f(0.0, 0.0, 0.0)))
        for i in range(len(rx_xyz)):
            sc.add(Receiver(name=f'ue{i}',
                            position=mi.Point3f(float(rx_xyz[i, 0]), float(rx_xyz[i, 1]),
                                                float(rx_xyz[i, 2])),
                            orientation=mi.Point3f(0.0, 0.0, 0.0)))
        return sc

    def _solve(sc, n_rx):
        paths = solver(sc, max_depth=cfg.max_depth,
                       samples_per_src=cfg.samples_per_src,
                       synthetic_array=cfg.synthetic_array, los=cfg.los,
                       specular_reflection=cfg.specular_reflection,
                       diffuse_reflection=cfg.diffuse_reflection,
                       refraction=cfg.refraction, diffraction=cfg.diffraction,
                       seed=seed)
        a, tau = paths.cir(normalize_delays=False, out_type='numpy')
        a = np.asarray(a)
        if a.ndim == 6:                                        # [rx,ant,tx,ant,P,1]
            a = a[..., 0]
        tau = np.asarray(tau)
        a_flat = a.ravel()
        tau_flat = tau.ravel()
        # 布局归一（同 har_rt._cir_to_csi：size + tau 一致性消歧）——
        # 4 元 ULA 实测 a (n_rx,n_ant,1,1,P)、tau (n_rx,1,P)
        cands = []
        if a_flat.size % (n_rx * n_ant) == 0:
            cands.append((n_rx, n_ant, a_flat.size // (n_rx * n_ant)))
        if a_flat.size % n_rx == 0:
            cands.append((n_rx, 1, a_flat.size // n_rx))
        chosen = None
        for shp in cands:
            n_el = shp[0] * shp[1] * shp[2]
            if tau_flat.size in (n_el, shp[0] * shp[2] * shp[1], shp[0] * shp[2]):
                chosen = shp
                break
        if chosen is None:
            chosen = cands[-1]
        coef = a_flat.reshape(chosen).astype(np.complex64)      # (n_rx, na, P)
        if tau_flat.size == chosen[0] * chosen[1] * chosen[2]:
            tau_a = tau_flat.reshape(chosen).astype(np.float64)  # 逐天线 tau
        else:                                                    # 阵列级 tau (n_rx,P)
            tau_rx = tau_flat.reshape(chosen[0], chosen[2]).astype(np.float64)
            tau_a = np.broadcast_to(tau_rx[:, None, :], chosen).copy()
        return coef, tau_a

    def _truncate(coef, tau):
        "跨天线总能量序截断/补零到 N_PATH_SLOTS；保留天线维与 tau 对齐。"
        # coef (N, A, P) / tau (N, A, P) → coef (N, A, 26), tau (N, A, 26), valid (N, 26)
        v = (tau > 0.0).any(axis=1)                             # (N, P)
        energy = (np.abs(coef) ** 2).sum(axis=1)                # (N, P) 跨天线总能量
        key = np.where(v, energy, -np.inf)
        k = min(coef.shape[2], N_PATH_SLOTS)
        order = np.argsort(-key, axis=1, kind='stable')[:, :k]
        coef = np.take_along_axis(coef, order[:, None, :], axis=2)
        tau = np.take_along_axis(tau, order[:, None, :], axis=2)
        v = np.take_along_axis(v, order, axis=1)
        if k < N_PATH_SLOTS:                       # 路径数不足 26 -> 右侧补零槽
            pad = N_PATH_SLOTS - k
            coef = np.concatenate([
                coef, np.zeros((coef.shape[0], coef.shape[1], pad), dtype=coef.dtype)],
                axis=2)
            tau = np.concatenate([
                tau, np.zeros((tau.shape[0], tau.shape[1], pad), dtype=tau.dtype)],
                axis=2)
            v = np.concatenate([v, np.zeros((v.shape[0], pad), dtype=v.dtype)], axis=1)
        return coef, tau, v

    # ---- solve A：无人体；T 个快照位置分块 batched solve。候选路径张量显存
    #      ∝ rx数 × samples_per_src（480 全批量 @1e6 远超 24GB 卡——实测 jit_malloc
    #      8GiB 单块失败），按 rt_rx_chunk 分块。specular-only 时 deterministic+seed
    #      的候选射线只由 src 决定、分块不改变逐 RX 结果；开启 diffuse_reflection
    #      后漫散射采样按源数分配，逐块需固定 rt_rx_chunk（v3：60 = 480/8 均等块）
    #      以保证全轨迹口径一致。
    scene_xml_path = os.path.join(scene_dir, 'scene.xml')
    rx_chunk = max(1, int(getattr(cfg, 'rt_rx_chunk', 64)))
    coef_c, tau_c, valid_c = [], [], []
    for s0 in range(0, T, rx_chunk):
        sl = ue_xyz[s0:s0 + rx_chunk]
        c, t_ = _solve(_new_scene(scene_xml_path, sl), len(sl))
        c, t_, v = _truncate(c, t_)        # 逐 chunk 截断到 N_PATH_SLOTS（逐行独立操作，
        coef_c.append(c)                   # 与全批量截断逐位等价；且对齐各 chunk 的 P 维）
        tau_c.append(t_)
        valid_c.append(v)
    coef = np.concatenate(coef_c, axis=0)
    tau = np.concatenate(tau_c, axis=0)
    valid = np.concatenate(valid_c, axis=0)
    P = N_PATH_SLOTS
    d_3d = np.linalg.norm(ue_xyz - tx_xyz[None, :], axis=1)
    # ---- LOS 判定（2026-11-28 重定义：几何视线，替代旧 min-tau≈d/c 2ns 容差——后者会把
    #      穿墙折射路径误标为 LOS（墙附加时延 ~0.4ns < 2ns；pilot 实测 37% 标称 LOS 被墙挡）。
    #      视线 z ∈ [ue_z, tx_z]：家具(≤0.9m)/门楣(≥2.1m)的 z 区间天然不重叠，只有贯通全高
    #      的 divider/partition/cylinder 参与；人体遮挡用 human_cylinders 圆柱精确相交）
    tx3 = (float(tx_xyz[0]), float(tx_xyz[1]), float(tx_xyz[2]))
    los_without_human = np.array([not _sight_blocked(tx3, tuple(ue), meta['items'])
                                  for ue in ue_xyz])
    t_A = time.perf_counter()

    # ---- 人体遮挡（用户决策保留 + config 开关；mode = 逐快照 in-scene solve，
    #      人体 mesh 经 XML transform 注入——sionna-rt 2.2 不暴露路径折点坐标，
    #      场景内遮挡是唯一物理精确的实现）
    human_rows = np.zeros((T, 3), dtype=np.float64)
    blocked = np.zeros(T, dtype=bool)
    los = los_without_human.copy()
    human_xml = None
    if cfg.human_occluder:
        from .human_occluder import (human_center, human_mesh, write_human_ply,
                                     human_to_world_matrix)
        hc0 = human_center(ue_xyz[0, :2], float(yaw_t[0]), cfg.human_offset_m)
        v, f = human_mesh(0.0, 0.0, 0.0, cfg.human_profile)    # 局部系（脚底原点，yaw=0）
        human_ply = os.path.join(scene_dir, 'human.ply')
        write_human_ply(human_ply, v, f)
        base_xml = open(os.path.join(scene_dir, 'scene.xml')).read()
        human_block = (
            '\t<shape type="ply" id="human_occluder">\n'
            '\t\t<string name="filename" value="{ply}"/>\n'
            '\t\t<boolean name="face_normals" value="true"/>\n'
            '\t\t<transform name="to_world"><matrix value="{mat}"/></transform>\n'
            '\t\t<bsdf type="itu-radio-material" id="mat-itu_{mat_name}_human">\n'
            '\t\t\t<string name="type" value="{mat_name}"/>\n'
            '\t\t\t<float name="thickness" value="0.1"/>\n'
            '\t\t</bsdf>\n'
            '\t</shape>\n')
        coef_h = np.zeros_like(coef)
        tau_h = np.zeros_like(tau)
        valid_h = np.zeros_like(valid)
        for i in range(T):
            hc = human_center(ue_xyz[i, :2], float(yaw_t[i]), cfg.human_offset_m)
            human_rows[i] = [hc[0], hc[1], cfg.human_height_m / 2.0]
            mat = human_to_world_matrix(hc[0], hc[1], float(yaw_t[i]))
            mat_str = ' '.join(f'{v:.6f}' for v in mat.reshape(-1))
            xml_i = base_xml.replace(
                '</scene>',
                human_block.format(ply=human_ply, mat=mat_str,
                                   mat_name=cfg.human_material) + '</scene>')
            xml_path = os.path.join(scene_dir, f'_scene_snap{i}.xml')
            with open(xml_path, 'w') as f:
                f.write(xml_i)
            sc_i = _new_scene(xml_path, ue_xyz[i:i + 1])
            c_i, t_i = _solve(sc_i, 1)
            coef_h[i:i + 1], tau_h[i:i + 1], valid_h[i:i + 1] = _truncate(c_i, t_i)
            os.remove(xml_path)
        coef, tau, valid = coef_h, tau_h, valid_h
        los = los_without_human.copy()
        for i in range(T):
            if not los[i]:
                continue
            if _human_blocks_sight(tx3, tuple(ue_xyz[i]),
                                   (float(human_rows[i, 0]), float(human_rows[i, 1])),
                                   float(yaw_t[i]), cfg.human_profile,
                                   float(getattr(cfg, 'human_sight_core_frac', 0.5))):
                los[i] = False
        blocked = los_without_human & ~los
        human_xml = 'per-snapshot in-scene solve'
    prune_s = time.perf_counter() - t_A

    # ---- CSI 频域合成（剪枝后系数——cir<->csi 严格互推）
    def synth_csi(freqs_):
        "矢量合成：coef (T,A,P) × exp(-2jπ f τ) → (T,A,F) complex128。"
        if n_ant > 1 and np.array_equal(tau, np.broadcast_to(tau[:, :1, :], tau.shape)):
            # 阵列级 tau（synthetic_array 实测共享）→ 共享相位场，省 4× 内存
            ph = np.exp(-2j * np.pi * freqs_[None, None, :] * tau[:, 0, :, None])
            return np.einsum('tap,tpf->taf', coef, ph)
        ph = np.exp(-2j * np.pi * tau[:, :, :, None] * freqs_[None, None, None, :])
        return np.einsum('tap,tapf->taf', coef, ph)

    noise_rng = np.random.RandomState(seed + 5)
    rx_array = {'num_rows': int(cfg.rx_rows), 'num_cols': int(cfg.rx_cols),
                'spacing_wl': float(cfg.rx_spacing_wl),
                'synthetic_array': bool(cfg.synthetic_array)}

    def csi_product(ideal, preset_name, freqs_, df):
        offsets = freqs_ - cfg.fc_hz
        mean_power = float((np.abs(ideal) ** 2).mean())
        tiers = list(cfg.snr_tiers_db)
        nv = np.array([mean_power * 10.0 ** (-s / 10.0) for s in tiers])
        est = np.stack([ideal + np.sqrt(nv[t] / 2.0) * (
            noise_rng.standard_normal(ideal.shape) + 1j * noise_rng.standard_normal(
                ideal.shape)) for t in range(len(tiers))]).astype(np.complex64)
        nmse = 10.0 * np.log10(np.maximum(nv, 1e-30) / max(mean_power, 1e-30))
        pilots = np.ones(cfg.n_subcarriers, dtype=np.complex64)
        md = _json.dumps({
            'bandwidth_preset': preset_name, 'fc_hz': cfg.fc_hz,
            'n_subcarriers': cfg.n_subcarriers, 'delta_f_hz': float(df),
            'frequency_hz': float(cfg.fc_hz),
            'bandwidth': {'preset': preset_name,
                          'n_subcarriers': int(cfg.n_subcarriers),
                          'delta_f_hz': float(df)},
            'rx_array': rx_array,
            'channel_version': channel_version,
            'human_blockage': None,
            'csi_definition': 'ideal = sum_p coef*exp(-2j pi f tau) over valid paths; '
                              'estimated = ideal + AWGN(tier); pilot-LS at unit pilots',
            'scene_id': int(meta['scene_id'])})
        # n_ant=1 保持旧形 (T,F)/(4,T,F)；多天线 (T,A,F)/(4,T,A,F)
        ideal_out = ideal[:, 0, :] if n_ant == 1 else ideal
        est_out = est[:, :, 0, :] if n_ant == 1 else est
        return {
            'ideal_csi': ideal_out, 'estimated_csi': est_out,
            'valid_snapshot': (valid.any(axis=1)),
            'subcarrier_offsets_hz': offsets.astype(np.float64),
            'subcarrier_hz': freqs_.astype(np.float64),
            'pilot_symbols': pilots,
            'noise_variance': nv.astype(np.float32),
            'target_snr_db': np.asarray(tiers, dtype=np.int64),
            'frame_snr_db': (-nmse).astype(np.float32),
            'nmse_db': nmse.astype(np.float32),
            'metadata_json': md,
        }, nv

    ideal_main = synth_csi(freqs).astype(np.complex64)
    print(f'  synth: ideal {ideal_main.shape} c64')
    csi_main, _ = csi_product(ideal_main, preset_main, freqs, df_main)
    np.savez_compressed(os.path.join(radio_dir, 'csi.npz'), **csi_main)
    if preset_other is not None:
        other_freqs = _band_freqs(cfg.n_subcarriers, df_other, cfg.fc_hz)
        ideal_other = synth_csi(other_freqs).astype(np.complex64)
        csi_other, _ = csi_product(ideal_other, preset_other, other_freqs, df_other)
        np.savez_compressed(os.path.join(radio_dir, f'csi_{preset_other}.npz'),
                            **csi_other)

    # ---- 多普勒：sionna-rt 2.2 不暴露路径折点坐标（interactions 只给物体索引），
    #      到达向不可得；cir.npz 不落盘（用户决策 2026-11-27：数据集不含 cir——
    #      系数/时延仅在内存中用于 CSI 频域合成与统计，逐快照信道元数据在
    #      link_summary.csv：los/num_paths/first_path_delay_ns/sum_path_gain_db/
    #      human 位姿/UE 坐标）。run.json 如实注明。

    # ---- 逐快照标量（向量化；link_summary 与 sidecar 共用）
    n_paths_v = valid.sum(axis=1).astype(np.int64)
    tau_valid = np.where(valid[:, None, :], tau, np.inf)        # (T, A, P)
    tau_min_v = tau_valid.min(axis=(1, 2))
    tau_min_v = np.where(np.isfinite(tau_min_v), tau_min_v, 0.0)
    p_ant = (np.abs(coef) ** 2).sum(axis=2)                     # (T, A) 逐天线路径能量
    gain_lin = p_ant.mean(axis=1)                               # 天线平均（旧口径兼容）
    gain_db_v = np.where(n_paths_v > 0,
                         10.0 * np.log10(np.maximum(gain_lin, 1e-30)), -300.0)

    # ---- link_summary.csv（10rooms 同列）
    with open(os.path.join(radio_dir, 'link_summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['imu_sample_index', 'sensor_time_s', 'capture_time_s', 'ue_x_m',
                    'ue_y_m', 'ue_z_m', 'los', 'num_paths', 'distance_over_c_ns',
                    'first_path_delay_ns', 'sum_path_gain_db', 'human_x_m', 'human_y_m',
                    'human_z_m', 'human_yaw_rad', 'los_without_human',
                    'los_blocked_by_human'])
        for i in range(T):
            w.writerow([i, capture_t[i] + cfg.sensor_time_offset_s, capture_t[i],
                        f'{ue_xyz[i, 0]:.6f}', f'{ue_xyz[i, 1]:.6f}', f'{ue_xyz[i, 2]:.6f}',
                        int(los[i]), int(n_paths_v[i]), f'{d_3d[i] / C_M_S * 1e9:.6f}',
                        f'{tau_min_v[i] * 1e9:.6f}', f'{gain_db_v[i]:.6f}',
                        f'{human_rows[i, 0]:.6f}', f'{human_rows[i, 1]:.6f}',
                        f'{human_rows[i, 2]:.6f}', f'{yaw_t[i]:.6f}',
                        int(los_without_human[i]), int(blocked[i])])

    # ---- run.json（镜像 10rooms 键 + 本库新增）
    with open(os.path.join(radio_dir, 'run.json'), 'w') as f:
        _json.dump({
            'median_snapshot_rate_hz': cfg.snapshot_rate_hz,
            'max_snapshot_gap_s': float(np.diff(capture_t).max()) if T > 1 else 0.0,
            'sionna_rt_version': _sionna_version(),
            'scene_xml': os.path.abspath(os.path.join(scene_dir, 'scene.xml')),
            'trajectory': {'source': 'analytic', 'type': traj['type'],
                           'speed_nominal_m_s': cfg.traj_speed_m_s},
            'tx_xyz_m': [float(v) for v in tx_xyz],
            'frequency_hz': cfg.fc_hz,
            'samples_per_src': cfg.samples_per_src,
            'seed': int(seed),
            'max_reflections': cfg.max_depth,
            'path_gain_db_definition':
                ('10 log10(mean over RX antennas of sum of squared path coefficient '
                 'magnitudes)' if n_ant > 1 else
                 '10 log10(sum of squared path coefficient magnitudes)'),
            'timing': 'Independent quasi-static RT snapshots at trajectory sample times',
            'los_snapshots': int(los.sum()),
            'snapshots_with_paths': int(valid.any(axis=1).sum()),
            'snapshots': int(T),
            'bandwidth': ({'preset': preset_main, 'n_subcarriers': cfg.n_subcarriers,
                           'delta_f_hz': float(df_main)}
                          | ({'also_written': preset_other} if preset_other else {})),
            'rx_array': rx_array,
            'tx_array': {'num_rows': int(cfg.tx_rows), 'num_cols': int(cfg.tx_cols),
                         'spacing_wl': float(cfg.tx_spacing_wl)},
            'channel_version': channel_version,
            'diffuse_reflection': bool(cfg.diffuse_reflection),
            'scattering_coefficient': scatter_coeff if scatter_coeff > 0 else None,
            'human_blockage': None if not cfg.human_occluder else {
                'model': 'Rigid upright pedestrian profile (8-segment, 10rooms-same), '
                         'in-scene absorber mesh, per-snapshot solve, yaw follows '
                         'trajectory tangent',
                'height_m': cfg.human_height_m,
                'offset_m': cfg.human_offset_m,
                'material_approx': cfg.human_material,
                'implementation': human_xml,
                'blocked_snapshots': int(blocked.sum())},
            'path_doppler_note': 'not computed (sionna-rt 2.2 does not expose per-path '
                                 'interaction coordinates; arrival-direction Doppler '
                                 'not computable); cir not exported (dataset decision '
                                 '2026-11-27: per-snapshot channel metadata lives in '
                                 'link_summary.csv)',
        }, f, indent=2)

    # ---- sidecar_pc.npz（P1/P2 物理辅助目标；只取前 90% 快照——train 块纪律）
    n_train = int(round(T * 0.9))
    n_bands = cfg.n_subcarriers // 32                     # 256/32 = 8 频带（=CSI patch_t）
    p1 = np.abs(ideal_main[:n_train]).reshape(
        n_train, n_ant, n_bands, 32).mean(axis=(0, 3))
    p1 = p1.astype(np.float32)                            # (n_ant, 8)；SISO=(1,8) 旧形
    n_paths_tr = n_paths_v[:n_train].astype(np.float32)
    first_tr = (tau_min_v[:n_train] * 1e9).astype(np.float32)
    gain_tr = gain_db_v[:n_train].astype(np.float32)
    p2 = np.array([n_paths_tr.mean(), float(np.median(first_tr)), gain_tr.mean()],
                  dtype=np.float32)                       # (3,)
    np.savez_compressed(os.path.join(os.path.dirname(radio_dir), 'sidecar_pc.npz'),
                        p1_stats=p1, p2_stats=p2, n_snapshots_train=n_train,
                        bandwidth_preset=preset_main)

    t_end = time.perf_counter()
    solve_s = t_A - t0
    post_s = t_end - t_A
    timing = {'scenario': scenario, 'mode': 'rooms10',
              'solve_s': round(solve_s, 2), 'cfr_s': round(post_s, 2),
              'prune_s': round(prune_s, 2), 'n_ue': T, 'n_ap': 1,
              'human': bool(cfg.human_occluder)}
    print(f'{scenario}: solveA {solve_s:.1f}s + human/post {post_s:.1f}s '
          f'-> csi (T={T}, A={n_ant}, P={P}, cir 不落盘); LOS {int(los.sum())}/{T}, '
          f'human-blocked {int(blocked.sum())}')
    return timing


def _seg_poly_t(p0, p1, poly):
    """2D 线段 [p0,p1] 与凸多边形（footprint，顶点绕序一致）的重叠参数区间 (t0, t1)。

    逐边做半平面裁剪（法向统一指向多边形内部，以质心定向，不依赖绕序方向）；
    线段整体在多边形内返回 (0,1)。无交返回 None。"""
    poly = np.asarray(poly, dtype=np.float64)
    c = poly.mean(axis=0)
    p0 = np.asarray(p0, dtype=np.float64)[:2]
    p1 = np.asarray(p1, dtype=np.float64)[:2]
    d = p1 - p0
    t0, t1 = 0.0, 1.0
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        nrm = np.array([b[1] - a[1], a[0] - b[0]])       # 边的任一侧法向
        if float(nrm @ (c - a)) < 0.0:                    # 统一指向内部
            nrm = -nrm
        nd = float(nrm @ d)
        nf = float(nrm @ (p0 - a))
        if abs(nd) < 1e-12:
            if nf < 0.0:
                return None
            continue
        t = -nf / nd
        if nd > 0.0:                                      # f(t)=nf+t·nd 单调增：约束下界
            t0 = max(t0, t)
        else:                                             # 单调减：约束上界
            t1 = min(t1, t)
        if t0 > t1:
            return None
    return t0, t1


def _sight_blocked(tx3, ue3, items):
    """TX->UE 视线是否被场景静态障碍遮挡（精确 2D 线段-凸多边形相交 + z 区间重叠）。

    视线 z 从 tx3[2]（2.12m）降到 ue3[2]（1.25m）：家具（≤0.9m）与门楣（≥2.1m）的
    z 区间天然与视线不重叠，只有贯通全高的 divider/partition/cylinder 参与。"""
    for it in items:
        zr = it.get('z_range')
        if zr is None or zr[0] >= max(tx3[2], ue3[2]) or zr[1] <= min(tx3[2], ue3[2]):
            continue                                      # z 区间与视线不相交
        tt = _seg_poly_t(tx3, ue3, it['footprint'])
        if tt is None:
            continue
        z0 = tx3[2] + (ue3[2] - tx3[2]) * tt[0]
        z1 = tx3[2] + (ue3[2] - tx3[2]) * tt[1]
        if min(z0, z1) <= zr[1] and max(z0, z1) >= zr[0]:
            return True
    return False


def _human_blocks_sight(tx3, ue3, hc_xy, yaw, profile, core_frac=0.5):
    """人体躯干是否实质性遮挡 TX->UE 视线（"躯干轴心穿越"判据）。

    10rooms 口径下 UE 本体在人体轮廓内（旁偏 0.14m < 肩宽半径 ~0.21m），"线段触及
    人体"会误判所有视线——以视线段到人体轴心 (hc_xy) 的 2D 最近距离是否穿过躯干
    核心区分：从设备外侧贴身到达（距轴 ~0.14m，未穿透）不算遮挡；穿透躯干主体
    （距轴 ≲ 前后深度/2）才算（吸收体语义下直射径被身体吃掉）。核心半径取各段
    min(横向, 前后) 半径的 core_frac 倍；z 上要求视线与该轮廓带高度重叠。"""
    p0 = np.asarray(tx3[:2], dtype=np.float64)
    p1 = np.asarray(ue3[:2], dtype=np.float64)
    d = p1 - p0
    L2 = float(d @ d)
    z_lo_sight, z_hi_sight = min(tx3[2], ue3[2]), max(tx3[2], ue3[2])
    c = np.asarray(hc_xy, dtype=np.float64)
    for k in range(len(profile) - 1):
        z_lo, lat0, dep0 = profile[k]
        z_hi = profile[k + 1][0]
        lat1, dep1 = profile[k + 1][1], profile[k + 1][2]
        if z_hi <= z_lo_sight or z_lo >= z_hi_sight:
            continue                                      # 高度带与视线不重叠
        core = core_frac * min(lat0, lat1, dep0, dep1)
        if L2 < 1e-12:
            dist = float(np.linalg.norm(p0 - c))
        else:
            f = p0 - c
            t = float(np.clip(-(d @ f) / L2, 0.0, 1.0))
            dist = float(np.linalg.norm(f + t * d))
        if dist <= core:
            return True
    return False


def _sionna_version():
    try:
        import sionna.rt
        return str(getattr(sionna.rt, '__version__', 'unknown'))
    except Exception:
        return 'unknown'


if __name__ == '__main__':
    import argparse
    import mitsuba as mi
    from .config import load_config, out_dirs
    ap = argparse.ArgumentParser('单场景射追（sanity 用；layout 由 config 决定）')
    ap.add_argument('--scene-dir', required=True)
    ap.add_argument('--config', default=None)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    import sionna.rt                                     # 先触发后端选择（否则 variant=None）
    print(f'mitsuba variant: {mi.variant()}')            # 期望 cuda_ad_mono_polarized（生成机）
    cfg = load_config(args.config)
    dirs_map = out_dirs(cfg)
    if cfg.layout == 'rooms10':
        os.makedirs(dirs_map['dataset'], exist_ok=True)
        t = trace_scene_rooms10(args.scene_dir, dirs_map['dataset'], cfg, args.overwrite)
    else:
        os.makedirs(dirs_map['cache'], exist_ok=True)
        _, t = trace_scene(args.scene_dir, dirs_map, cfg, args.overwrite)
    if t:
        append_timing(dirs_map, t)

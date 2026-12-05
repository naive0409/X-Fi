"""har_bake：Isaac 人物资产 × 动作片段 -> 100Hz 逐帧世界系人体网格（HAR 语料）。

离线蒙皮烘焙（usd-core，无 Kit/GUI），求值路径已在 gate 1b 全套验证
（Blender 目检 + 生物学数值判据）：
  旋转 = USD 官方 AnimQuery 局部矩阵（手工四元数公式与 Gf 内部约定互为
         转置/逆，曾致肩楔/手爪/膝断——勿改回手工公式）
  平移 = 片段直读（名称匹配；官方查询的平移路由在本构建不可靠）
  配对 = mesh 的 jointOrder（跳过骨架根关节的 80 项顺序）映射回骨架序
         （官方 ComputeJointInfluences 的重映射在本构建静默失效）
  坐标 = 片段/骨架同为 Y-up（biped/HML），蒙皮后顶点级 Y->Z 转换
资产 rel 中的悬空动画源目标必须 SetTargets 清除，否则官方求值失效。

用法:
  python -m sionna_gen.har_bake --character biped --clip-key walk \\
      --out sionna_har_dataset/bake/<seq> [--fps-out 100] [--n-max 320]
  python -m sionna_gen.har_bake --list          # 列出角色与片段
"""
import argparse
import glob
import json
import os

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdSkel, Vt

ASSET_ROOT = '/home/wr/isaacsim_assets/Assets/Isaac/6.2/Isaac/People'

# 片段 Y-up，角色骨架亦 Y-up 存储（stage 元数据 upAxis=Z 不反映内容）——
# 蒙皮输出统一转 Z-up 交付
UP_Y2Z = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
                  dtype=np.float64)
FPS_OUT = 100.0

# 活动类 -> 片段（gate 1a 审计后的选型；键 = 语料 activity 标签）
CLIP_GROUPS = {
    'walk': ['Animations/stand_walk_loop_in_place.skelanim.usd',
             'Animations/stand_walk_loop.skelanim.usd',
             'MotionLibrary/BuiltinActions/MoveWalk/WalkForward.usd'],
    'walk_slow': ['MotionLibrary/BuiltinActions/MoveWalkSlow/WalkSlowForward.usd',
                  'MotionLibrary/BuiltinActions/MoveWalkSlow/WalkSlowRandom.usd'],
    'jog': ['MotionLibrary/BuiltinActions/MoveJog/JogForward.usd',
            'MotionLibrary/BuiltinActions/MoveJog/JogRandom.usd'],
    'stand_idle': ['Animations/stand_idle_loop.skelanim.usd',
                   'MotionLibrary/BuiltinActions/Idle/Idle.usd'],
    'wave': ['Animations/stand_idle_wave_loop.skelanim.usd',
             'Animations/stand_idle_wave_loop_mirror.skelanim.usd'],
    'type_keyboard': ['Animations/type_keyboard.skelanim.usd'],
    'sit_down': ['MotionLibrary/BuiltinActions/Sit/SitAndStandChair.usd',
                 'MotionLibrary/BuiltinActions/Sit/SitAndStandStool.usd',
                 'MotionLibrary/BuiltinActions/Sit/SitAndStandGround.usd'],
    'stand_up': ['MotionLibrary/BuiltinActions/Sit/SitAndStandChair.usd',
                 'MotionLibrary/BuiltinActions/Sit/SitAndStandStool.usd',
                 'MotionLibrary/BuiltinActions/Sit/SitAndStandGround.usd'],
    'fall': ['MotionLibrary/BuiltinActions/Fall/FallForward.usd',
             'MotionLibrary/BuiltinActions/Fall/FallBackward.usd',
             'MotionLibrary/BuiltinActions/Fall/FallLeft.usd',
             'MotionLibrary/BuiltinActions/Fall/FallRight.usd'],
    'bend_pickup': ['MotionLibrary/BuiltinActions/PickupPlaceObject/'
                    'PickupPlaceObjectKneeHeightLeftHand.usd',
                    'MotionLibrary/BuiltinActions/PickupPlaceObject/'
                    'PickupPlaceObjectStomachHeightRightHand.usd',
                    'MotionLibrary/BuiltinActions/PickupPlaceObject/'
                    'PickupPlaceObjectChestHeightBothHands.usd'],
}


def asset_path(rel):
    return os.path.join(ASSET_ROOT, rel)


def list_characters():
    "RL 21 角色（filter.json 元数据）+ biped 演示素体。"
    chars = {}
    fj = os.path.join(ASSET_ROOT, 'Characters/filter.json')
    with open(fj) as f:
        meta = json.load(f)
    for gender, names in meta.items():
        if gender in ('medical', 'police', 'construction', 'business'):
            continue                          # 职业键是性别键的子集，跳过
        for name in names:
            # 布局探测：name/name.usd 直配；original_* 目录内 usd 为剥离前缀文件名
            bare = name.split('original_', 1)[-1]
            cands = [os.path.join(ASSET_ROOT, 'Characters', name, name + '.usd'),
                     os.path.join(ASSET_ROOT, 'Characters', 'original_' + bare,
                                  bare + '.usd')]
            usd = next((c for c in cands if os.path.exists(c)), None)
            if usd:
                chars[name] = {'usd': usd, 'gender': gender, 'rig': 'RL'}
    bp = os.path.join(ASSET_ROOT, 'Characters/biped_demo/biped_demo_meters.usd')
    chars['biped_demo'] = {'usd': bp, 'gender': None, 'rig': 'clip-native'}
    return chars


def list_clips():
    "活动类 -> 可用片段绝对路径字典。"
    out = {}
    for k, rels in CLIP_GROUPS.items():
        out[k] = [asset_path(r) for r in rels]
    return out


# ---------------------------------------------------------------- 底层工具
def gf_np(m):
    return np.array([[m[i][j] for j in range(4)] for i in range(4)],
                    dtype=np.float64)


def _quat_np_to_mat(q):
    "VtQuatf numpy 视图 (x,y,z,w)——实部在最后（gate 1b 膝盖生物学测试验证）。"
    w, x, y, z = float(q[3]), float(q[0]), float(q[1]), float(q[2])
    n = max(np.sqrt(w*w + x*x + y*y + z*z), 1e-12)
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 0],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), 0],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y), 0],
                     [0, 0, 0, 1]], dtype=np.float64)


def write_ply(path, verts, faces):
    "binary PLY（mitsuba 解析 ASCII 比 binary 慢 ~10x——探针2 实测）。"
    header = ('ply\nformat binary_little_endian 1.0\nelement vertex %d\n'
              'property float x\nproperty float y\nproperty float z\n'
              'element face %d\nproperty list uchar int vertex_indices\n'
              'end_header\n' % (len(verts), len(faces))).encode('ascii')
    v = np.ascontiguousarray(verts, dtype='<f4')
    fc = np.ascontiguousarray(faces, dtype='<i4')
    # face 块 = 1 字节计数 + 3×int32（uint8/int32 hstack 会提升到 int64，勿用）
    blk = np.empty((len(fc), 13), dtype=np.uint8)
    blk[:, 0] = 3
    blk[:, 1:] = fc.view(np.uint8).reshape(len(fc), 12)
    with open(path, 'wb') as f:
        f.write(header)
        f.write(v.tobytes())
        f.write(blk.tobytes())


def clip_stage_info(clip_path):
    "片段 fps/时长/关节（时间码保持原值，秒 = code / tps）。"
    st = Usd.Stage.Open(clip_path, Usd.Stage.LoadNone)
    tps = float(st.GetTimeCodesPerSecond())
    anim = UsdSkel.Animation(next(p for p in st.Traverse()
                                  if p.IsA(UsdSkel.Animation)))
    joints = list(anim.GetJointsAttr().Get())
    tr = anim.GetTranslationsAttr()
    codes = tr.GetTimeSamples()
    return dict(tps=tps, joints=joints, code_lo=min(codes), code_hi=max(codes),
                duration_s=(max(codes) - min(codes)) / tps)


def scan_pelvis_curve(char_usd, clip_path, rate=20.0):
    """全片段骨盆高度曲线（手工片段直读——官方求值 mapper 在本构建不可靠）。
    返回 (times_s, pelvis_y_cm)。"""
    info = clip_stage_info(clip_path)
    st_c = Usd.Stage.Open(clip_path, Usd.Stage.LoadNone)
    ca = UsdSkel.Animation(next(p for p in st_c.Traverse()
                                if p.IsA(UsdSkel.Animation)))
    cj = list(ca.GetJointsAttr().Get())
    tr_attr = ca.GetTranslationsAttr()
    ro_attr = ca.GetRotationsAttr()
    tps = float(st_c.GetTimeCodesPerSecond())
    pel_k = next(k for k, j in enumerate(cj)
                 if j.rsplit('/', 1)[-1] == 'Pelvis')
    n = max(8, int(info['duration_s'] * rate))
    times, ys = [], []
    codes = sorted(ca.GetTranslationsAttr().GetTimeSamples())
    lo, hi = codes[0], codes[-1]
    for code in np.linspace(lo, hi, n):
        tr = np.asarray(tr_attr.Get(float(code)))[pel_k]
        # 片段 tr 单位可能是 cm——直接用原始值（高度趋势与单位无关）
        times.append(float(code) / tps)
        ys.append(float(tr[1]))                         # Y-up 高度分量
    return times, ys


def transition_window(char_usd, clip_path, kind, clip_stage_info_fn=None):
    """转移类窗口分割（髋高曲线）：sit_down = 下降段终点前 2.5s；
    stand_up = 最低点后 0.3s 起 3s。返回 (t0, t1) 秒。"""
    times, ys = scan_pelvis_curve(char_usd, clip_path)
    ys = np.asarray(ys)
    dur = times[-1]
    t_min = times[int(np.argmin(ys))]
    if kind == 'sit_down':
        t0, t1 = t_min - 2.5, t_min + 0.5
        if t0 < 0.0:
            t0, t1 = 0.0, min(dur, 3.0)
    else:                                               # stand_up
        t0, t1 = t_min + 0.3, t_min + 3.3
        if t1 > dur:
            t1 = dur
            t0 = max(0.0, dur - 3.0)
    t0 = max(0.0, min(t0, dur - 0.5))
    t1 = max(t0 + 0.5, min(t1, dur))
    return (round(t0, 3), round(t1, 3))


# ---------------------------------------------------------------- 烘焙主流程
N_BODY_POINTS = 40               # 信道模型的人体表面散射点数（固定顶点子集）


def bake_sequence(char_usd, clip_path, out_dir, fps_out=FPS_OUT, n_max=320,
                  window=None, place_xy=(0.0, 0.0), place_yaw=0.0,
                  scale_xyz=(1.0, 1.0, 1.0), verbose=True,
                  path_wps=None, n_frames=None, pingpong=False, speed_f=1.0):
    """角色 × 片段 -> 逐帧 PLY + meta.json。返回 meta dict。

    window: (t0_s, t1_s) 片段内秒窗；None = 全长。
    place_xy/yaw: 固定站位（世界平移/朝向）。
    path_wps: (M,2) 世界系折线顶点——路径跟随模式（walk/jog 类）。逐帧骨盆
              位移沿折线弧长映射（步速保持片段原速），朝向跟随切向；折线
              走完后原地保持。与 place_xy/yaw 互斥。
    n_frames: 显式输出帧数（时间拉伸 = 窗口时长 ≠ 帧数/100）；None = 窗长×fps。
    pingpong: 往返映射（短片段填充长烘焙：wave/stand_idle/type）——内容时间
              = 输出时间 × speed_f 对窗口长度的三角波。
    speed_f: 时间拉伸系数（<1 慢放，>1 快放；前向模式由窗口长度体现）。
    scale_xyz: 身份缩放（逐身份体型差异——缩放参数化 biped 身份池；
               输出顶点与 pelvis 曲线按轴缩放，蒙皮数学不受影响）。"""
    from pxr import UsdSkel as _US  # noqa: F401  (确保 Skel 绑定已加载)

    info = clip_stage_info(clip_path)
    if window is None:
        t0_s, t1_s = 0.0, info['duration_s']
    else:
        t0_s, t1_s = window
    dur = t1_s - t0_s
    os.makedirs(out_dir, exist_ok=True)

    stage = Usd.Stage.Open(char_usd, Usd.Stage.LoadNone)
    skel_prim = next(p for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton))
    skel = UsdSkel.Skeleton(skel_prim)
    skel_joints = list(skel.GetJointsAttr().Get())
    idx_of = {j: i for i, j in enumerate(skel_joints)}
    parent_of = np.array([idx_of.get(j.rsplit('/', 1)[0], -1) if '/' in j else -1
                          for j in skel_joints])
    rest_attr = skel.GetRestTransformsAttr().Get()
    bind_attr = skel.GetBindTransformsAttr().Get()
    rest = np.asarray([gf_np(m).T
                       for m in (rest_attr if rest_attr is not None else bind_attr)])

    # 官方 AnimQuery 旋转求值（旋转约定以此为准——见模块 docstring）
    anim_prim = UsdSkel.Animation.Define(stage, '/anim_src')
    anim_prim.GetPrim().GetReferences().AddReference(clip_path)
    UsdSkel.BindingAPI(skel_prim).CreateAnimationSourceRel().SetTargets(['/anim_src'])
    roots = [p for p in stage.Traverse() if p.IsA(UsdSkel.Root)]
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(roots[0]), Usd.PrimDefaultPredicate)
    aq = cache.GetSkelQuery(skel).GetAnimQuery()

    def official_locals(code):
        r = aq.ComputeJointLocalTransforms(Usd.TimeCode(float(code)))
        return {j: gf_np(m).T for j, m in zip(skel_joints, r)}

    # 蒙皮：每 mesh 的 jointOrder 配对 + bind 逆 + LBS
    meshes = []
    for p in stage.Traverse():
        if not p.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(p)
        pts0 = np.asarray([(v[0], v[1], v[2]) for v in m.GetPointsAttr().Get()],
                          dtype=np.float64)
        idx = m.GetFaceVertexIndicesAttr().Get()
        cnt = m.GetFaceVertexCountsAttr().Get()
        tris, k = [], 0
        for c in cnt:
            for t in range(c - 2):
                tris.append((idx[k], idx[k + 1 + t], idx[k + 2 + t]))
            k += c
        msq = cache.GetSkinningQuery(p)
        I_r, W_r = msq.ComputeJointInfluences()
        I = np.asarray(I_r).reshape(-1, 8).astype(np.int64)
        Wt = np.asarray(W_r).reshape(-1, 8)
        Wt = Wt / np.maximum(Wt.sum(axis=1, keepdims=True), 1e-12)
        order = [str(x) for x in (msq.GetJointOrder() or [])]
        if order:
            I = np.array([[idx_of[order[c]] if c < len(order) else 0
                           for c in row] for row in I])
        meshes.append((p.GetName(), pts0, tris, I, Wt))
        if verbose:
            print(f'  mesh {p.GetName():30s} {len(pts0)} v {len(tris)} tris')

    # 骨架世界（角色 stage 空间）与 bind 世界（列约定）
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    skel_world = gf_np(xc.GetLocalToWorldTransform(skel_prim))
    bind_col = np.asarray([gf_np(m).T for m in bind_attr])
    bind_world_col = np.stack([skel_world @ bb for bb in bind_col])

    # 片段读取（attr 句柄需保持 stage 引用防 GC）
    cs = Usd.Stage.Open(clip_path, Usd.Stage.LoadNone)
    ca = UsdSkel.Animation(next(p for p in cs.Traverse()
                                if p.IsA(UsdSkel.Animation)))
    cj = list(ca.GetJointsAttr().Get())
    tps = float(cs.GetTimeCodesPerSecond())
    code_lo = min(ca.GetTranslationsAttr().GetTimeSamples())
    tr_attr = ca.GetTranslationsAttr()
    ro_attr = ca.GetRotationsAttr()
    ro_keep = dict(stage=cs, ca=ca)                  # 防 GC

    # 片段平移单位自检（HML 资产内混用单位：walk 系米、SitAndStand/Fall 系厘米）
    # 以骨盆平移中位幅值对照人体骨盆高度判定，cm 统一 ×0.01。
    # 全手工组合：本构建的官方 skel 求值（mapper）跨进程行为不稳定，弃用。
    pel_k = next((k for k, j in enumerate(cj)
                  if j.rsplit('/', 1)[-1] == 'Pelvis'), None)
    unit_scale = 1.0
    codes_probe = sorted(ca.GetTranslationsAttr().GetTimeSamples())
    if pel_k is not None and codes_probe:
        mags = [float(np.linalg.norm(np.asarray(
            ca.GetTranslationsAttr().Get(float(c)))[pel_k]))
            for c in codes_probe[::max(1, len(codes_probe) // 8)]]
        med = float(np.median(mags))
        if 40.0 < med < 400.0:
            unit_scale = 0.01
        elif med > 2.0:
            unit_scale = 0.01

    def compose(code):
        # 全手工：片段 attr 直读（可靠）+ (x,y,z,w) 四元数（膝盖生物学测试
        # 验证）+ biped 层级组合。
        tr = np.asarray(tr_attr.Get(float(code)))
        ro = np.asarray(ro_attr.Get(float(code)))
        W = np.zeros_like(rest)
        for k, j in enumerate(cj):
            i = idx_of.get(j, -1)
            if i < 0:
                continue
            M = _quat_np_to_mat(ro[k])
            M[:3, 3] = tr[k] * unit_scale
            p = parent_of[i]
            W[i] = (W[p] @ M) if p >= 0 else (skel_world @ M)
        return W

    def lbs(world):
        verts = []
        for name, pts0, tris, I, Wt in meshes:
            Binv = np.linalg.inv(bind_world_col)[I]
            X = world[I]
            A = X @ Binv
            T = np.einsum('vkij,vj->vki', A[..., :3, :3], pts0) + A[..., :3, 3]
            o = np.einsum('vk,vki->vi', Wt, T)
            verts.append(o)
        return np.concatenate(verts, axis=0)

    # 站位：固定模式 = 平移 + 绕 Z 朝向（世界追加）；路径模式 = 逐帧骨盆
    # 锚定折线弧长 + 切向朝向。两种模式输出均为世界系（RT 注入用恒等变换）。
    cy, sy = np.cos(place_yaw), np.sin(place_yaw)
    place = np.array([[cy, -sy, 0, place_xy[0]],
                      [sy, cy, 0, place_xy[1]],
                      [0, 0, 1, 0],
                      [0, 0, 0, 1]], dtype=np.float64)

    hip_i = next((i for i, j in enumerate(skel_joints) if j.endswith('Pelvis')),
                 0)
    n_out = (int(n_frames) if n_frames is not None
             else min(n_max, int(round(dur * fps_out))))
    if pingpong:
        # 往返映射：内容时间 = 输出时间×speed_f 对窗口的三角波
        span = max(t1_s - t0_s, 1e-6)
        per = 2.0 * span
        tt = (np.arange(n_out) / fps_out * speed_f) % per
        tt = np.where(tt <= span, tt, per - tt)
        tcs = np.clip(t0_s + tt, t0_s, t1_s) * info['tps']
    else:
        tcs = np.linspace(t0_s * info['tps'], t1_s * info['tps'], n_out,
                          endpoint=False)

    # 路径跟随预计算：骨盆父链逐帧位置（片段直读，仅链上关节，廉价）
    pel_loc = None
    Q = yaw_s = phi0 = None
    if path_wps is not None:
        chain = []
        i = hip_i
        while i >= 0:
            chain.append(i)
            i = int(parent_of[i])
        chain.reverse()                                  # root -> pelvis
        clip_k_of_skel = {}
        for k, j in enumerate(cj):
            i = idx_of.get(j, -1)
            if i >= 0 and i not in clip_k_of_skel:
                clip_k_of_skel[i] = k
        pel_yup = []
        for code in tcs:
            tr = np.asarray(tr_attr.Get(float(code)))
            ro = np.asarray(ro_attr.Get(float(code)))
            Wc = None
            for i in chain:
                k = clip_k_of_skel.get(i)
                if k is None:
                    break
                M = _quat_np_to_mat(ro[k])
                M[:3, 3] = tr[k] * unit_scale
                Wc = (skel_world @ M) if Wc is None else (Wc @ M)
            pel_yup.append((Wc if Wc is not None else skel_world)[:3, 3])
        pel_loc = np.asarray([(UP_Y2Z[:3, :3] @ p)[:2] for p in pel_yup])
        pel_loc = pel_loc * np.asarray(scale_xyz)[None, :2]
        # 骨盆弧长 -> 折线弧长映射（步速保持片段原速；走完原地保持）
        P = pel_loc
        s_loc = np.concatenate(
            [[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        wp = np.asarray(path_wps, dtype=np.float64)
        s_wp = np.concatenate(
            [[0.0], np.cumsum(np.linalg.norm(np.diff(wp, axis=0), axis=1))])
        targets = np.minimum(s_loc, s_wp[-1])
        Q = np.stack([np.interp(targets, s_wp, wp[:, 0]),
                      np.interp(targets, s_wp, wp[:, 1])], axis=1)
        dxy = np.diff(Q, axis=0)
        yaw_t = np.arctan2(dxy[:, 1], dxy[:, 0])
        yaw_t = np.concatenate([yaw_t, yaw_t[-1:]])
        # 切向角平滑（unwrap -> 滑动均值 -> wrap），折角不再一帧内瞬转
        yaw_u = np.unwrap(yaw_t)
        kk = 5
        pad = np.concatenate([np.full(kk, yaw_u[0]), yaw_u,
                              np.full(kk, yaw_u[-1])])
        yaw_s = np.convolve(pad, np.ones(2 * kk + 1) / (2 * kk + 1),
                            mode='same')[kk:-kk]
        D = P[-1] - P[0]
        # 片段固有前进方向 = 骨盆水平位移方向；原地片段假设面朝局部 +x
        phi0 = (float(np.arctan2(D[1], D[0]))
                if np.linalg.norm(D) > 0.3 else 0.0)

    # 人体表面散射点（信道模型输入）：固定顶点子集，逐帧随网格运动
    n_verts_total = sum(len(p) for _, p, _, _, _ in meshes)
    rng_bp = np.random.RandomState(20261205)
    bp_idx = rng_bp.choice(n_verts_total,
                           size=min(N_BODY_POINTS, n_verts_total),
                           replace=False)

    pelvis_z, bboxes, joint_trajectory, body_points = [], [], [], []
    for fi, code in enumerate(tcs):
        W = compose(code)
        Vr = lbs(W)                                       # 骨架空间（Y-up）
        V = (UP_Y2Z[:3, :3] @ Vr.T).T + UP_Y2Z[:3, 3]     # -> Z-up
        V = V * np.asarray(scale_xyz)                      # 身份缩放
        J = np.stack([(UP_Y2Z @ W[i])[:3, 3]
                      for i in range(len(skel_joints))])
        J = J * np.asarray(scale_xyz)
        if pel_loc is not None:
            d = yaw_s[fi] - phi0
            c, s = np.cos(d), np.sin(d)
            dvx, dvy = V[:, 0] - pel_loc[fi, 0], V[:, 1] - pel_loc[fi, 1]
            V[:, 0] = c * dvx - s * dvy + Q[fi, 0]
            V[:, 1] = s * dvx + c * dvy + Q[fi, 1]
            jx, jy = J[:, 0] - pel_loc[fi, 0], J[:, 1] - pel_loc[fi, 1]
            J[:, 0] = c * jx - s * jy + Q[fi, 0]
            J[:, 1] = s * jx + c * jy + Q[fi, 1]
        else:
            V = (place[:3, :3] @ V.T).T + place[:3, 3]    # -> 站位
            J = (place[:3, :3] @ J.T).T + place[:3, 3]
        off = 0
        faces_all = []
        for name, pts0, tris, I, Wt in meshes:
            faces_all.extend([(a + off, b + off, c + off) for a, b, c in tris])
            off += len(pts0)
        write_ply(os.path.join(out_dir, f'frame_{fi:04d}.ply'), V, faces_all)
        pelvis_z.append(round(float(J[hip_i, 2]), 4))
        joint_trajectory.append(J.astype(np.float32))
        body_points.append(V[bp_idx].astype(np.float32))
        bboxes.append({'min': V.min(axis=0).round(3).tolist(),
                       'max': V.max(axis=0).round(3).tolist()})
        if verbose and fi % 100 == 0:
            print(f'  frame {fi}/{n_out} z[{V[:,2].min():.2f},{V[:,2].max():.2f}]')

    meta = {'character': os.path.basename(char_usd), 'rig': 'clip-native',
            'clip': os.path.basename(clip_path),
            'clip_duration_s': round(info['duration_s'], 3),
            'window_s': [round(t0_s, 3), round(t1_s, 3)],
            'fps_out': fps_out, 'n_frames': int(n_out),
            'placement_mode': 'path' if pel_loc is not None else 'fixed',
            'scale_xyz': list(scale_xyz),
            'pelvis_z': pelvis_z, 'bbox': bboxes,
            'n_verts': int(n_verts_total),
            'n_tris': int(sum(len(t) for _, _, t, _, _ in meshes)),
            'joints_space': 'world_zup_scaled_placed'}
    if pel_loc is None:
        meta['place_xy'] = list(place_xy)
        meta['place_yaw'] = place_yaw
    else:
        meta['path_wps'] = np.asarray(path_wps).round(4).tolist()
        meta['intrinsic_yaw'] = round(phi0, 4)
        np.savez_compressed(os.path.join(out_dir, 'placement.npz'),
                            path_xy=Q.astype(np.float32),
                            path_yaw=yaw_s.astype(np.float32))
    np.save(os.path.join(out_dir, 'joint_trajectory.npy'),
            np.asarray(joint_trajectory, dtype=np.float32))
    np.save(os.path.join(out_dir, 'body_points.npy'),
            np.asarray(body_points, dtype=np.float32))
    meta['skel_joints'] = skel_joints
    meta['body_point_indices'] = bp_idx.tolist()
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return meta


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser('HAR 人体序列烘焙')
    ap.add_argument('--character', default='biped_demo')
    ap.add_argument('--clip-key', default=None, help='活动类（键见 CLIP_GROUPS）')
    ap.add_argument('--clip', default=None, help='片段绝对路径（覆盖 clip-key）')
    ap.add_argument('--out', required=True)
    ap.add_argument('--fps-out', type=float, default=FPS_OUT)
    ap.add_argument('--n-max', type=int, default=320)
    ap.add_argument('--place', nargs=2, type=float, default=[0.0, 0.0],
                    metavar=('X', 'Y'))
    ap.add_argument('--yaw', type=float, default=0.0)
    ap.add_argument('--window', nargs=2, type=float, default=None,
                    metavar=('T0', 'T1'))
    ap.add_argument('--list', action='store_true')
    args = ap.parse_args()

    if args.list:
        chars = list_characters()
        print(f'角色 {len(chars)}:')
        for n, c in chars.items():
            print(f'  {n:42s} {c["gender"] or "-":8s} {c["rig"]}')
        print('活动类:', {k: len(v) for k, v in list_clips().items()})
        return

    chars = list_characters()
    char_usd = chars[args.character]['usd']
    clip = args.clip or list_clips()[args.clip_key][0]
    meta = bake_sequence(char_usd, clip, args.out, args.fps_out, args.n_max,
                         args.window, tuple(args.place), args.yaw)
    print(f"== {args.out}: {meta['n_frames']} 帧 "
          f"pelvis {min(meta['pelvis_z']):.2f}-{max(meta['pelvis_z']):.2f}")


if __name__ == '__main__':
    main()

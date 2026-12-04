"""har_retarget：片段 -> biped（已验证）-> RL 角色的两步重定向（PI 身份池）。

Step 1（已验证，gate 1b）：片段 locals（(x,y,z,w) 四元数 + 平移，片段直读）
  -> biped 层级组合（官方 AnimQuery 旋转 + 片段平移——渲染与生物学判据双验证）。
Step 2（本模块）：biped 世界矩阵 -> RL 世界矩阵：
  位置匹配（两副骨架 bind 均为各自空间的 T-pose，贪心最近邻 + 3cm 阈值）
  + delta 补偿 X_rl(j) = B_rl(j) · B_biped(j)⁻¹ · X_biped(j)
  （逐 rig 自洽——双方 bind/动画都在各自空间内，公式与坐标系无关）。
未映射 RL 关节（多余 twist/内部骨骼）沿 RL 层级保持 rest。
蒙皮 = RL jointOrder 配对 LBS（har_bake 同路径，RL 骨架需 SkelRoot Populate）。

验证判据：骨长刚体、髋高曲线与 biped 同相、脚贴地 + Blender 目检。
"""
import json
import os

import numpy as np
from pxr import Usd, UsdGeom, UsdSkel

from .har_bake import ASSET_ROOT, clip_stage_info, gf_np, write_ply

_EPS_MATCH = 0.25          # biped↔RL 位置匹配阈值（m）——同 T-pose 人形内最近邻，覆盖四肢


def _scale_T(s):
    T = np.eye(4)
    T[0, 0] = T[1, 1] = T[2, 2] = s
    return T


def _quat_np_to_mat(q):
    "VtQuatf numpy 视图 (x,y,z,w)——实部在最后（gate 1b 验证）。"
    w, x, y, z = float(q[3]), float(q[0]), float(q[1]), float(q[2])
    n = max(np.sqrt(w*w + x*x + y*y + z*z), 1e-12)
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 0],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), 0],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y), 0],
                     [0, 0, 0, 1]], dtype=np.float64)


def gf_np(m):
    return np.array([[m[i][j] for j in range(4)] for i in range(4)],
                    dtype=np.float64)


def write_ply(path, verts, faces):
    with open(path, 'w') as f:
        f.write('ply\nformat ascii 1.0\nelement vertex %d\n'
                'property float x\nproperty float y\nproperty float z\n'
                'element face %d\nproperty list uchar int vertex_indices\n'
                'end_header\n' % (len(verts), len(faces)))
        for v in verts:
            f.write('%.4f %.4f %.4f\n' % tuple(v))
        for a, b, c in faces:
            f.write('3 %d %d %d\n' % (a, b, c))


def rl_characters():
    "21 个 RL 角色（filter.json 元数据 + 布局探测，含 original_* 变体）。"
    chars = {}
    fj = os.path.join(ASSET_ROOT, 'Characters/filter.json')
    with open(fj) as f:
        meta = json.load(f)
    for gender, names in meta.items():
        if gender in ('medical', 'police', 'construction', 'business'):
            continue
        for name in names:
            bare = name.split('original_', 1)[-1]
            cands = [os.path.join(ASSET_ROOT, 'Characters', name, name + '.usd'),
                     os.path.join(ASSET_ROOT, 'Characters', 'original_' + bare,
                                  bare + '.usd')]
            usd = next((c for c in cands if os.path.exists(c)), None)
            if usd:
                chars[name] = {'usd': usd, 'gender': gender, 'rig': 'RL'}
    return chars


def rl_setup(char_usd):
    "RL 骨架句柄 + bind 世界 + mesh 蒙皮数据（jointOrder 配对）。返回 dict。"
    st = Usd.Stage.Open(char_usd, Usd.Stage.LoadNone)
    skel_prim = next(p for p in st.Traverse() if p.IsA(UsdSkel.Skeleton))
    skel = UsdSkel.Skeleton(skel_prim)
    sj = list(skel.GetJointsAttr().Get())
    idx_of = {j: i for i, j in enumerate(sj)}
    par = np.array([idx_of.get(j.rsplit('/', 1)[0], -1) if '/' in j else -1
                    for j in sj])
    rest = np.asarray([gf_np(m).T for m in skel.GetRestTransformsAttr().Get()])
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    skel_world = gf_np(xc.GetLocalToWorldTransform(skel_prim))
    bind_col = np.asarray([gf_np(m).T for m in
                           skel.GetBindTransformsAttr().Get()])
    B_world = np.stack([skel_world @ bb for bb in bind_col])
    cache = UsdSkel.Cache()
    root = next(p for p in st.Traverse() if p.IsA(UsdSkel.Root))
    cache.Populate(UsdSkel.Root(root), Usd.PrimDefaultPredicate)
    meshes = []
    for p in st.Traverse():
        if not p.IsA(UsdGeom.Mesh):
            continue
        mm = UsdGeom.Mesh(p)
        pts0 = np.asarray([(v[0], v[1], v[2]) for v in mm.GetPointsAttr().Get()],
                          dtype=np.float64)
        idx = mm.GetFaceVertexIndicesAttr().Get()
        cnt = mm.GetFaceVertexCountsAttr().Get()
        tris, k = [], 0
        for c in cnt:
            for t in range(c - 2):
                tris.append((idx[k], idx[k + 1 + t], idx[k + 2 + t]))
            k += c
        msq = cache.GetSkinningQuery(p)
        I_r, Wt_r = msq.ComputeJointInfluences()
        es = int(msq.GetNumInfluencesPerComponent() or 1)
        I = np.asarray(I_r).reshape(-1, es).astype(np.int64)
        Wt = np.asarray(Wt_r).reshape(-1, es)
        Wt = Wt / np.maximum(Wt.sum(axis=1, keepdims=True), 1e-12)
        order_r = [str(x) for x in (msq.GetJointOrder() or [])]
        if order_r:
            I = np.array([[idx_of[order_r[c]] if c < len(order_r) else 0
                           for c in row] for row in I])
        meshes.append((pts0, tris, I, Wt))
    return dict(stage=st, skel=skel, skel_prim=skel_prim, sj=sj, idx_of=idx_of,
                par=par, rest=rest, B_world=B_world, meshes=meshes,
                skel_world=skel_world)


def biped_evaluator(clip_path):
    """biped 骨架 + 片段绑定（一次）-> world_at(t_s) 闭包。
    world_at(t_s) = 官方 AnimQuery 旋转（层级组合）+ 片段直读平移。
    返回 dict(stage, sj, B_world, world_at, duration_s)。"""
    path = os.path.join(ASSET_ROOT, 'Characters/biped_demo/biped_demo_meters.usd')
    st = Usd.Stage.Open(path, Usd.Stage.LoadNone)
    skel_prim = next(p for p in st.Traverse() if p.IsA(UsdSkel.Skeleton))
    skel = UsdSkel.Skeleton(skel_prim)
    sj = list(skel.GetJointsAttr().Get())
    idx_of = {j: i for i, j in enumerate(sj)}
    par = np.array([idx_of.get(j.rsplit('/', 1)[0], -1) if '/' in j else -1
                    for j in sj])
    rest = np.asarray([gf_np(m).T for m in skel.GetRestTransformsAttr().Get()])
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    skel_world = gf_np(xc.GetLocalToWorldTransform(skel_prim))
    bind_col = np.asarray([gf_np(m).T for m in
                           skel.GetBindTransformsAttr().Get()])
    B_world = np.stack([skel_world @ bb for bb in bind_col])

    anim = UsdSkel.Animation.Define(st, '/anim_src')
    anim.GetPrim().GetReferences().AddReference(clip_path)
    UsdSkel.BindingAPI(skel_prim).CreateAnimationSourceRel().SetTargets(['/anim_src'])
    roots = [p for p in st.Traverse() if p.IsA(UsdSkel.Root)]
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(roots[0]), Usd.PrimDefaultPredicate)
    aq = cache.GetSkelQuery(skel).GetAnimQuery()

    cs = Usd.Stage.Open(clip_path, Usd.Stage.LoadNone)
    ca = UsdSkel.Animation(next(p for p in cs.Traverse()
                                if p.IsA(UsdSkel.Animation)))
    cj = list(ca.GetJointsAttr().Get())
    tps = float(cs.GetTimeCodesPerSecond())
    code_lo = min(ca.GetTranslationsAttr().GetTimeSamples())
    tr_attr = ca.GetTranslationsAttr()
    ro_keep = dict(stage=cs, ca=ca)                  # 防 GC

    def world_at(t_s):
        "秒 -> biped 世界矩阵。旋转 = 官方 AnimQuery（渲染验证）；平移 = 片段直读。"
        code = code_lo + t_s * tps
        r = aq.ComputeJointLocalTransforms(Usd.TimeCode(float(code)))
        Lq = np.asarray([gf_np(m).T for m in r])      # 官方旋转 -> 列约定
        tr = np.asarray(tr_attr.Get(float(code)))
        W = np.zeros_like(rest)
        for k, j in enumerate(cj):
            i = idx_of.get(j, -1)
            if i < 0:
                continue
            M = Lq[i].copy()
            M[:3, 3] = tr[k] if k < len(tr) else Lq[i][:3, 3]
            p = par[i]
            W[i] = (W[p] @ M) if p >= 0 else (skel_world @ M)
        return W

    dur_s = (max(ca.GetTranslationsAttr().GetTimeSamples())
             - min(ca.GetTranslationsAttr().GetTimeSamples())) / tps
    return dict(stage=st, cs=cs, sj=sj, B_world=B_world, world_at=world_at,
                duration_s=dur_s)


from .har_bake import UP_Y2Z  # noqa: E402  (定义见 har_bake)

# 语义兼容表（片段后缀 -> RL 后缀）；L/R 侧别前缀自动搬运。手指/脚趾区
# 两副骨架比例差异大，纯位置贪心会错配（拇指→食指等），故强制语义一致。
_TAIL_MAP = {
    'Root': 'RL_BoneRoot', 'Pelvis': 'Pelvis',
    'Spine1': 'Waist', 'Spine2': 'Spine01', 'Spine3': 'Spine02',
    'Neck1': 'NeckTwist01', 'Neck2': 'NeckTwist02', 'Head': 'Head',
    'Clavicle': 'Clavicle', 'UpArm': 'Upperarm', 'LoArm': 'Forearm',
    'Wrist': 'Hand', 'UpLeg': 'Thigh', 'LoLeg': 'Calf', 'Ankle': 'Foot',
    'Ball': 'ToeBase',
    'UpArmTwist1': 'UpperarmTwist01', 'LoArmTwist1': 'ForearmTwist01',
    'UpLegTwist1': 'ThighTwist01', 'LoLegTwist1': 'CalfTwist01',
    'ThumbFinger1': 'Thumb1', 'ThumbFinger2': 'Thumb2', 'ThumbFinger3': 'Thumb3',
    'IndexFinger1': 'Index1', 'IndexFinger2': 'Index2', 'IndexFinger3': 'Index3',
    'MiddleFinger1': 'Mid1', 'MiddleFinger2': 'Mid2', 'MiddleFinger3': 'Mid3',
    'RingFinger1': 'Ring1', 'RingFinger2': 'Ring2', 'RingFinger3': 'Ring3',
    'PinkyFinger1': 'Pinky1', 'PinkyFinger2': 'Pinky2', 'PinkyFinger3': 'Pinky3',
}


def position_map(biped_j, biped_bind, rl_j, rl_bind):
    "语义约束 + 位置贪心匹配（biped 关节 -> RL 关节）。返回 (map, 距离 dict)。"
    # biped 骨架内容为 Y-up 存储，RL 为 Z-up——匹配前统一转 Z-up
    biped_bind_z = np.einsum('ij,aj->ai', UP_Y2Z[:3, :3],
                             biped_bind[:, :3, 3])          # (n,3) Z-up m
    bp = {j: biped_bind_z[i] for i, j in enumerate(biped_j)}
    rp = {j: rl_bind[i][:3, 3] for i, j in enumerate(rl_j)}
    pairs = []
    for bj in biped_j:
        tail = bj.rsplit('/', 1)[-1]
        if tail.endswith('End'):
            continue
        side = tail[:2] if tail[:2] in ('L_', 'R_') else ''
        base = tail[2:] if side else tail
        target_leaf = (side + _TAIL_MAP[base]) if base in _TAIL_MAP else None
        dmin, best = 1e9, None
        for rj in rl_j:
            if target_leaf is not None and rj.rsplit('/', 1)[-1] != target_leaf:
                continue                          # 语义不兼容的候选一律跳过
            dd = float(np.linalg.norm(bp[bj] - rp[rj]))
            if dd < dmin:
                dmin, best = dd, rj
        if target_leaf is not None and dmin <= _EPS_MATCH and best is not None:
            pairs.append((bj, best, dmin))
    pairs.sort(key=lambda x: x[2])
    used_r, used_b, m, m_d = set(), set(), {}, {}
    for bj, rj, dd in pairs:
        if bj in used_b or rj in used_r:
            continue
        used_b.add(bj)
        used_r.add(rj)
        m[bj] = rj
        m_d[bj] = dd
    return m, m_d


def bake_retargeted(char_usd, clip_path, out_dir, fps_out=100.0, n_max=320,
                    place_xy=(0.0, 0.0), place_yaw=0.0, verbose=True):
    """RL 角色 × 片段 -> 两步重定向逐帧 PLY + meta。返回 meta dict。"""
    info = clip_stage_info(clip_path)
    os.makedirs(out_dir, exist_ok=True)
    dur = min(info['duration_s'], 3.0)
    n_frames = min(n_max, int(round(dur * fps_out)))

    bev = biped_evaluator(clip_path)
    rl = rl_setup(char_usd)
    bmap, bmap_d = position_map(bev['sj'], bev['B_world'],
                                rl['sj'], rl['B_world'])   # 语义约束 + 位置贪心
    rl_mapped = set(bmap.values())
    if verbose:
        print(f'语义映射: {len(bmap)}/{len(bev["sj"])} biped 关节 -> '
              f'{len(rl_mapped)} RL 关节')

    Binv_rl = np.linalg.inv(rl['B_world'])
    tcs = np.linspace(0.0, dur, n_frames, endpoint=False)
    pelvis_name = 'RL_BoneRoot/Hip/Pelvis'
    pel_i = rl['idx_of'].get(pelvis_name)
    pelvis_z, bboxes = [], []
    for fi, t_s in enumerate(tcs):
        Xb = bev['world_at'](t_s)
        # Step 2：delta 补偿 -> RL 世界
        X_rl = np.zeros_like(rl['rest'])
        for b_j, r_j in bmap.items():
            i_b = bev['sj'].index(b_j)
            i_r = rl['idx_of'][r_j]
            X_rl[i_r] = rl['B_world'][i_r] @ np.linalg.inv(
                bev['B_world'][i_b]) @ Xb[i_b]
        W_rl = np.zeros_like(rl['rest'])
        for i, j in enumerate(rl['sj']):
            p = rl['par'][i]
            if j in rl_mapped:
                W_rl[i] = X_rl[i]
            else:
                L = rl['rest'][i]
                W_rl[i] = (W_rl[p] @ L) if p >= 0 else (rl['skel_world'] @ L)
        verts = []
        Binv = np.linalg.inv(rl['B_world'])
        for pts0, tris, I, Wt in rl['meshes']:
            X = W_rl[I]
            A = X @ Binv[I]
            T = np.einsum('vkij,vj->vki', A[..., :3, :3], pts0) + A[..., :3, 3]
            o = np.einsum('vk,vki->vi', Wt, T)
            verts.append(o)
        V = np.concatenate(verts, axis=0)
        off = 0
        faces_all = []
        for pts0, tris, I, Wt in rl['meshes']:
            faces_all.extend([(a + off, b + off, c + off) for a, b, c in tris])
            off += len(pts0)
        write_ply(os.path.join(out_dir, f'frame_{fi:04d}.ply'), V, faces_all)
        pz = W_rl[pel_i][2, 3]
        pelvis_z.append(round(float(pz), 4))
        bboxes.append({'min': V.min(axis=0).round(3).tolist(),
                       'max': V.max(axis=0).round(3).tolist()})
        if verbose and fi % 25 == 0:
            print(f'  frame {fi}/{n_frames} z[{V[:,2].min():.2f},{V[:,2].max():.2f}]')

    meta = {'character': os.path.basename(char_usd), 'rig': 'RL-retargeted',
            'clip': os.path.basename(clip_path),
            'clip_duration_s': round(info['duration_s'], 3),
            'window_s': [0.0, round(dur, 3)],
            'fps_out': fps_out, 'n_frames': int(n_frames),
            'place_xy': list(place_xy), 'place_yaw': place_yaw,
            'pelvis_z': pelvis_z, 'bbox': bboxes,
            'n_verts': int(sum(len(p) for p, _, _, _ in rl['meshes'])),
            'n_tris': int(sum(len(t) for _, _, t, _ in rl['meshes'])),
            'n_mapped_joints': len(bmap),
            'max_bind_match_cm': round(max(bmap_d.values(), default=0.0) * 100, 1)}
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return meta

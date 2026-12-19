"""export_har_env_pc_mat.py — 材质感知环境点云导出（ChannelFM-GT 式迁移，D86）。

为"环境→空室基线代理模型"（csi_jepa/fm_baseline.py）与下游材质条件化组提供
输入：每房间 40960 点 × 6 维 (x, y, z, σ, ε, t) 的材质感知点云。
- 材质来源：sionna_dataset/scenes/scene_<id>/metadata.json items[].material
  （词汇恰 5 种：concrete/brick/marble/wood/metal）——**PLY 内无材质字段**
- σ/ε：ITU-R P.2040 在 2.452GHz 的值——运行时优先查 sionna 内置 ITUMaterials
  （在 sionna conda 环境运行本脚本即得精确值），否则退回硬编码表（待 sionna
  打印值核对后更新）
- t：0.1m 恒定（与生成侧 wall_thickness 一致）
- 房顶默认**包含**（代理模型的目标是 RT 基线，天花板参与反射——与 v1 条件化
  点云"不含房顶"的约定不同，勿混淆）
- 只读 import sionna_gen.pointcloud_exporter.load_ply_ascii（PLY 解析复用，
  零修改 sionna_gen）

输出：../data/har_env_pc_mat/scene_<id>.npz
  {xyz_mat (40960,6) f32, xyz_mat_fps (2048,6) f32, bbox (2,3), meta json}

Run from XRF55_HAR/：
  conda run -n sionna python export_har_env_pc_mat.py --rooms-from v2   # v2 400 间
  conda run -n sionna python export_har_env_pc_mat.py --rooms-from manifest \
      --manifest ../sionna_har_dataset_v2/baselines_fm/manifest.json    # 新房间池
  ... --limit 1   # 冒烟
"""
import argparse
import glob
import json
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))            # XRF55_HAR/
ROOT = os.path.dirname(REPO)                                 # 仓库根
sys.path.insert(0, ROOT)                                     # sionna_gen 可导入

V2_SEQ_DIR = os.path.join(ROOT, 'sionna_har_dataset_v2', 'productions')
FM_MANIFEST = os.path.join(ROOT, 'sionna_har_dataset_v2', 'baselines_fm',
                           'manifest.json')
SCENE_LIB = os.path.join(ROOT, 'sionna_dataset', 'scenes')
OUT_DIR = os.path.join(ROOT, 'data', 'har_env_pc_mat')

N_POINTS = 40960                   # 全分辨率（与 v1 条件化点云同规模）
N_FPS = 2048                       # 模型输入规模
FC_GHZ = 2.452                     # ITU σ(f) 的频率参数（GHz）

# ITU-R P.2040 材质电磁参数（f=2.452GHz；已与本机 sionna 版本
# radio_materials/itu.py 的四参数式 εr=a·f^b, σ=c·f^d 核对一致）：
#   concrete (5.24, 0, 0.0462, 0.7822) → σ=0.0932 | brick (3.91, 0, 0.0238, 0.16) → σ=0.0275
#   marble (7.074, 0, 0.0055, 0.9262) → σ=0.0126 | wood (1.99, 0, 0.0047, 1.0718) → σ=0.0123
#   metal (1.0, 0, 1e7, 0) → σ=1e7
ITU_TABLE = {
    'concrete': {'eps': 5.24, 'sigma': 0.0932},
    'brick': {'eps': 3.91, 'sigma': 0.0275},
    'marble': {'eps': 7.074, 'sigma': 0.0126},
    'wood': {'eps': 1.99, 'sigma': 0.0123},
    'metal': {'eps': 1.0, 'sigma': 1e7},
}
THICKNESS = 0.1                    # 与生成侧 wall_thickness 一致（m）


def itu_params(material, fc_ghz=FC_GHZ):
    "材质名 -> (σ, ε)。硬编码表（已与本机 sionna ITU 实现核对）。"
    p = ITU_TABLE[material.lower()]
    return (p['sigma'], p['eps'])


def rooms_v2():
    "v2 语料涉及的房间（400 间）。"
    rooms = set()
    for d in sorted(glob.glob(os.path.join(V2_SEQ_DIR, 'prod_*'))):
        with open(os.path.join(d, 'meta.json')) as f:
            rooms.add(int(json.load(f)['room']))
    return sorted(rooms)


def rooms_manifest(path):
    "生成机 manifest.json 的房间池（新增房间，与 v2 不相交）。"
    with open(path) as f:
        man = json.load(f)
    entries = man['instances'] if isinstance(man, dict) else man
    rooms = sorted({int(e['room']) for e in entries})
    return rooms


def main():
    ap = argparse.ArgumentParser('材质感知环境点云导出（代理模型/条件化输入）')
    ap.add_argument('--rooms-from', type=str, default='v2',
                    choices=['v2', 'manifest'], help='房间清单来源')
    ap.add_argument('--manifest', type=str, default=FM_MANIFEST)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--num', type=int, default=0)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    from sionna_gen.pointcloud_exporter import load_ply_ascii
    import numpy as np

    rooms = rooms_v2() if args.rooms_from == 'v2' else rooms_manifest(args.manifest)
    rooms = rooms[args.start: args.start + args.num if args.num else None]
    if args.limit:
        rooms = rooms[:args.limit]
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'房间 {len(rooms)} 间 -> {OUT_DIR}')

    for rid in rooms:
        out_path = os.path.join(OUT_DIR, f'scene_{rid}.npz')
        if os.path.exists(out_path) and not args.overwrite:
            continue
        scene_dir = os.path.join(SCENE_LIB, f'scene_{rid}')
        with open(os.path.join(scene_dir, 'metadata.json')) as f:
            meta = json.load(f)
        # mesh -> 材质（items[].material），逐 mesh 解析面片并附材质参数
        tris, sig, eps, area2 = [], [], [], []
        for it in meta['items']:
            material = str(it['material']).lower()
            s, e = itu_params(material)
            verts, faces = load_ply_ascii(os.path.join(scene_dir, 'meshes',
                                                       it['mesh']))
            tri = verts[faces]                                   # (F,3,3)
            a2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0],
                                         tri[:, 2] - tri[:, 0]), axis=1)
            tris.append(tri); sig.append(np.full(len(faces), s))
            eps.append(np.full(len(faces), e)); area2.append(a2)
        tri = np.concatenate(tris, axis=0)
        tri_sig = np.concatenate(sig); tri_eps = np.concatenate(eps)
        a2 = np.concatenate(area2)
        total = a2.sum()
        assert total > 0, f'scene_{rid} 退化'
        counts = np.random.RandomState(3407).multinomial(N_POINTS, a2 / total)
        chunks, chunks_sig, chunks_eps = [], [], []
        for f_idx, cnt in enumerate(counts):
            if cnt == 0:
                continue
            a, b, c = tri[f_idx]
            r1, r2 = np.sqrt(np.random.random(cnt)), np.random.random(cnt)
            chunks.append(((1 - r1)[:, None] * a + (r1 * (1 - r2))[:, None] * b
                           + (r1 * r2)[:, None] * c))
            chunks_sig.append(np.full(cnt, tri_sig[f_idx]))
            chunks_eps.append(np.full(cnt, tri_eps[f_idx]))
        xyz = np.concatenate(chunks, axis=0)
        pts = np.concatenate([xyz,
                              np.concatenate(chunks_sig)[:, None],
                              np.concatenate(chunks_eps)[:, None],
                              np.full((len(xyz), 1), THICKNESS)], axis=1)
        perm = np.random.RandomState(3407 + 1).permutation(len(pts))
        pts = pts[perm[:N_POINTS]].astype(np.float32)
        # FPS（xyz 列，k=2048）
        g = pts[:, :3].astype(np.float64)
        c0 = int(np.argmax(np.linalg.norm(g - g.mean(axis=0), axis=1)))
        sel = np.empty(N_FPS, dtype=np.int64); sel[0] = c0
        dist = np.linalg.norm(g - g[c0], axis=1)
        for i in range(1, N_FPS):
            j = int(np.argmax(dist)); sel[i] = j
            dist = np.minimum(dist, np.linalg.norm(g - g[j], axis=1))
        fps = pts[sel]
        bbox = np.stack([pts[:, :3].min(axis=0), pts[:, :3].max(axis=0)])
        np.savez_compressed(out_path, xyz_mat=pts, xyz_mat_fps=fps, bbox=bbox,
                            meta=json.dumps({'room': int(rid), 'n': N_POINTS,
                                             'n_fps': N_FPS,
                                             'fc_ghz': FC_GHZ,
                                             'thickness': THICKNESS,
                                             'ceiling_included': True}))
        print(f'scene_{rid}: {N_POINTS} pts / {len(a2)} faces')

    print('done')


if __name__ == '__main__':
    main()

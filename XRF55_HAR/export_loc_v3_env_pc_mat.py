"""export_loc_v3_env_pc_mat.py — loc_v3 场景材质感知点云导出（对齐 env_pc 逐点）。

针对 sionna_loc_dataset_v3（1000 场景，scene_0..scene_999，env_pc 与旧
sionna_dataset 逐位一致）：
  - 点集与 env_pc.npz 的 xyz_fps (2048,3) **逐位对齐**（复用 sionna_gen
    pointcloud_exporter 的全局面积加权采样 + 确定性 FPS 逻辑，仅附加材质列；
    不修改 sionna_gen）
  - 材质列：ITU-R P.2040 @5.5GHz（loc_v3 fc=5.5GHz）的 σ、εr；厚度 t=0.1m；
    material 名来自 scenes/scene_<id>/metadata.json items[].material
  - 另存 TX 坐标与 ChannelFM-GT 式坐标辐射指示 I_tx（水平距 TX ≤ R_H 处 = z_tx）：
    定位任务中 UE(RX) 坐标即回归标签，不能作为输入（否则泄漏），故不导出 I_rx。
输出：../data/loc_v3_env_pc_mat_5g/scene_<id>.npz
  {xyz_mat_fps (2048,6) f32, i_tx (2048,) f32, tx_xyz (3,), bbox, meta json}

Run from XRF55_HAR/:
  conda run -n xfi python export_loc_v3_env_pc_mat.py --workers 8
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))            # XRF55_HAR
ROOT = os.path.dirname(REPO)                                 # 仓库根
sys.path.insert(0, ROOT)
sys.path.insert(0, REPO)

from sionna_gen.config import GenConfig, scene_seed            # noqa: E402
from sionna_gen.pointcloud_exporter import load_ply_ascii      # noqa: E402
from export_har_env_pc_mat import itu_params, THICKNESS        # noqa: E402

SCENE_LIB = os.path.join(ROOT, 'sionna_dataset', 'scenes')
LOC_V3_ROOT = os.path.join(ROOT, 'sionna_loc_dataset_v3', 'dataset')
OUT_DIR = os.path.join(ROOT, 'data', 'loc_v3_env_pc_mat_5g')
HAR_ENV_DIR = os.path.join(ROOT, 'data', 'har_env_pc')
HAR_OUT_DIR = os.path.join(ROOT, 'data', 'har_env_pc_mat_5g_aligned')
FC_GHZ = 5.5
R_H = 5.0                     # 与 HAR mat8 的 ChannelFM-GT 式辐射列同约定
PC_SEED_OFFSET = 11


def _fps_indices(pts, k, rng):
    "与 sionna_gen.pointcloud_exporter.farthest_point_sampling 同序列（返回索引）。"
    n = len(pts)
    first = int(rng.randint(n))
    sel = np.empty(k, dtype=np.int64)
    sel[0] = first
    dist = np.linalg.norm(pts - pts[first], axis=1)
    for i in range(1, k):
        j = int(np.argmax(dist))
        sel[i] = j
        d = np.linalg.norm(pts - pts[j], axis=1)
        dist = np.minimum(dist, d)
    return sel


def convert_scene(sid, task='loc_v3'):
    t0 = time.time()
    if task == 'har_v3':
        out_dir = HAR_OUT_DIR
        env_path = os.path.join(HAR_ENV_DIR, f'scene_{sid}.npz')
    else:
        out_dir = OUT_DIR
        env_path = os.path.join(LOC_V3_ROOT, f'scene_{sid}', 'env_pc.npz')
    out_path = os.path.join(out_dir, f'scene_{sid}.npz')
    if not os.path.exists(env_path):
        return sid, False, 'no env_pc'
    scene_dir = os.path.join(SCENE_LIB, f'scene_{sid}')
    meta = json.load(open(os.path.join(scene_dir, 'metadata.json')))
    mat_by_mesh = {it['mesh']: str(it['material']).lower() for it in meta['items']}
    skip = {it['mesh'] for it in meta['items'] if it['kind'] == 'ceiling'}
    mesh_paths = sorted(glob.glob(os.path.join(scene_dir, 'meshes', '*.ply')))
    cfg = GenConfig()
    rng = np.random.RandomState(scene_seed(cfg, sid) + PC_SEED_OFFSET)
    tris, tri_mats = [], []
    for p in mesh_paths:
        bn = os.path.basename(p)
        if bn in skip:
            continue
        verts, faces = load_ply_ascii(p)
        tris.append(verts[faces])
        mat = mat_by_mesh.get(bn, 'concrete')
        tri_mats += [mat] * len(faces)
    tri = np.concatenate(tris, axis=0)
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0],
                                    tri[:, 2] - tri[:, 0]), axis=1)
    counts = rng.multinomial(cfg.pc_full_points, area2 / area2.sum())
    chunks, chunks_mat = [], []
    for fi, cnt in enumerate(counts):
        if cnt == 0:
            continue
        a, b, c = tri[fi]
        r1, r2 = np.sqrt(rng.random(cnt)), rng.random(cnt)
        chunks.append((1 - r1)[:, None] * a + (r1 * (1 - r2))[:, None] * b
                      + (r1 * r2)[:, None] * c)
        chunks_mat += [tri_mats[fi]] * int(cnt)
    xyz = np.concatenate(chunks, axis=0)
    perm = rng.permutation(len(xyz))
    keep = perm[:cfg.pc_full_points]
    xyz = xyz[keep].astype(np.float32)
    mat_keep = [chunks_mat[int(i)] for i in keep]
    sel = _fps_indices(xyz.astype(np.float64),
                      min(cfg.pc_fps_points, len(xyz)), rng)
    fps_xyz = xyz[sel]
    ref = np.load(env_path)['xyz_fps']
    aligned = np.array_equal(fps_xyz, ref)
    if not aligned:
        return sid, False, f'fps mismatch max={np.abs(fps_xyz-ref).max()}'
    fps_mat = [mat_keep[int(i)] for i in sel]
    uniq = sorted(set(fps_mat))
    sig = np.array([itu_params(m, FC_GHZ)[0] for m in fps_mat], dtype=np.float32)
    eps = np.array([itu_params(m, FC_GHZ)[1] for m in fps_mat], dtype=np.float32)
    thick = np.full(len(fps_mat), THICKNESS, dtype=np.float32)
    xyz_mat = np.concatenate([fps_xyz, sig[:, None], eps[:, None],
                              thick[:, None]], axis=1).astype(np.float32)
    if task == 'har_v3':
        tx = np.zeros(3, dtype=np.float32)
        i_tx = np.zeros(len(fps_mat), dtype=np.float32)
    else:
        run = json.load(open(os.path.join(LOC_V3_ROOT, f'scene_{sid}', 'radio',
                                          'run.json')))
        tx = np.asarray(run['tx_xyz_m'], dtype=np.float32)
        i_tx = np.where(np.hypot(fps_xyz[:, 0] - tx[0], fps_xyz[:, 1] - tx[1])
                        <= R_H, tx[2], 0.0).astype(np.float32)
    bbox = np.stack([fps_xyz.min(0), fps_xyz.max(0)])
    np.savez_compressed(
        out_path, xyz_mat_fps=xyz_mat, i_tx=i_tx, tx_xyz=tx, bbox=bbox,
        meta=json.dumps({'scene_id': int(sid), 'n_fps': int(len(fps_mat)),
                         'fc_ghz': FC_GHZ, 'thickness': THICKNESS,
                         'ceiling_included': False,
                         'materials': uniq, 'aligned_env_pc': True}))
    return sid, True, f'{time.time() - t0:.1f}s mat={uniq}'


def main():
    ap = argparse.ArgumentParser('材质点云导出（对齐 env_pc xyz_fps）')
    ap.add_argument('--task', type=str, default='loc_v3', choices=['loc_v3', 'har_v3'])
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--num', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    from functools import partial
    if args.task == 'har_v3':
        out_dir = HAR_OUT_DIR
        ids = sorted(int(os.path.basename(f).split('_')[1].split('.')[0])
                     for f in glob.glob(os.path.join(HAR_ENV_DIR, 'scene_*.npz')))
    else:
        out_dir = OUT_DIR
        ids = list(range(1000))
    os.makedirs(out_dir, exist_ok=True)
    ids = ids[args.start: args.start + args.num if args.num else None]
    todo = [sid for sid in ids
            if args.overwrite or not os.path.exists(
                os.path.join(out_dir, f'scene_{sid}.npz'))]
    print(f'{args.task} 材质点云：待导出 {len(todo)}/{len(ids)} -> {out_dir}')
    t0 = time.time()
    ok = bad = 0
    fn = partial(convert_scene, task=args.task)
    with Pool(args.workers) as pool:
        for sid, is_ok, msg in pool.imap_unordered(fn, todo,
                                                    chunksize=4):
            if is_ok:
                ok += 1
            else:
                bad += 1
                print(f'[fail] scene_{sid}: {msg}')
            if (ok + bad) % 100 == 0:
                print(f'  {ok + bad}/{len(todo)} ok={ok} bad={bad} '
                      f'{time.time() - t0:.0f}s')
    print(f'done ok={ok} bad={bad} {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()

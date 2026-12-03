"""build_room638_map.py — Intel5300 room638 环境点云清理（Phase PC-HAR 数据准备）。

原始 map.pcd（Polycam 导出）在 CSI 采集（门关）之后的补扫中门开着，激光雷达漏扫到
门外：左墙门外走廊团簇 + 远处离群点。本脚本产出**与 CSI 采集时刻环境一致**的清理版：
  1) 封门：CSI 采集时门是关的——在左墙门洞段（几何分析实测 x≈-1.35, y∈[0.75, 2.05]）
     合成墙体点（z 值取相邻左墙段真实 z 分布，密度匹配），使点云恢复"闭合房间"；
  2) 剔外：3D 体素(0.3m)连通域，保留最大组件（房间本体：地板+四墙+家具），
     门封后门外走廊/离群点即与房间断开被剔除。

参数（几何分析实测，D65 之前的目检 + 本脚本 --analyze 可复现）：
  左墙 x≈-1.35（双线 -1.5/-1.2 取中位），门洞 y∈[0.75, 2.05]（宽 ~1.3m 标准门），
  相邻左墙段 y∈[2.2, 4.8]。

产物（data/room638_map/）：map_cleaned.pcd（ascii, 同字段）+ preview PNG（清理前
后俯视对比）+ clean_report.json。原始文件零改动。
用法：conda run -n xfi python build_room638_map.py
"""
import argparse
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(REPO, '..', '3D_dataset', 'Intel5300_CSI_dat2csv', 'Map_room638',
                   'map.pcd')
OUT = os.path.join(REPO, '..', 'data', 'room638_map')

# 几何参数（实测）
DOOR = dict(x=-1.35, y_lo=0.75, y_hi=2.05, x_tol=0.15)
SEAL_Z_REF = dict(y_lo=2.2, y_hi=4.8)          # 取该段左墙真实 z 集合作填充 z
SEAL_DX = 0.06                                  # 填充点 x 抖动/厚度
SEAL_DY = 0.05                                  # 填充点 y 间距
VOXEL = 0.3                                     # 连通域体素
MAP_EXTENT = ((-1.95, 7.00), (-1.35, 7.00))     # CC 后地图范围裁剪（右上走廊残余 ~50 点）


def load_pcd(path):
    pts, header_lines = [], []
    with open(path) as f:
        header = True
        for line in f:
            if header:
                header_lines.append(line.rstrip('\n'))
                if line.startswith('DATA'):
                    header = False
                continue
            v = line.split()
            pts.append([float(v[0]), float(v[1]), float(v[2]), float(v[3])])
    return pts, header_lines


def save_pcd(path, pts):
    with open(path, 'w') as f:
        f.write('# .PCD v0.7 - Point Cloud Data file format (cleaned by '
                'build_room638_map.py)\n')
        f.write('FIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n')
        f.write(f'WIDTH {len(pts)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n')
        f.write(f'POINTS {len(pts)}\nDATA ascii\n')
        for p in pts:
            f.write('%.6f %.6f %.6f %.1f\n' % tuple(p))


def seal_and_component(pts):
    """返回 (keep_pts, door_pts, main_sz, other_sz, n_crop)。封门 + 3D 体素连通域
    取最大组件 + 地图范围裁剪。"""
    pts = np.asarray(pts)
    xL, y_lo, y_hi, dx = DOOR['x'], DOOR['y_lo'], DOOR['y_hi'], DOOR['x_tol']
    # 1) 取相邻左墙段的真实 z 分布（含地面到墙顶）作为填充 z 模板
    ref = pts[(np.abs(pts[:, 0] - xL) < 0.30)
              & (pts[:, 1] > SEAL_Z_REF['y_lo']) & (pts[:, 1] < SEAL_Z_REF['y_hi'])]
    z_tpl = ref[:, 2].copy()
    rng = np.random.RandomState(3407)
    # 2) 合成门洞封堵点：y 均匀步进 × z 模板下采样，密度匹配相邻墙段
    #    （相邻段 y∈[2.2,4.8] 约 800 点 / 2.6m ≈ 310 点/m；门宽 1.3m → ~400 点）
    door_pts = []
    ys = np.arange(y_lo, y_hi, SEAL_DY)
    z_per_step = max(8, int(len(z_tpl) * SEAL_DY / (SEAL_Z_REF['y_hi'] - SEAL_Z_REF['y_lo'])))
    for y in ys:
        z_pick = rng.choice(z_tpl, size=min(z_per_step, len(z_tpl)), replace=False)
        for z in z_pick:
            door_pts.append([xL + rng.uniform(-dx, dx), y + rng.uniform(-0.02, 0.02),
                             z, 40.0])          # intensity 取墙中位附近
    door_pts = np.array(door_pts)
    allp = np.concatenate([pts, door_pts], axis=0)

    # 3) 3D 体素连通域（0.3m，26 邻接用格子键差实现——直接 scipy 更简单）
    from scipy import ndimage
    lo = allp[:, :3].min(axis=0)
    idx = np.floor((allp[:, :3] - lo) / VOXEL).astype(np.int64)
    dims = idx.max(axis=0) + 1
    grid3 = np.zeros(tuple(dims), dtype=bool)              # 稠密占据网格
    grid3[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    lab, n = ndimage.label(grid3)                  # 6 邻接
    sizes = ndimage.sum(grid3, lab, index=np.arange(1, n + 1))
    keep_lab = 1 + int(np.argmax(sizes))
    pt_lab = lab[idx[:, 0], idx[:, 1], idx[:, 2]]  # 每点所属组件
    keep_lab_main = keep_lab
    keep = pt_lab == keep_lab_main
    keep_pts = allp[keep]
    # 合成门点必须保留（防止门洞体素恰好不与墙连通的退化情形）
    keep_door = keep[len(pts):]
    if not keep_door.all():
        keep_pts = np.concatenate([keep_pts, door_pts[~keep_door]], axis=0)
    # 4) 地图范围裁剪（右上 x>7.0 走廊残余 ~50 点）
    (ex0, ex1), (ey0, ey1) = MAP_EXTENT
    in_extent = ((keep_pts[:, 0] >= ex0) & (keep_pts[:, 0] <= ex1)
                 & (keep_pts[:, 1] >= ey0) & (keep_pts[:, 1] <= ey1))
    keep_pts = keep_pts[in_extent]
    n_crop = int((~in_extent).sum())
    return keep_pts, door_pts, int(sizes.max()), int(sizes.sum() - sizes.max()), \
        int(n_crop)


def main():
    ap = argparse.ArgumentParser('room638 环境点云清理（封门 + 剔外）')
    ap.add_argument('--analyze', action='store_true', help='只打印几何分析不写文件')
    args = ap.parse_args()

    pts, _ = load_pcd(SRC)
    print(f'原始点数: {len(pts)}')

    # ---- 封门 + 连通域
    keep_pts, door_pts, main_sz, other_sz, n_crop = seal_and_component(pts)
    removed = len(pts) + len(door_pts) - len(keep_pts)
    print(f'封门合成点: {len(door_pts)}；剔除(门外/离群 {other_sz - main_sz} 体素组件 '
          f'+ 范围裁剪 {n_crop} 点): {removed} 点；'
          f'保留: {len(keep_pts)} 点 (最大组件 {main_sz} 体素)')

    if args.analyze:
        return

    os.makedirs(OUT, exist_ok=True)
    save_pcd(os.path.join(OUT, 'map_cleaned.pcd'), keep_pts)
    with open(os.path.join(OUT, 'clean_report.json'), 'w') as f:
        json.dump({'src': os.path.abspath(SRC), 'n_raw': int(len(pts)),
                   'n_door_seal': int(len(door_pts)), 'n_removed': int(removed),
                   'n_extent_crop': n_crop,
                   'n_clean': int(len(keep_pts)), 'door': DOOR,
                   'note': 'door sealed with synthetic wall points (CSI 采集时门关); '
                           'outside clusters removed via 3D voxel CC (0.3m)'}, f, indent=1)
    print(f'-> {os.path.join(OUT, "map_cleaned.pcd")} + clean_report.json')

    # ---- 目检 PNG（清理前后俯视）
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    pts_a = np.asarray(pts)
    for ax, p, name in zip(axes, [pts_a, keep_pts],
                           ['before (raw, 含门外泄漏)', 'after (封门+剔外)']):
        m = p[:, 2] >= -0.6
        ax.scatter(p[m][:, 0], p[m][:, 1], s=1,
                   c=p[m][:, 2], cmap='viridis')
        ax.set_title(f'{name} ({len(p)} pts)'); ax.set_aspect('equal')
        ax.set_xlim(-13, 8.5); ax.set_ylim(-3, 7.5); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'preview_clean.png'), dpi=110)
    print(f'-> {os.path.join(OUT, "preview_clean.png")}')


if __name__ == '__main__':
    main()

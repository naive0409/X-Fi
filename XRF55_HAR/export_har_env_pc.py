"""export_har_env_pc.py — sionna_har_dataset HAR 区房间的环境点云批量导出
（Phase HAR-SYN，PROJECT_LOG D74）。

从 sionna_har_dataset/sequences/seq_*/meta.json（HAR 任务区 seq_id < 840）收集
房间 id，逐间调用量产管线 sionna_gen/pointcloud_exporter.export_env_pc——
只 import 复用、零修改（生成侧代码与数据集只读，本机仅消费）。产物：
  ../data/har_env_pc/scene_<id>.npz  {xyz (40960,3), xyz_fps (2048,3), bbox, meta}
导出参数 = GenConfig 默认（面积加权 40960 全分辨率 + FPS 2048、不含房顶、
seed_base 3407——与定位语料 env_pc 同约定，重叠房间逐位一致）。

Run from XRF55_HAR/:
  python export_har_env_pc.py             # 全量（已存在的跳过）
  python export_har_env_pc.py --limit 1   # 冒烟
"""
import argparse
import glob
import json
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))            # XRF55_HAR/
ROOT = os.path.dirname(REPO)                                 # 仓库根
sys.path.insert(0, ROOT)                                     # sionna_gen 可导入

DATASET = os.path.join(ROOT, 'sionna_har_dataset', 'sequences')
DATASET_V2 = os.path.join(ROOT, 'sionna_har_dataset_v2')
SCENE_LIB = os.path.join(ROOT, 'sionna_dataset', 'scenes')
OUT_DIR = os.path.join(ROOT, 'data', 'har_env_pc')
HAR_ZONE_SEQS = 840                    # v1 HAR 任务区边界（实测口径，PROJECT_LOG D74）


def har_rooms():
    "v1 HAR 区 840 序列涉及的房间 id（排序去重）。"
    rooms = set()
    for d in sorted(glob.glob(os.path.join(DATASET, 'seq_*')))[:HAR_ZONE_SEQS]:
        with open(os.path.join(d, 'meta.json')) as f:
            rooms.add(int(json.load(f)['room']))
    return sorted(rooms)


def v2_rooms():
    "v2 窗口索引涉及的房间 id（400 间；布局实例共享几何，room 级点云通用）。"
    rooms = set()
    for f in glob.glob(os.path.join(DATASET_V2, 'windows', '*.jsonl')):
        with open(f) as fh:
            for line in fh:
                rooms.add(int(json.loads(line)['room']))
    return sorted(rooms)


def main():
    ap = argparse.ArgumentParser('sionna_har v1/v2 涉及房间 env_pc 导出')
    ap.add_argument('--v2', action='store_true',
                    help='收集 sionna_har_dataset_v2 窗口索引的房间（缺省 = v1 HAR 区）')
    ap.add_argument('--limit', type=int, default=0, help='只导前 N 间（冒烟）')
    ap.add_argument('--start', type=int, default=0, help='房间列表起点（分片并行用）')
    ap.add_argument('--num', type=int, default=0, help='本片处理间数（0=到末尾）')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    from sionna_gen.config import GenConfig
    from sionna_gen.pointcloud_exporter import export_env_pc
    cfg = GenConfig()          # 默认 40960/2048/不含房顶/seed_base 3407（量产同款）

    rooms_all = v2_rooms() if args.v2 else har_rooms()
    rooms = rooms_all
    if args.limit:
        rooms = rooms[:args.limit]
    rooms = rooms[args.start: args.start + args.num if args.num else None]
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'房间清单共 {len(rooms_all)} 间，本次处理 {len(rooms)} 间 -> {OUT_DIR}')
    n_done = n_skip = 0
    for rid in rooms:
        out_path = os.path.join(OUT_DIR, f'scene_{rid}.npz')
        if os.path.exists(out_path) and not args.overwrite:
            n_skip += 1
            continue
        scene_dir = os.path.join(SCENE_LIB, f'scene_{rid}')
        n_full, n_faces = export_env_pc(scene_dir, out_path, cfg, rid)
        n_done += 1
        print(f'scene_{rid}: {n_full} pts / {n_faces} faces')
    print(f'done: exported {n_done}, skipped {n_skip}')


if __name__ == '__main__':
    main()

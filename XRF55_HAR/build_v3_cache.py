"""build_v3_cache.py — v3 语料派生缓存（rx01 / rx07）（D89 训练机适配 + α 扩展）。

背景：v3 csi.npz = (T,7,4,256) c64 约 32MB/生产、Deflate 解压 0.27s/生产。
训练按 v2 的随机 shuffle 协议时每 batch（64 窗）会碰 ~64 个生产 → I/O 主导
（~15s/step 不可行）。本脚本一次性把所需 RX 切片存为未压缩 .npy，训练用
mmap 切片读（/mnt 页缓存可常驻）。

两种规格（--rx）：
  --rx 2  → rx01_cache：csi[:, :2] (T,2,4,256) c64，~34.4GB（既有约定，D89）
  --rx 7  → rx07_cache：csi[:, :7] (T,7,4,256) c64，~120GB（α-1 全 RX 用）
存放：sionna_har_dataset_v3/<cache_dir>/（数据集所在 /mnt 盘；只新增派生
子目录）+ _cache_meta.json。
语义：与直接读 csi.npz 后取 [:rx] 逐位一致（只做切片，无任何变换）。

用法（XRF55_HAR/ 下）：
  python build_v3_cache.py --rx 2 [--workers 8] [--verify-only]
  python build_v3_cache.py --rx 7 --workers 8
"""
import argparse
import glob
import json
import os
import time
from functools import partial
from multiprocessing import Pool

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))            # XRF55_HAR
ROOT = os.path.dirname(REPO)
PROD_DIR = os.path.join(ROOT, 'sionna_har_dataset_v3', 'productions')
V3_ROOT = os.path.join(ROOT, 'sionna_har_dataset_v3')


def cache_dir_of(rx):
    return os.path.join(V3_ROOT, 'rx01_cache' if rx == 2 else 'rx07_cache')


def _convert(prod_path, rx=2):
    "单生产：csi.npz → csi[:, :rx] → prod_XXXXX.npy。返回 (prod, shape, ok, err)。"
    prod = int(os.path.basename(os.path.dirname(prod_path)).split('_')[-1])
    cache_dir = cache_dir_of(rx)
    out = os.path.join(cache_dir, f'prod_{prod:05d}.npy')
    try:
        with np.load(prod_path) as f:
            csi = np.asarray(f['csi'])
        assert csi.ndim == 4 and csi.shape[1] >= rx, csi.shape
        arr = np.ascontiguousarray(csi[:, :rx])
        if os.path.exists(out):
            try:
                old = np.load(out, mmap_mode='r')
                if old.shape == arr.shape and old.dtype == arr.dtype:
                    return prod, arr.shape, True, 'skip'
            except Exception:
                pass
        np.save(out, arr)
        return prod, arr.shape, True, ''
    except Exception as e:                                    # noqa: BLE001
        return prod, None, False, repr(e)


def main():
    ap = argparse.ArgumentParser('v3 rx 缓存构建')
    ap.add_argument('--rx', type=int, default=2, choices=[2, 7],
                    help='保留的 RX 数（2→rx01_cache；7→rx07_cache）')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--verify-only', action='store_true')
    args = ap.parse_args()
    rx = args.rx
    cache_dir = cache_dir_of(rx)

    prod_paths = sorted(glob.glob(os.path.join(PROD_DIR, 'prod_*', 'csi.npz')))
    print(f'生产 {len(prod_paths)} 个 -> 缓存 {cache_dir}（保留 {rx} RX）')
    os.makedirs(cache_dir, exist_ok=True)

    t0 = time.time()
    if not args.verify_only:
        fn = partial(_convert, rx=rx)
        with Pool(args.workers) as pool:
            n_ok = n_skip = n_bad = 0
            for prod, shape, ok, err in pool.imap_unordered(fn, prod_paths,
                                                            chunksize=8):
                if ok:
                    n_ok += 1
                    n_skip += int(err == 'skip')
                else:
                    n_bad += 1
                    print(f'[fail] prod_{prod:05d}: {err}')
        print(f'转换完成: ok {n_ok} (skip {n_skip}) / bad {n_bad} '
              f'| {time.time() - t0:.1f}s')
        with open(os.path.join(cache_dir, '_cache_meta.json'), 'w') as f:
            json.dump({
                'source': 'sionna_har_dataset_v3/productions/prod_*/csi.npz',
                'field': f'csi[:, :{rx}] → (T, {rx}, 4, 256) complex64，未压缩 .npy',
                'note': '只做 RX 切片，无任何变换；与直接读 csi.npz 取 [:rx] '
                        '逐位一致；派生缓存，非生成机产物',
                'n_files': n_ok, 'built_by': 'XRF55_HAR/build_v3_cache.py',
                'built_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            }, f, ensure_ascii=False, indent=1)

    # ---- 校验：数量 / 形状 / 抽样一致（与源 npz 逐位对比）
    files = sorted(glob.glob(os.path.join(cache_dir, 'prod_*.npy')))
    print(f'缓存文件数: {len(files)} (期望 {len(prod_paths)})')
    rng = np.random.RandomState(0)
    sample = [files[i] for i in rng.choice(len(files), min(3, len(files)),
                                            replace=False)]
    for f in sample:
        prod = int(os.path.basename(f).split('_')[1].split('.')[0])
        c = np.load(f, mmap_mode='r')
        with np.load(os.path.join(PROD_DIR, f'prod_{prod:05d}', 'csi.npz')) as z:
            a = np.asarray(z['csi'])[:, :rx]
        same = np.array_equal(np.asarray(c), a)
        print(f'  prod_{prod:05d}: cache {c.shape} {c.dtype} | 与源逐位一致 {same}')
        assert same, f'prod_{prod:05d} 缓存不一致'
    tot = sum(os.path.getsize(f) for f in files) / 1e9
    print(f'总大小 {tot:.1f} GB')


if __name__ == '__main__':
    main()

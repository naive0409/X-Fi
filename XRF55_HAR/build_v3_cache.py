"""build_v3_cache.py — v3 语料 rx01 派生缓存（D89 训练机适配）。

背景：v3 csi.npz = (T,7,4,256) c64 约 32MB/生产、Deflate 解压 0.27s/生产。
训练按 v2 的随机 shuffle 协议时每 batch（64 窗）会碰 ~64 个生产 → I/O 主导
（~15s/step 不可行）。本脚本一次性为每个生产抽出 rx0+rx1 切片
(csi[:, :2] → (T,2,4,256) c64) 存为未压缩 .npy，训练用 mmap 切片读
（4.9MB/窗，/mnt 页缓存可常驻）。

存放：sionna_har_dataset_v3/rx01_cache/（数据集所在 /mnt 盘，580G 可用；
只新增此派生子目录，不改原始文件）+ _cache_meta.json。
语义：与直接读 csi.npz 后取 [:2] 逐位一致（只做切片，无任何变换）。

用法（XRF55_HAR/ 下）：
  python build_v3_cache.py [--workers 8] [--verify-only]
"""
import argparse
import glob
import json
import os
import time
from multiprocessing import Pool

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))            # XRF55_HAR
ROOT = os.path.dirname(REPO)
PROD_DIR = os.path.join(ROOT, 'sionna_har_dataset_v3', 'productions')
CACHE_DIR = os.path.join(ROOT, 'sionna_har_dataset_v3', 'rx01_cache')
N_RX_KEEP = 2


def _convert(prod_path):
    "单生产：csi.npz → csi[:, :2] → prod_XXXXX.npy。返回 (prod, shape, ok, err)。"
    prod = int(os.path.basename(os.path.dirname(prod_path)).split('_')[-1])
    out = os.path.join(CACHE_DIR, f'prod_{prod:05d}.npy')
    try:
        with np.load(prod_path) as f:
            csi = np.asarray(f['csi'])
        assert csi.ndim == 4 and csi.shape[1] >= N_RX_KEEP, csi.shape
        arr = np.ascontiguousarray(csi[:, :N_RX_KEEP])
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
    ap = argparse.ArgumentParser('v3 rx01 缓存构建')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--verify-only', action='store_true')
    args = ap.parse_args()

    prod_paths = sorted(glob.glob(os.path.join(PROD_DIR, 'prod_*', 'csi.npz')))
    print(f'生产 {len(prod_paths)} 个 -> 缓存 {CACHE_DIR}')
    os.makedirs(CACHE_DIR, exist_ok=True)

    t0 = time.time()
    if not args.verify_only:
        with Pool(args.workers) as pool:
            n_ok = n_skip = n_bad = 0
            for prod, shape, ok, err in pool.imap_unordered(_convert, prod_paths,
                                                            chunksize=8):
                if ok:
                    n_ok += 1
                    n_skip += int(err == 'skip')
                else:
                    n_bad += 1
                    print(f'[fail] prod_{prod:05d}: {err}')
        print(f'转换完成: ok {n_ok} (skip {n_skip}) / bad {n_bad} '
              f'| {time.time() - t0:.1f}s')
        with open(os.path.join(CACHE_DIR, '_cache_meta.json'), 'w') as f:
            json.dump({
                'source': 'sionna_har_dataset_v3/productions/prod_*/csi.npz',
                'field': 'csi[:, :2] → (T, 2, 4, 256) complex64，未压缩 .npy',
                'note': '只做 RX 切片（rx0+rx1），无任何变换；与直接读 csi.npz '
                        '取 [:2] 逐位一致；派生缓存，非生成机产物',
                'n_files': n_ok, 'built_by': 'XRF55_HAR/build_v3_cache.py',
                'built_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            }, f, ensure_ascii=False, indent=1)

    # ---- 校验：数量 / 形状 / 抽样一致（与源 npz 逐位对比）
    files = sorted(glob.glob(os.path.join(CACHE_DIR, 'prod_*.npy')))
    print(f'缓存文件数: {len(files)} (期望 {len(prod_paths)})')
    rng = np.random.RandomState(0)
    sample = [files[i] for i in rng.choice(len(files), min(5, len(files)),
                                            replace=False)]
    for f in sample:
        prod = int(os.path.basename(f).split('_')[1].split('.')[0])
        c = np.load(f, mmap_mode='r')
        with np.load(os.path.join(PROD_DIR, f'prod_{prod:05d}', 'csi.npz')) as z:
            a = np.asarray(z['csi'])[:, :N_RX_KEEP]
        same = np.array_equal(np.asarray(c), a)
        print(f'  prod_{prod:05d}: cache {c.shape} {c.dtype} | 与源逐位一致 {same}')
        assert same, f'prod_{prod:05d} 缓存不一致'
    tot = sum(os.path.getsize(f) for f in files) / 1e9
    print(f'总大小 {tot:.1f} GB')


if __name__ == '__main__':
    main()

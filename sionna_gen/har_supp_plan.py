"""har_supp_plan.py — HAR v3 语料增量补充计划（类 × 环境覆盖均衡，D101）。

目的：typ8 典型类的窗级数量与房间覆盖不均（fall 每生产仅 1 窗且 rooms_per_id=2，
504 窗 vs stand_up 2520 窗）→ 按"目标窗数 − 现有窗数"计算补充生产规格，输出
plan_supp.json（与 har_build --phase produce 兼容：--plan-path 增量消费，
seq_id 从现有最大 +1 续编，不触碰原 plan.json）。

设计要点：
  - 增量安全：只新增 seq_id（现有生产按 spec_fp 断点续跑跳过，不受影响）；
  - 身份/速度/镜像结构沿用原采样矩阵（ids 从现有 meta 抽取）；
  - 房间分层分配：对每类按"该类现有覆盖数升序"循环选实例（room, layout），
    最大化类 × 环境覆盖广度（打破类↔房间绑定是本补充的首要目的）；
  - 每生产窗产经验系数：cycle 类 7 窗/生产，sit 组 ~7 窗/生产（≈2 sit_down
    + 5 stand_up 相位拆分），fall 1 窗/生产。

用法（生成机，sionna 环境）：
  python -m sionna_gen.har_supp_plan \
      --config sionna_gen/har_esp32_v3.yaml \
      --dataset sionna_har_dataset_v3 \
      --out sionna_har_dataset_v3/plan_supp.json
  # 然后 12 worker 并行生产：
  for K in $(seq 0 11); do
    python -m sionna_gen.har_build --config sionna_gen/har_esp32_v3.yaml \
      --phase produce --plan-path sionna_har_dataset_v3/plan_supp.json \
      --worker $K
  done
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

try:                                    # 生成机：与 har_build 共享实现（单一来源）
    from .config import load_har_config
    from .har_build import assign_lpt, estimate_seconds, room_instances
except ImportError:                     # 训练机（无 USD/pxr）：以下函数与
    pass                                # har_build 逐字保持一致——改一处须同步另一处


if 'load_har_config' not in dir():

    def load_har_config(path):
        "与 sionna_gen.config.load_har_config 保持一致（cfg = 属性式命名空间）。"
        import yaml
        from types import SimpleNamespace

        with open(path) as f:
            raw = yaml.safe_load(f)
        return SimpleNamespace(**raw)


if 'room_instances' not in dir():

    def available_rooms(cfg):
        "量产库中实际存在的房间 id 列表（排序）。与 har_build 保持一致。"
        ids = []
        for p in glob.glob(os.path.join(cfg.scene_root, 'scene_*',
                                        'metadata.json')):
            ids.append(int(os.path.basename(os.path.dirname(p)).split('_')[-1]))
        return sorted(ids)

    def room_instances(cfg):
        "布局实例 = n_rooms 房间 × n_layouts 布局。与 har_build 保持一致。"
        rooms = available_rooms(cfg)
        if not rooms:
            raise SystemExit(f'{cfg.scene_root} 下无量产房间')
        rng = np.random.RandomState(cfg.seed_base * 1_000_003)
        room_ids = list(rng.choice(rooms, size=min(cfg.n_rooms, len(rooms)),
                                   replace=False))
        return [{'room': int(r), 'layout': li}
                for r in room_ids for li in range(cfg.n_layouts)]

    def estimate_seconds(spec, cfg):
        "LPT 成本估计。与 har_build 保持一致。"
        n_persons = len(spec['persons']) if spec.get('persons') else 1
        n_bake = int(round(production_bake_s(spec, cfg) * cfg.fps_out))
        return (n_bake * n_persons * 0.15 + 10.0
                + n_bake * 0.004 * n_persons)

    def assign_lpt(specs, n_workers):
        "LPT 负载均衡。与 har_build 保持一致。"
        import heapq
        loads = [(0.0, k) for k in range(max(1, int(n_workers)))]
        heapq.heapify(loads)
        for s in sorted(specs, key=lambda x: -x['est_s']):
            load, k = heapq.heappop(loads)
            s['worker'] = k
            heapq.heappush(loads, (load + s['est_s'], k))


def production_bake_s(spec, cfg):
    "每生产烘焙时长（fall 3s 事件对齐，sit/cycle 6s）。与 har_build 保持一致。"
    if spec.get('group') == 'fall':
        return float(cfg.fall_bake_s)
    return float(cfg.bake_s_cycle)

# 补充目标：窗级数量（typ8 仅均衡不足者；type_keyboard/bend_pickup 不补）
#   yield = 每生产窗数（经验：cycle 7 / sit 组 7（≈2 sit_down + 5 stand_up）/ fall 1）
TARGETS = {
    'fall': 2016,        # 504 → 2016（fall_rooms_per_id 2→8 当量；每生产 1 窗）。
}
# 说明：sit 组不补——每 sit 生产产 ~2 sit_down + ~5 stand_up 窗（相位拆分），
# 补 sit 会把 stand_up 推到 ~3150（反向失衡）；sit_down 残余不衡由训练期
# 类加权/平衡采样处理。YIELD 保留 sit 项供未来按需启用。
SPEEDS = (0.8, 1.0, 1.25)
MIRRORS = (1, 0)
GROUP_OF = {'fall': ('fall', 'fall', 1.0), 'sit_down': ('sit', 'sit_cycle', 2.0)}
SEED = 20260102


def load_meta(dataset_dir):
    "读全部 meta.json → (specs 简表, 每类窗数, 每类房间覆盖, 最大 seq_id, ids)。"
    metas = []
    for p in sorted(glob.glob(os.path.join(dataset_dir, 'productions',
                                           'prod_*', 'meta.json'))):
        with open(p) as f:
            metas.append(json.load(f))
    win_by_class = {}
    rooms_by_class = {}
    prods_by_class = {}
    ids = set()
    max_seq = -1
    for m in metas:
        spec = json.loads(m['spec_fp'])
        sid = spec.get('seq_id', int(os.path.basename(os.path.dirname(p))
                                     .split('_')[1]))
        max_seq = max(max_seq, sid)
        acts = set()
        for w in m.get('windows', []):
            for a in w.get('activities', []):
                acts.add(a)
                win_by_class[a] = win_by_class.get(a, 0) + 1
        room = m.get('room')
        for a in acts:
            rooms_by_class.setdefault(a, set()).add(room)
        for a in acts:
            prods_by_class.setdefault(a, set()).add(sid)
        if m.get('persons'):
            for per in m['persons']:
                ids.add(per['identity'])
    return (metas, win_by_class, {k: len(v) for k, v in rooms_by_class.items()},
            {k: len(v) for k, v in prods_by_class.items()}, max_seq,
            sorted(ids))


def stratified_instance(insts, covered, rng, n):
    "按该类覆盖数升序循环实例（最大化覆盖广度），产出 n 个 (room, layout)。"
    order = sorted(insts, key=lambda i: (covered.get(i['room'], 0),
                                         i['room'], i['layout']))
    out = []
    for k in range(n):
        out.append(dict(order[k % len(order)]))
    return out


def main():
    ap = argparse.ArgumentParser('HAR v3 增量补充计划')
    ap.add_argument('--config', default='sionna_gen/har_esp32_v3.yaml')
    ap.add_argument('--dataset', default='sionna_har_dataset_v3')
    ap.add_argument('--out', default=None)
    ap.add_argument('--seed', type=int, default=SEED)
    args = ap.parse_args()
    cfg = load_har_config(args.config)
    (_, win_by, room_cov, prod_cov, max_seq, ids) = load_meta(args.dataset)
    insts = room_instances(cfg)
    rng = np.random.RandomState(args.seed)
    cov_by_class_room = {}
    for p in sorted(glob.glob(os.path.join(args.dataset, 'productions',
                                           'prod_*', 'meta.json'))):
        with open(p) as f:
            m = json.load(f)
        spec = json.loads(m['spec_fp'])
        acts = {a for w in m.get('windows', []) for a in w.get('activities', [])}
        for a in acts:
            cov_by_class_room.setdefault(a, {}).setdefault(m.get('room'), 0)
            cov_by_class_room[a][m.get('room')] += 1

    specs = []
    next_seq = max_seq + 1
    for class_name, target in TARGETS.items():
        cur = win_by.get(class_name, 0)
        deficit = max(0, int(round(target - cur)))
        if deficit <= 0:
            print(f'{class_name}: 现有 {cur} 窗 ≥ 目标 {target}，跳过')
            continue
        group, activity, yield_per = GROUP_OF[class_name]
        n_prods = int(np.ceil(deficit / yield_per))
        combos = len(ids) * len(SPEEDS) * len(MIRRORS)
        k_extra = int(np.ceil(n_prods / combos))
        cov = cov_by_class_room.get(class_name, {})
        inst_pool = stratified_instance(insts, cov, rng,
                                        k_extra * combos + len(insts))
        print(f'{class_name}: {cur} → {target} 窗（缺 {deficit}），'
              f'补充 {n_prods} 生产（每身份×速度×镜像 +{k_extra} 实例）')
        made = 0
        ki = 0
        for ident in ids:
            for speed in SPEEDS:
                for mir in MIRRORS:
                    for _ in range(k_extra):
                        if made >= n_prods:
                            break
                        inst = inst_pool[ki % len(inst_pool)]
                        ki += 1
                        tier = str(rng.choice(['strong', 'mid', 'weak'],
                                              p=list(cfg.tier_probs)))
                        specs.append({
                            'group': group, 'activity': activity,
                            'identity': ident, 'speed': float(speed),
                            'mirror': int(mir), 'room': inst['room'],
                            'layout': inst['layout'], 'tier': tier,
                            'seq_id': next_seq})
                        next_seq += 1
                        made += 1
                    if made >= n_prods:
                        break
                if made >= n_prods:
                    break
            if made >= n_prods:
                break
    if not specs:
        print('无补充需求')
        return
    for s in specs:
        s['est_s'] = estimate_seconds(s, cfg)
    assign_lpt(specs, cfg.workers)
    out = args.out or os.path.join(cfg.out_root, 'plan_supp.json')
    with open(out, 'w') as f:
        json.dump(specs, f, ensure_ascii=False, indent=1)
    # 统计
    by_group = {}
    for s in specs:
        by_group[(s['group'], s['activity'])] = \
            by_group.get((s['group'], s['activity']), 0) + 1
    est = sum(s['est_s'] for s in specs)
    loads = {}
    for s in specs:
        loads[s['worker']] = loads.get(s['worker'], 0.0) + s['est_s']
    print(f'补充计划 -> {out}：{len(specs)} 生产（seq_id '
          f'{specs[0]["seq_id"]}..{specs[-1]["seq_id"]}）')
    for (g, a), n in sorted(by_group.items()):
        print(f'  {g:6s} {a:14s} {n}')
    print(f'估计总成本 {est / 3600:.1f} h；LPT worker 负载 '
          f'min {min(loads.values()) / 3600:.1f}h / '
          f'max {max(loads.values()) / 3600:.1f}h（{cfg.workers} 进程）')


if __name__ == '__main__':
    main()

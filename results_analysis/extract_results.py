"""extract_results.py — 从 har_eval_results/*/results.json 提取混淆矩阵与逐类数据。

用法（xfi 环境）：conda run -n xfi python extract_results.py
产物：all_runs_confmat.json（每臂 accuracy/macro/per_class/confusion_matrix/来源 run 列表）
"""
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))          # results_analysis/
RUNS = os.path.join(REPO, '..', 'XRF55_HAR', 'har_eval_results')

# 臂定义：显示名 → 参与池化的 run 列表（2seed 臂 = 两 run 混淆矩阵求和）
ARMS = {
    # ---- prod（见过场景）
    'prod_none': ['HAR95_prod_none'],
    'prod_none_det': ['HAR96_none'],
    'prod_pc': ['HAR95_prod_pc'],
    'prod_pc_det': ['HAR96_pc'],
    'prod_onehot': ['HAR95_prod_onehot'],
    'prod_pc_tx_2s': ['HAR95_prod_pc_tx', 'HAR95_prod_pc_tx_s2'],
    'prod_mat6': ['HAR95_prod_mat6'],
    'prod_mat7': ['HAR95_prod_mat7'],
    'prod_mat8_2s': ['HAR95_prod_mat8', 'HAR95_prod_mat8_s2'],
    'prod_pc_map': ['HAR96_pc_map'],
    'prod_none_map': ['HAR96_none_map'],
    'prod_pc_ctr': ['HAR96_pc_ctr'],
    'prod_pctx_ctr': ['HAR96_pctx_ctr'],
    'prod_gnn': ['HAR96_gnn'],
    'prod_gnn_ctr': ['HAR96_gnn_ctr'],
    'prod_mat8_ctr': ['HAR96_mat8_ctr'],
    'prod_pc_ctr01': ['HAR96_pc_ctr01'],
    'prod_pc_ctr05': ['HAR96_pc_ctr05'],
    'prod_aug_pc': ['HAR95aug_prod_pc'],
    'prod_aug_mat8': ['HAR95aug_prod_mat8'],
    'prod_aug_pc_tx': ['HAR95aug_prod_pc_tx'],
    # ---- room（未见场景）
    'room_none': ['HAR95_room_none'],
    'room_none_det': ['HAR96_room_none'],
    'room_pc': ['HAR95_room_pc'],
    'room_pc_det': ['HAR96_room_pc'],
    'room_onehot': ['HAR95_room_onehot'],
    'room_pc_tx_2s': ['HAR95_room_pc_tx', 'HAR95_room_pc_tx_s2'],
    'room_mat6': ['HAR95_room_mat6'],
    'room_mat7': ['HAR95_room_mat7'],
    'room_mat8_2s': ['HAR95_room_mat8', 'HAR95_room_mat8_s2'],
    'room_mat8_det': ['HAR96_room_mat8'],
    'room_pc_map': ['HAR96_room_pc_map'],
    'room_none_map': ['HAR96_room_none_map'],
    'room_pc_ctr': ['HAR96_room_pc_ctr'],
    'room_pctx_ctr': ['HAR96_room_pctx_ctr'],
    'room_gnn': ['HAR96_room_gnn'],
    'room_gnn_ctr': ['HAR96_room_gnn_ctr'],
    'room_mat8_ctr': ['HAR96_room_mat8_ctr'],
    'room_aug_mat8': ['HAR95aug_room_mat8'],
    'room_aug_pc_tx': ['HAR95aug_room_pc_tx'],
}


def pool(runs):
    "多 run 池化：混淆矩阵求和、accuracy/per_class 按样本数加权、macro 重算。"
    cms, accs, pcs, ns = [], [], [], []
    for run in runs:
        p = os.path.join(RUNS, run, 'results.json')
        if not os.path.exists(p):
            return None
        r = json.load(open(p))
        cms.append(np.array(r['confusion_matrix'], dtype=np.float64))
        accs.append(r['accuracy'])
        pcs.append(r['per_class_acc'])
        ns.append(int(r['n_test']))
    cm = np.sum(cms, axis=0)                               # 池化混淆矩阵
    n = int(cm.sum())
    acc = float(np.trace(cm) / n)
    per = {c: float(cm[i, i] / cm[i].sum()) for i, c in enumerate(pcs[0])}
    macro = float(np.mean(list(per.values())))
    return {'runs': runs, 'n_test': n, 'accuracy': acc, 'macro_acc': macro,
            'per_class_acc': per, 'confusion_matrix': cm.tolist(),
            'run_accuracy': accs}


def main():
    out = {'class_names': None, 'arms': {}}
    missing = []
    for name, runs in ARMS.items():
        r = pool(runs)
        if r is None:
            missing.append(name)
            continue
        if out['class_names'] is None:
            p0 = os.path.join(RUNS, runs[0], 'results.json')
            out['class_names'] = json.load(open(p0))['class_names']
        out['arms'][name] = r
    with open(os.path.join(REPO, 'all_runs_confmat.json'), 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f'arms 提取 {len(out["arms"])}/{len(ARMS)}；缺失 {missing}')
    cn = out['class_names']
    print('类别：', cn)
    for name in ('prod_none_det', 'prod_pc_det', 'prod_pc_ctr', 'prod_gnn',
                 'room_none_det', 'room_pc_det', 'room_none_map'):
        a = out['arms'].get(name)
        if a:
            print(f'  {name:16s} acc {a["accuracy"]:.4f} macro {a["macro_acc"]:.4f}')


if __name__ == '__main__':
    main()

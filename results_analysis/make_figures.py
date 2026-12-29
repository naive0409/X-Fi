"""make_figures.py — 混淆矩阵/逐类Δ/混淆转移 图（llm4cp 环境，有 matplotlib+CJK 字体）。

用法：/home/ubuntu/users/wr/miniconda3/envs/llm4cp/bin/python make_figures.py
输入：all_runs_confmat.json + perclass_delta.json（extract_results.py 产物）
输出：figs/*.png
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, 'figs')
os.makedirs(FIGS, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['AR PL UKai CN', 'Noto Sans CJK JP',
                                   'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

d = json.load(open(os.path.join(HERE, 'all_runs_confmat.json')))
pcd = json.load(open(os.path.join(HERE, 'perclass_delta.json')))
CN = d['class_names']
SHORT = {'walk': '行走', 'walk_slow': '慢走', 'jog': '慢跑',
         'stand_idle': '站立', 'wave': '挥手', 'type_keyboard': '打字',
         'sit_down': '坐下', 'stand_up': '起身', 'fall': '跌倒',
         'bend_pickup': '弯腰拾物'}
CN_CN = [SHORT[c] for c in CN]


def cm_norm(arm):
    cm = np.array(d['arms'][arm]['confusion_matrix'], dtype=np.float64)
    return cm / cm.sum(axis=1, keepdims=True) * 100


def draw_cm(ax, arm, title):
    m = cm_norm(arm)
    im = ax.imshow(m, cmap='Blues', vmin=0, vmax=100)
    for i in range(len(CN)):
        for j in range(len(CN)):
            v = m[i, j]
            ax.text(j, i, f'{v:.0f}', ha='center', va='center',
                    fontsize=6, color='white' if v > 55 else '#333333')
    acc = d['arms'][arm]['accuracy']
    ax.set_title(f'{title}\nacc={acc:.3f}', fontsize=9)
    ax.set_xticks(range(len(CN)))
    ax.set_xticklabels(CN_CN, rotation=45, ha='right', fontsize=6.5)
    ax.set_yticks(range(len(CN)))
    ax.set_yticklabels(CN_CN, fontsize=6.5)


def grid(arms, fname, suptitle):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for ax, (arm, title) in zip(axes.flat, arms):
        draw_cm(ax, arm, title)
    fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    p = os.path.join(FIGS, fname)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print('saved', p)


# ---- 图1/2：混淆矩阵网格
grid([('prod_none_det', 'none 基线(确定性)'), ('prod_pc_det', '普通点云 pc'),
      ('prod_mat8_2s', 'mat8 (2seed池化)'),
      ('prod_none_map', '仅辐射图 none_map'), ('prod_pc_ctr', 'pc+对比对齐 C5'),
      ('prod_gnn', 'Delaunay GNN C6')],
     'fig_cm_prod.png', '表1 · 见过场景（prod）混淆矩阵（行=真值，列=预测，单元格=行归一化%）')

grid([('room_none_det', 'none 基线(确定性)'), ('room_pc_det', '普通点云 pc'),
      ('room_mat8_det', 'mat8 (确定性)'),
      ('room_none_map', '仅辐射图 none_map'), ('room_pc_ctr', 'pc+对比对齐 C5'),
      ('room_pc_tx_2s', 'pc_tx (2seed池化)')],
     'fig_cm_room.png', '表2 · 未见场景（room）混淆矩阵（行=真值，列=预测，单元格=行归一化%）')


# ---- 图3：环境臂均值 − none 差分热力图（prod/room）
def diff_matrix(split):
    none = np.array(d['arms'][f'{split}_none_det']['confusion_matrix'],
                    dtype=np.float64)
    none = none / none.sum(axis=1, keepdims=True) * 100
    sets = {'prod': 'prod', 'room': 'room'}[split]
    keys = json.load(open(os.path.join(HERE, 'perclass_delta.json')))  # noqa
    envs = {'prod': ['prod_pc', 'prod_onehot', 'prod_pc_tx_2s', 'prod_mat6',
                     'prod_mat7', 'prod_mat8_2s', 'prod_pc_map',
                     'prod_none_map', 'prod_pc_ctr', 'prod_gnn'],
            'room': ['room_pc', 'room_onehot', 'room_pc_tx_2s', 'room_mat6',
                     'room_mat7', 'room_mat8_2s', 'room_pc_map',
                     'room_none_map', 'room_pc_ctr', 'room_gnn']}[split]
    mats = []
    for a in envs:
        m = np.array(d['arms'][a]['confusion_matrix'], dtype=np.float64)
        mats.append(m / m.sum(axis=1, keepdims=True) * 100)
    return np.mean(mats, axis=0) - none


fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for ax, split, ttl in zip(axes, ['prod', 'room'],
                          ['见过场景 prod：环境臂均值 - none',
                           '未见场景 room：环境臂均值 - none']):
    dif = diff_matrix(split)
    im = ax.imshow(dif, cmap='RdBu_r', vmin=-12, vmax=12)
    for i in range(len(CN)):
        for j in range(len(CN)):
            ax.text(j, i, f'{dif[i,j]:+.1f}', ha='center', va='center',
                    fontsize=6.5,
                    color='white' if abs(dif[i, j]) > 7 else '#333333')
    ax.set_xticks(range(len(CN)))
    ax.set_xticklabels(CN_CN, rotation=45, ha='right', fontsize=7)
    ax.set_yticks(range(len(CN)))
    ax.set_yticklabels(CN_CN, fontsize=7)
    ax.set_title(ttl, fontsize=11)
    ax.set_xlabel('预测类别', fontsize=9)
    ax.set_ylabel('真值类别', fontsize=9)
fig.colorbar(im, ax=axes, shrink=0.8, label='行归一化率变化 (pp)')
p = os.path.join(FIGS, 'fig_cm_diff.png')
fig.savefig(p, dpi=150, bbox_inches='tight')
plt.close(fig)
print('saved', p)


# ---- 图4：逐类平均 Δ（prod vs room 分组柱 + 方向一致率标注）
pcd_keys = {'prod': 'prod', 'room': 'room'}
fig, ax = plt.subplots(figsize=(13, 6))
x = np.arange(len(CN))
w = 0.38
for k, (split, color) in enumerate([('prod', '#4C72B0'), ('room', '#DD8452')]):
    vals = [pcd[split][c]['mean'] for c in CN]
    bars = ax.bar(x + (k - 0.5) * w, vals, w, label=split, color=color,
                  alpha=0.9)
    for b, c in zip(bars, CN):
        n_pos = pcd[split][c]['pos']
        n_neg = pcd[split][c]['neg']
        n = pcd[split][c]['n']
        y = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, y + (0.25 if y >= 0 else -0.55),
                f'{n_pos}↑{n_neg}↓/{n}', ha='center', fontsize=6.5)
ax.axhline(0, color='#555555', lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(CN_CN, fontsize=10)
ax.set_ylabel('环境臂平均 Δ 正确率 (pp, 相对同 split none)')
ax.set_title('逐类环境条件化增益（10 环境臂均值；标注 = 方向一致臂数 ↑/↓/总）')
ax.legend()
p = os.path.join(FIGS, 'fig_perclass_delta.png')
fig.savefig(p, dpi=150)
plt.close(fig)
print('saved', p)


# ---- 图5：seen vs unseen 散点（逐类 meanΔ）
fig, ax = plt.subplots(figsize=(8, 8))
for c in CN:
    xx, yy = pcd['prod'][c]['mean'], pcd['room'][c]['mean']
    ax.scatter(xx, yy, s=90, color='#4C72B0', edgecolor='k', zorder=3)
    ax.annotate(SHORT[c], (xx, yy), textcoords='offset points',
                xytext=(8, 4), fontsize=10)
lim = 9
ax.plot([-lim, lim], [-lim, lim], 'k--', lw=0.8, alpha=0.5)
ax.axhline(0, color='#999999', lw=0.7)
ax.axvline(0, color='#999999', lw=0.7)
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
ax.set_xlabel('见过场景 prod 逐类平均 Δ (pp)')
ax.set_ylabel('未见场景 room 逐类平均 Δ (pp)')
ax.set_title('逐类环境增益：见过 vs 未见（10 环境臂均值）\n'
             '右上=两域皆正 左下=两域皆负 右下=seen正/unseen负')
p = os.path.join(FIGS, 'fig_seen_vs_unseen.png')
fig.savefig(p, dpi=150)
plt.close(fig)
print('saved', p)


# ---- 图6：混淆转移（bend/walk 行分布：none vs 环境臂均值）
def row_profile(split, arm, cls):
    cm = np.array(d['arms'][arm]['confusion_matrix'], dtype=np.float64)
    i = CN.index(cls)
    return cm[i] / cm[i].sum() * 100


envs_prod = ['prod_pc', 'prod_onehot', 'prod_pc_tx_2s', 'prod_mat6',
             'prod_mat7', 'prod_mat8_2s', 'prod_pc_map', 'prod_none_map',
             'prod_pc_ctr', 'prod_gnn']
envs_room = ['room_pc', 'room_onehot', 'room_pc_tx_2s', 'room_mat6',
             'room_mat7', 'room_mat8_2s', 'room_pc_map', 'room_none_map',
             'room_pc_ctr', 'room_gnn']
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
xx = np.arange(len(CN))
for row, cls in enumerate(['bend_pickup', 'walk']):
    for col, split in enumerate(['prod', 'room']):
        ax = axes[row][col]
        nk = f'{split}_none_det'
        base = row_profile(split, nk, cls)
        envm = np.mean([row_profile(split, a, cls) for a in
                        (envs_prod if split == 'prod' else envs_room)],
                       axis=0)
        ax.bar(xx - 0.2, base, 0.4, label='none 基线', color='#4C72B0',
               alpha=0.9)
        ax.bar(xx + 0.2, envm, 0.4, label='环境臂均值', color='#DD8452',
               alpha=0.9)
        ax.set_xticks(xx)
        ax.set_xticklabels(CN_CN, rotation=45, ha='right', fontsize=7)
        ax.set_title(f'{SHORT[cls]} 行分布（{split}）', fontsize=10)
        if col == 0:
            ax.set_ylabel('行归一化率 %', fontsize=9)
        if row == 0 and col == 0:
            ax.legend(fontsize=9)
fig.suptitle('混淆转移：弯腰拾物 / 行行 的真值行在环境臂下的去向变化', fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.95))
p = os.path.join(FIGS, 'fig_confusion_transfer.png')
fig.savefig(p, dpi=150)
plt.close(fig)
print('saved', p)

print('全部图完成 ->', FIGS)

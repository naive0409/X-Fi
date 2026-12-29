"""make_figures2.py — loss-vs-acc 散点 + 分类法合并增益柱状（llm4cp 环境）。

输入：taxonomy_results.json（taxonomy_loss_analysis.py 产物）
输出：figs/fig_loss_acc_prod.png, fig_loss_acc_room.png, fig_taxonomy_gain.png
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

d = json.load(open(os.path.join(HERE, 'taxonomy_results.json')))
CN_CN = ['行走', '慢走', '慢跑', '站立', '挥手', '打字', '坐下', '起身',
         '跌倒', '弯腰拾物']

# 各 split 的展示臂（标签, arm 键, 颜色组 det/aug）
SHOW = {
    'prod': [('none', 'B_none', '#4C72B0'), ('pc', 'B_pc', '#4C72B0'),
             ('C3 pc_map', 'B_C3_pc_map', '#55A868'),
             ('C3b none_map', 'B_C3b_none_map', '#55A868'),
             ('C5 pc_ctr', 'B_C5_pc_ctr', '#C44E52'),
             ('C6 gnn', 'B_C6_gnn', '#8172B2'),
             ('mat8', 'A_mat8', '#CCB974'),
             ('mat8+ctr', 'B_mat8_ctr', '#CCB974')],
    'room': [('none', 'B_none', '#4C72B0'), ('pc', 'B_pc', '#4C72B0'),
             ('C3 pc_map', 'B_C3_pc_map', '#55A868'),
             ('C3b none_map', 'B_C3b_none_map', '#55A868'),
             ('C5 pc_ctr', 'B_C5_pc_ctr', '#C44E52'),
             ('C6 gnn', 'B_C6_gnn', '#8172B2'),
             ('mat8', 'B_mat8_det', '#CCB974'),
             ('pc_tx', 'A_pc_tx', '#DA8BC3')],
}


def loss_acc_fig(split):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for col, (ttl, ce_key, acc_key) in enumerate(
            [('测试集 CE loss vs 正确率', 'ce', 'acc'),
             ('训练子样本 CE（记忆探针）vs 正确率', 'val_ce', 'acc')]):
        ax = axes[col]
        for lbl, arm, color in SHOW[split]:
            r = d[split].get(arm)
            if r is None:
                continue
            x, y = r['T10'][ce_key], r['T10'][acc_key]
            ax.scatter(x, y, s=110, color=color, edgecolor='k', zorder=3)
            ax.annotate(lbl, (x, y), textcoords='offset points',
                        xytext=(7, 4), fontsize=9)
        # none 参考线
        b = d[split].get('B_none')
        if b:
            ax.axvline(b['T10'][ce_key], color='#4C72B0', ls='--', lw=0.8,
                       alpha=0.6)
            ax.axhline(b['T10'][acc_key], color='#4C72B0', ls='--', lw=0.8,
                       alpha=0.6)
        ax.set_xlabel(f'{ttl} (T10 交叉熵)', fontsize=10)
        ax.set_ylabel('测试正确率', fontsize=10)
        ax.set_title(f'{split} split', fontsize=11)
    fig.suptitle('loss 与任务性能（每臂一点；虚线 = none 基线；越左上越好）',
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p = os.path.join(FIGS, f'fig_loss_acc_{split}.png')
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print('saved', p)


def taxonomy_gain_fig():
    """条件化增益随分类法粗化的变化：Δacc vs 同节 none，T10/T6/T4/typical7。"""
    tax_names = ['T10', 'T6', 'T4', 'typical7_macro']
    tax_lbl = {'T10': 'T10 原始10类', 'T6': 'T6 合并6类',
               'T4': 'T4 广义4类', 'typical7_macro': '典型7类子集'}
    arms = [('pc', 'B_pc'), ('pc_ctr(C5)', 'B_C5_pc_ctr'),
            ('gnn(C6)', 'B_C6_gnn'), ('none_map(C3b)', 'B_C3b_none_map')]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for col, split in enumerate(['prod', 'room']):
        ax = axes[col]
        base = d[split].get('B_none')
        x = np.arange(len(tax_names))
        w = 0.2
        colors = ['#4C72B0', '#C44E52', '#8172B2', '#55A868']
        for k, (lbl, arm) in enumerate(arms):
            r = d[split].get(arm)
            if r is None or base is None:
                continue
            vals = [100 * (r[t]['acc'] - base[t]['acc'])
                    for t in tax_names[:3]]
            vals.append(100 * (r['typical7_macro']
                               - base['typical7_macro']))
            bars = ax.bar(x + (k - 1.5) * w, vals, w, label=lbl,
                          color=colors[k], alpha=0.9)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2,
                        v + (0.08 if v >= 0 else -0.22), f'{v:+.2f}',
                        ha='center', fontsize=7)
        ax.axhline(0, color='#555555', lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([tax_lbl[t] for t in tax_names], fontsize=10)
        ax.set_ylabel('条件化增益 Δacc (pp, vs 同节 none)', fontsize=10)
        ax.set_title(f'{split} split', fontsize=11)
        if col == 0:
            ax.legend(fontsize=9)
    fig.suptitle('分类法粗化下环境条件化增益的变化（确定性臂；负值臂为非确定对照仅参考）',
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = os.path.join(FIGS, 'fig_taxonomy_gain.png')
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print('saved', p)


loss_acc_fig('prod')
loss_acc_fig('room')
taxonomy_gain_fig()
print('done ->', FIGS)

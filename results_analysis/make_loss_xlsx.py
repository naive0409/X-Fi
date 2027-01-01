"""make_loss_xlsx.py — SSL/CE loss × 性能 汇总表（含逐 epoch 曲线与图）。

两环境分工（本仓库惯例）：
  conda run -n llm4cp python make_loss_xlsx.py figs   # 画图（matplotlib 环境）
  conda run -n xfi    python make_loss_xlsx.py        # 建表（openpyxl 环境）

输入：ce_loss_tvt.json / ssl_loss_tvt/PCv3har*.json / har_loss_curves.json /
      scaling_curves/*.json。
输出：SSL与CE_loss_性能关系.xlsx（5 表）+ figs/fig_har_*.png × 4。

过拟合臂剔除规则（用户约定）：表内保留、画图与统计剔除——
  CE test ≥ 1.2（≈1.3× 正常臂上限）判为过拟合/性能崩坏臂。
"""
import json
import os
import re
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'SSL与CE_loss_性能关系.xlsx')
FIGS = os.path.join(HERE, 'figs')
F_SSL = os.path.join(FIGS, 'fig_har_ssl_curves.png')
F_DEC = os.path.join(FIGS, 'fig_har_ssl_decouple.png')
F_CE_SC = os.path.join(FIGS, 'fig_har_ce_scatter.png')
F_CE_CU = os.path.join(FIGS, 'fig_har_ce_curves.png')

MODE = sys.argv[1] if len(sys.argv) > 1 else 'xlsx'
if MODE == 'figs':                      # ---- 画图模式（需 matplotlib） ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams['font.sans-serif'] = ['AR PL UKai CN', 'Noto Sans CJK JP',
                                       'Noto Sans CJK SC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['mathtext.fontset'] = 'dejavusans'
else:                                   # ---- 建表模式（需 openpyxl） ----
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XlImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from PIL import Image as PILImage
    HDR_FILL = PatternFill('solid', fgColor='D9E1F2')
    HDR_FONT = Font(bold=True)
LBL = {'A_none': 'none（非确定）', 'A_pc': 'pc', 'A_onehot': 'onehot',
       'A_pc_tx': 'pc_tx（2s 集成）', 'A_mat6': 'mat6', 'A_mat7': 'mat7',
       'A_mat8': 'mat8（2s 集成）', 'B_none': 'none（确定性）',
       'B_pc': 'pc（确定性）', 'B_C3_pc_map': 'C3 pc_map',
       'B_C3b_none_map': 'C3b none_map', 'B_C5_pc_ctr': 'C5 pc_ctr',
       'B_pctx_ctr': 'pc_tx+ctr', 'B_C6_gnn': 'gnn(C6)',
       'B_gnn_ctr': 'gnn+ctr', 'B_mat8_ctr': 'mat8+ctr',
       'B_ctr01': 'ctr 0.1', 'B_ctr05': 'ctr 0.5',
       'C_aug_pc': 'aug·pc', 'C_aug_mat8': 'aug·mat8',
       'C_aug_pc_tx': 'aug·pc_tx', 'B_mat8_det': 'mat8（确定性）'}
CE_EXCL_TEST = 1.2                      # 过拟合剔除阈值（CE test）

ce = json.load(open(os.path.join(HERE, 'ce_loss_tvt.json')))
curves = json.load(open(os.path.join(HERE, 'har_loss_curves.json')))
scale = json.load(open(os.path.join(HERE, 'figs', 'scaling_pc.json')))
def norm_scaling(d):
    "scaling_curves(含 rows) / 旧版平铺 两种 schema 归一。"
    if 'rows' in d:
        return {'epochs': [r['epoch'] for r in d['rows']],
                'probe_acc': [r['acc'] for r in d['rows']],
                'probe_macro': [r['macro'] for r in d['rows']]}
    return d


scaling = {}
for tag in ['PCv3har', 'PCv3har_none']:
    p = os.path.join(HERE, 'scaling_curves', f'{tag}_prod.json')
    if os.path.exists(p):
        scaling[tag] = norm_scaling(json.load(open(p)))


def ssl_tvt(tag):
    p = os.path.join(HERE, 'ssl_loss_tvt', f'{tag}.json')
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return {int(re.search(r'epoch_(\d+)', r['snapshot']).group(1)): r
            for r in d['rows'] if 'epoch_' in r['snapshot']}


ssl_pc = ssl_tvt('PCv3har')
ssl_none = ssl_tvt('PCv3har_none')

# 过拟合臂判定（表内保留、画图/统计剔除）
excl = {}
for split in ce:
    excl[split] = {a for a, d in ce[split].items()
                   if d['test_ce'] and d['test_ce'] >= CE_EXCL_TEST}

# pc/none 标度（快照 probe）
sc_pc = scaling.get('PCv3har', scale)
sc_none = scaling.get('PCv3har_none')
ep_acc_pc = dict(zip(sc_pc['epochs'], sc_pc['probe_acc']))
ep_mac_pc = dict(zip(sc_pc['epochs'], sc_pc['probe_macro']))
ep_acc_none = (dict(zip(sc_none['epochs'], sc_none['probe_acc']))
               if sc_none else {})
SSL_SNAPS = [10, 20, 30, 40, 50, 60]


def embed_png(ws, path, anchor, target_w=1000):
    pil = PILImage.open(path)
    w, h = pil.size
    img = XlImage(path)
    img.width, img.height = target_w, int(h * target_w / w)
    ws.add_image(img, anchor)


if MODE == 'figs':
    plain = FuncFormatter(lambda v, _: f'{v:g}')
    nominy = FuncFormatter(lambda v, _: '')

    # ===== 图1：SSL 逐 epoch 曲线（log y）+ 快照 probe acc =====
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    cset = {'PCv3har': ('#1B2A4A', 'pc 预训'), 'PCv3har_none': ('#1B7D46', 'none 预训')}
    for tag, (col, lab) in cset.items():
        d = curves['ssl'].get(tag)
        if not d or not d['epochs']:
            continue
        ax.plot(d['epochs'], d['train'], color=col, lw=1.6,
                label=f'{lab} train')
        ax.plot(d['epochs'], d['val'], color=col, lw=1.2, ls='--',
                label=f'{lab} val')
        for ep, t in d['test_at_snapshot'].items():
            ax.scatter(int(ep), t['loss'], color=col, marker='s', s=28,
                       zorder=3)
        ax.scatter([], [], color=col, marker='s', s=28, label=f'{lab} test(快照)')
    ax.set_xlabel('预训 epoch')
    ax.set_ylabel('SSL loss（JEPA 潜空间 SmoothL1，线性坐标）')
    ax.set_title('SSL loss 逐 epoch：train/val 连续 + test@快照', fontsize=10.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax = axes[1]
    sc_set = [('PCv3har', '#1B2A4A', 'pc 预训（probe）', ep_acc_pc),
              ('PCv3har_none', '#1B7D46', 'none 预训（probe）', ep_acc_none)]
    for tag, col, lab, acc in sc_set:
        if acc:
            ax.plot(sorted(acc), [acc[e] for e in sorted(acc)], marker='o',
                    ms=5, color=col, label=lab)
    ax.set_xlabel('预训 epoch（快照）')
    ax.set_ylabel('下游 probe acc（prod）')
    ax.set_title('probe acc 随预训 epoch 单调饱和', fontsize=10.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.suptitle('SSL loss 曲线与 probe acc 曲线的形状对比（解耦可视化）',
                 fontsize=12)
    fig.tight_layout(pad=2.0)
    fig.savefig(F_SSL, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # ===== 图2：SSL loss ↔ probe acc（log x 散点，标 epoch）=====
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for tag, col, lab in [('PCv3har', '#1B2A4A', 'pc 预训'),
                          ('PCv3har_none', '#1B7D46', 'none 预训')]:
        d = curves['ssl'].get(tag)
        acc = ep_acc_pc if tag == 'PCv3har' else ep_acc_none
        if not d or not acc:
            continue
        xs = [d['test_at_snapshot'][str(e)]['loss'] if str(e) in
              d['test_at_snapshot'] else None for e in sorted(acc)]
        pts = [(x, acc[e], e) for x, e in zip(xs, sorted(acc)) if x]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=1,
                alpha=0.5)
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], color=col, s=55,
                   label=lab, zorder=3)
        for x, y, e in pts:
            ax.annotate(f'ep{e}', (x, y), fontsize=7, xytext=(4, 3),
                        textcoords='offset points')
        sl = spearmanr([p[0] for p in pts], [p[1] for p in pts])
        print(f'{tag}: SSL test loss vs probe acc Spearman {sl[0]:.3f} '
              f'(p={sl[1]:.3f}, n={len(pts)})')
    ax.set_xscale('log')
    ax.xaxis.set_major_formatter(plain)
    ax.xaxis.set_minor_formatter(nominy)
    ax.set_xlabel('SSL test loss（快照重评，log）')
    ax.set_ylabel('下游 probe acc（prod）')
    ax.set_title('SSL loss ↓ 不预示 probe acc ↑（epoch 序号迂回）', fontsize=11)
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout(pad=2.0)
    fig.savefig(F_DEC, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # ===== 图3：CE test ↔ acc 散点（排除过拟合臂；log x）=====
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, split, title in [(axes[0], 'prod', 'prod split'),
                             (axes[1], 'room', 'room split')]:
        inc = [(a, d) for a, d in ce[split].items()
               if a not in excl[split] and d['test_ce']]
        xs = [d['test_ce'] for _, d in inc]
        ys = [d['acc'] for _, d in inc]
        ax.scatter(xs, ys, s=60, color='#1B2A4A', zorder=3)
        for a, d in inc:
            ax.annotate(LBL.get(a, a), (d['test_ce'], d['acc']), fontsize=6.5,
                        xytext=(4, 3), textcoords='offset points')
        sl = spearmanr(xs, ys)
        pe = spearmanr(xs, ys)
        ax.set_title(f'{title}：CE test 与 acc'
                     f'（Spearman ρ={sl[0]:.3f}，p={sl[1]:.1e}，'
                     f'剔除 {len(excl[split])} 过拟合臂）', fontsize=10)
        ax.set_xscale('log')
        ax.xaxis.set_major_formatter(plain)
        ax.xaxis.set_minor_formatter(nominy)
        ax.set_xlabel('CE test（log）')
        ax.set_ylabel('test acc')
        ax.grid(alpha=0.3, which='both')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.suptitle('分类性能随 CE loss 的变化（仅纳入臂；过拟合臂见三口径表）',
                 fontsize=12)
    fig.tight_layout(pad=2.0)
    fig.savefig(F_CE_SC, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # ===== 图4：CE train 逐 epoch 曲线（仅纳入臂；log y）=====
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, split, title in [(axes[0], 'prod', 'prod split'),
                             (axes[1], 'room', 'room split')]:
        for arm, d in sorted(curves['ce'][split].items()):
            if arm in excl[split] or not d['mean']:
                continue
            m = d['mean']
            ax.plot(m['epochs'], m['loss'], lw=1.2, marker='o', ms=2.5,
                    label=LBL.get(arm, arm))
        ax.set_xlabel('训练 epoch')
        ax.set_ylabel('CE train（逐 epoch 均值，线性坐标）')
        ax.set_title(title, fontsize=10.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.5, ncol=2)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.suptitle('CE train loss 逐 epoch（tfevents 合并；C5 含对比项口径不同；'
                 'HAR95aug 无日志缺失）', fontsize=12)
    fig.tight_layout(pad=2.0)
    fig.savefig(F_CE_CU, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('->', F_SSL)
    print('->', F_DEC)
    print('->', F_CE_SC)
    print('->', F_CE_CU)
    sys.exit(0)

# ==================== 建表模式（xfi） ====================
wb = Workbook()

# ===== Sheet1: SSL loss 三口径 × 标度曲线（pc + none）=====
ws = wb.active
ws.title = 'SSL loss-标度曲线'
ws.cell(1, 1, 'SSL loss（JEPA 潜空间 SmoothL1）三口径 × 下游 probe——'
              'PC_v3har（pc 预训）/ PC_v3har_none（none 预训）60ep'
           ).font = Font(bold=True)
ws.cell(2, 1, 'test = 留出 15% 生产窗口（预训从未见过，快照重评）；'
              'probe = 冻结 encoder + 线性头 20ep；'
              '逐 epoch train/val 见下一工作表').font = Font(size=10, italic=True)
hdr = ['预训 epoch', 'pc: SSL train', 'pc: SSL val', 'pc: SSL test',
       'pc: test ev', 'pc: probe acc', 'pc: probe macro',
       'none: SSL val', 'none: SSL test', 'none: probe acc']
for j, h in enumerate(hdr):
    c = ws.cell(4, 1 + j, h)
    c.fill = HDR_FILL
    c.font = HDR_FONT
    c.alignment = Alignment(horizontal='center', wrap_text=True)
cur_pc = curves['ssl']['PCv3har']
cur_none = curves['ssl'].get('PCv3har_none', {})
none_val = dict(zip(cur_none.get('epochs', []),
                    cur_none.get('val', [])))
r = 5
for ep in SSL_SNAPS:
    row_pc = ssl_pc.get(ep) if ssl_pc else None
    ws.cell(r, 1, ep)
    if row_pc:
        ws.cell(r, 2, round(row_pc['train']['loss'], 5))
        ws.cell(r, 3, round(row_pc['val']['loss'], 5))
        ws.cell(r, 4, round(row_pc['test']['loss'], 5))
        ws.cell(r, 5, round(row_pc['test']['ev'], 4))
    ws.cell(r, 6, round(ep_acc_pc.get(ep, 0), 4))
    ws.cell(r, 7, round(ep_mac_pc.get(ep, 0), 4))
    ws.cell(r, 8, round(none_val.get(ep, 0), 5) if none_val.get(ep) else None)
    if ssl_none and ep in ssl_none:
        ws.cell(r, 9, round(ssl_none[ep]['test']['loss'], 5))
    ws.cell(r, 10, round(ep_acc_none.get(ep, 0), 4) if ep_acc_none else None)
    r += 1
none_best = max(ep_acc_none.values()) if ep_acc_none else 0
pc_best = max(ep_acc_pc.values()) if ep_acc_pc else 0
note = ('判读：SSL loss train≈val≈test（无泛化鸿沟）；probe acc 单调升至饱和，'
        '而 SSL val/test loss 非单调（pc: ep10 最低后反弹）——SSL loss ↓ 与 '
        'acc ↑ 不单调对应（散点图见下）。注意：none 预训的快照 probe'
        '（scene_mode=none，与各自预训匹配）反而整体高于 pc 预训'
        f'（best {none_best:.3f} vs {pc_best:.3f}）——条件化 JEPA 预训在 '
        'probe-only 迁移协议下无优势（单预训 run 对比）；而两者 SSL loss '
        '同量级——SSL loss 既不预示迁移 acc，也区分不了预训条件化。')
ws.cell(r, 1, note).font = Font(italic=True)
for j, wd in enumerate([10, 13, 12, 12, 11, 12, 12, 12, 12, 12]):
    ws.column_dimensions[get_column_letter(j + 1)].width = wd
ws.freeze_panes = 'A5'
embed_png(ws, F_SSL, f'A{r + 2}')
embed_png(ws, F_DEC, f'J{r + 2}')

# ===== Sheet2: SSL loss 逐 epoch（train/val 曲线表）=====
ws2 = wb.create_sheet('SSL loss逐epoch')
ws2.cell(1, 1, 'SSL loss 逐 epoch（train_log.csv）：train/val 连续记录；'
               'test 仅在快照 epoch 重评（ssl_loss_tvt.py）').font = Font(bold=True)
ws2.cell(2, 1, 'mat8 预训（PC_v3har_mat8）train_log 为空且无快照——曲线缺失'
               '（未完成预训）；none 的 test 为快照重评').font = Font(size=10, italic=True)
hdr2 = ['epoch', 'pc: train', 'pc: val', 'pc: val ev', 'pc: test@快照',
        'none: train', 'none: val', 'none: val ev', 'none: test@快照']
for j, h in enumerate(hdr2):
    c = ws2.cell(4, 1 + j, h)
    c.fill = HDR_FILL
    c.font = HDR_FONT
    c.alignment = Alignment(horizontal='center', wrap_text=True)
n_ep = max(len(cur_pc['epochs']), len(cur_none.get('epochs', [])))
for i in range(n_ep):
    row = 5 + i
    ep_pc = cur_pc['epochs'][i] if i < len(cur_pc['epochs']) else None
    ep_none = (cur_none['epochs'][i] if i < len(cur_none.get('epochs', []))
               else None)
    ws2.cell(row, 1, ep_pc if ep_pc is not None else ep_none)
    if ep_pc is not None:
        ws2.cell(row, 2, cur_pc['train'][i])
        ws2.cell(row, 3, cur_pc['val'][i])
        ws2.cell(row, 4, cur_pc['val_ev'][i])
        if str(ep_pc) in cur_pc['test_at_snapshot']:
            ws2.cell(row, 5, cur_pc['test_at_snapshot'][str(ep_pc)]['loss'])
    if ep_none is not None:
        ws2.cell(row, 6, cur_none['train'][i])
        ws2.cell(row, 7, cur_none['val'][i])
        ws2.cell(row, 8, cur_none['val_ev'][i])
        if str(ep_none) in cur_none['test_at_snapshot']:
            ws2.cell(row, 9, cur_none['test_at_snapshot'][str(ep_none)]['loss'])
for j, wd in enumerate([8, 11, 11, 11, 12, 11, 11, 11, 12]):
    ws2.column_dimensions[get_column_letter(j + 1)].width = wd
ws2.freeze_panes = 'A5'

# ===== Sheet3: CE loss 三口径（prod/room 各节）+ 纳入标记 =====
ws3 = wb.create_sheet('CE loss-三口径')
ws3.cell(1, 1, 'CE loss（分类交叉熵）train/val/test 三口径——'
               'train=末 epoch 训练集 CE；val=训练窗 10% 子样事后 CE；'
               'test=真测试集 CE').font = Font(bold=True)
ws3.cell(2, 1, f'纳入规则：CE test ≥ {CE_EXCL_TEST} 判过拟合/性能崩坏臂——'
               '表内保留（标"排除"），画图与统计不纳入').font = Font(size=10, italic=True)
r = 4
for split in ['prod', 'room']:
    ws3.cell(r, 1, f'—— {split} split ——').font = Font(bold=True)
    r += 1
    hdr3 = ['臂', 'CE train', 'CE val', 'CE test', 'acc', 'macro', '纳入统计']
    for j, h in enumerate(hdr3):
        c = ws3.cell(r, 1 + j, h)
        c.fill = HDR_FILL
        c.font = HDR_FONT
    r += 1
    for arm, d in sorted(ce[split].items()):
        mark = '排除（过拟合）' if arm in excl[split] else '纳入'
        note_a = ''
        if arm == 'B_C5_pc_ctr' and d['train_ce']:
            note_a = '（train 含对比项）'
        ws3.cell(r, 1, LBL.get(arm, arm) + note_a)
        ws3.cell(r, 2, round(d['train_ce'], 4) if d['train_ce'] else None)
        ws3.cell(r, 3, round(d['val_ce'], 4) if d['val_ce'] else None)
        ws3.cell(r, 4, round(d['test_ce'], 4) if d['test_ce'] else None)
        ws3.cell(r, 5, round(d['acc'], 4) if d['acc'] else None)
        ws3.cell(r, 6, round(d['macro'], 4) if d.get('macro') else None)
        ws3.cell(r, 7, mark)
        r += 1
    r += 1
for j, wd in enumerate([22, 12, 12, 12, 12, 12, 14]):
    ws3.column_dimensions[get_column_letter(j + 1)].width = wd
ws3.freeze_panes = 'A4'

# ===== Sheet4: CE loss 逐 epoch 曲线表（仅纳入臂）=====
ws4 = wb.create_sheet('CE loss逐epoch')
ws4.cell(1, 1, 'CE train loss 逐 epoch（tfevents Loss/train 合并；'
               '同臂多 run 取均值）——仅纳入臂；排除臂见三口径表'
           ).font = Font(bold=True)
ws4.cell(2, 1, 'HAR95aug 无训练日志（曲线缺失）；C5 pc_ctr 的 train 曲线含'
               '对比项（InfoNCE），口径不同仅作趋势参考').font = Font(size=10, italic=True)
inc_arms = {}
r = 4
for split in ['prod', 'room']:
    ws4.cell(r, 1, f'—— {split} split（纳入臂逐 epoch CE train）——'
             ).font = Font(bold=True)
    r += 1
    arms_cur = [a for a in sorted(curves['ce'][split])
                if a not in excl[split] and curves['ce'][split][a]['mean']]
    inc_arms[split] = arms_cur
    hdr4 = ['epoch'] + [LBL.get(a, a) for a in arms_cur]
    for j, h in enumerate(hdr4):
        c = ws4.cell(r, 1 + j, h)
        c.fill = HDR_FILL
        c.font = HDR_FONT
        c.alignment = Alignment(horizontal='center', wrap_text=True)
    r += 1
    n_ep = max(len(curves['ce'][split][a]['mean']['epochs'])
               for a in arms_cur)
    for i in range(n_ep):
        ws4.cell(r, 1, i + 1)
        for j, a in enumerate(arms_cur):
            loss = curves['ce'][split][a]['mean']['loss']
            if i < len(loss) and loss[i] is not None:
                ws4.cell(r, 2 + j, round(loss[i], 4))
        r += 1
    r += 1
ws4.freeze_panes = 'B6'
embed_png(ws4, F_CE_CU, f'A{r + 1}')

# ===== Sheet5: loss↔性能散点（排除过拟合臂）=====
ws5 = wb.create_sheet('CE loss↔性能散点')
ws5.cell(1, 1, '分类性能随 CE loss 的变化（仅纳入臂；log x）——'
               '过拟合臂已剔除后的关系').font = Font(bold=True)
r = 3
stats_lines = []
for split in ['prod', 'room']:
    inc = [(a, d) for a, d in ce[split].items()
           if a not in excl[split] and d['test_ce']]
    xs = [d['test_ce'] for _, d in inc]
    ys = [d['acc'] for _, d in inc]
    sl = spearmanr(xs, ys)
    all_sl = spearmanr([d['test_ce'] for d in ce[split].values() if d['test_ce']],
                       [d['acc'] for d in ce[split].values() if d['test_ce']])
    stats_lines.append(
        f'{split}: 纳入 {len(inc)} 臂（排除 {sorted(excl[split])}）→ '
        f'Spearman ρ={sl[0]:.3f} (p={sl[1]:.1e})；'
        f'若含排除臂 ρ={all_sl[0]:.3f}——剔除后相关性'
        f'{"增强" if abs(sl[0]) > abs(all_sl[0]) else "减弱"}')
    ws5.cell(r, 1, stats_lines[-1]).font = Font(size=10)
    r += 1
embed_png(ws5, F_CE_SC, f'A{r + 2}')

# ===== Sheet6: 要点结论 =====
ws6 = wb.create_sheet('要点结论')
# SSL 统计（快照点）
dec_lines = []
for tag, acc in [('PCv3har', ep_acc_pc), ('PCv3har_none', ep_acc_none)]:
    d = curves['ssl'].get(tag)
    if d and acc:
        pts = [(d['test_at_snapshot'][str(e)]['loss'], acc[e])
               for e in sorted(acc) if str(e) in d['test_at_snapshot']]
        if len(pts) >= 4:
            sl = spearmanr([p[0] for p in pts], [p[1] for p in pts])
            verdict = ('不显著（解耦）' if sl[1] > 0.05 else
                       '显著正向——SSL loss 越高 acc 反而越高（反向指标）')
            dec_lines.append(f'{tag}: ρ={sl[0]:.3f} (p={sl[1]:.3f}, '
                             f'n={len(pts)}) {verdict}')
conclusions = [
    '=== 剔除规则（本次新增）===',
    f'CE test ≥ {CE_EXCL_TEST} 判为过拟合/性能崩坏臂：prod '
    f'{sorted(excl["prod"])}；room {sorted(excl["room"])}。'
    '这些臂在表内保留（三口径表标"排除"），但画图与统计不纳入。',
    '',
    '=== SSL loss（JEPA 潜空间 SmoothL1）===',
    'pc/none 预训各 60ep：train≈val≈test（无泛化鸿沟）；逐 epoch 曲线见'
    '"SSL loss逐epoch"表（train/val 连续，test@快照）。',
    'probe acc 单调升至饱和，而 SSL val/test loss 非单调——快照级相关：'
    f'{"; ".join(dec_lines)}。none 预训上 SSL test loss 随 epoch 单调上升'
    '（0.010→0.020）而 probe acc 同步上升（0.338→0.412）：后期 EMA 目标'
    '表征演化使 loss 数值上行，不代表表征变差。',
    'none 预训的快照 probe（与各自预训匹配的 scene_mode）整体高于 pc 预训'
    f'（best {none_best:.3f} vs {pc_best:.3f}，同配方同种子）——'
    'pc 条件化 JEPA 预训在 probe-only 迁移上无优势甚至略负；'
    'D95/D97 的条件化正增益主要来自下游端环境条件化（pc_tx/mat7 环境臂），'
    '而非 pc 预训编码器本身。两个预训的 SSL loss 同量级——'
    'SSL loss 既不预示迁移 acc，也区分不了预训条件化'
    '（只能作同 run 内趋势参考）。',
    '',
    '=== CE loss（分类交叉熵）===',
    '逐 epoch CE train 曲线（tfevents）显示三类形态：正常臂 0.53→0.3-0.5 缓降；'
    '记忆臂（mat8_ctr/onehot/pctx_ctr）快速跌破 0.1-0.2（记忆训练集）；'
    '对比臂 C5 含对比项口径不可比。',
    '剔除过拟合臂后 CE test ↔ acc 关系：' + ' '.join(stats_lines),
    'CE 与 acc 不完全单调对应（类别不平衡时 CE 受多数类影响）——'
    '但剔除崩坏臂后单调性明显变好。',
    '',
    '=== 通用规律 ===',
    '1. SSL loss 不预示下游 acc：pc 预训上不相关（ρ=0.49 不显著），'
    'none 预训上甚至反向（ρ=0.90，loss 高者 acc 高）——不可用 SSL loss '
    '选快照/预判迁移；',
    '2. CE loss 越低通常 acc 越高（同 objective）——前提是剔除记忆型崩坏臂；',
    '3. 过拟合检测：train CE << test CE（如 mat8_ctr 0.074 vs 1.827）'
    '——逐 epoch 曲线上表现为 train CE 跌破 0.2 的"记忆拐点"；',
    '4. 两种 loss 互补：SSL loss 衡量表征学习进度，CE loss 衡量任务适配程度。',
]
for i, txt in enumerate(conclusions):
    c = ws6.cell(1 + i, 1, txt)
    if txt.startswith('==='):
        c.font = Font(bold=True)
    ws6.column_dimensions['A'].width = 110

wb.save(OUT)
print('->', OUT)

"""make_d100_xlsx.py — D100 typ8+dual 主矩阵汇总（收敛曲线/双评测/逐类）。

输入：har_eval_results/D100_typ8dual_*_e60/results.json + d100_curves/typ8dual_curves.json
输出：D100_typ8_dual_汇总.xlsx + figs/fig_d100_curves.png、figs/fig_d100_delta_unseen.png

两环境分工（本仓库惯例）：
  conda run -n llm4cp python make_d100_xlsx.py figs   # 画图（matplotlib）
  conda run -n xfi    python make_d100_xlsx.py        # 建表（openpyxl）
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
XRF = os.path.join(HERE, '..', 'XRF55_HAR', 'har_eval_results')
CURVES = os.path.join(HERE, 'd100_curves', 'typ8dual_curves.json')
OUT = os.path.join(HERE, 'D100_typ8_dual_汇总.xlsx')
FIGS = os.path.join(HERE, 'figs')
F_CUR = os.path.join(FIGS, 'fig_d100_curves.png')
F_DPC = os.path.join(FIGS, 'fig_d100_delta_unseen.png')

MODE = sys.argv[1] if len(sys.argv) > 1 else 'xlsx'
if MODE == 'figs':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['AR PL UKai CN', 'Noto Sans CJK JP',
                                       'Noto Sans CJK SC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['mathtext.fontset'] = 'dejavusans'
else:
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XlImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from PIL import Image as PILImage
    HDR_FILL = PatternFill('solid', fgColor='D9E1F2')
    HDR_FONT = Font(bold=True)

ARMS = ['none', 'pc', 'pc_tx', 'mat6', 'mat7', 'mat8']
CLR = {'none': '#8C8A84', 'pc': '#1B2A4A', 'pc_tx': '#5B8DB8',
       'mat6': '#1B7D46', 'mat7': '#C0392B', 'mat8': '#D4820A'}

def _load(run):
    p = os.path.join(XRF, run, 'results.json')
    return json.load(open(p)) if os.path.exists(p) else None


res = {k: _load(f'D100_typ8dual_{k}_e60') for k in ARMS}
curves = json.load(open(CURVES))
cur = {k: curves[f'D100_typ8dual_{k}_e60'] for k in ARMS}
classes = res['none']['class_names']
acc_pts = sorted({int(e) for k in ARMS for e in cur[k]['acc']})

if MODE == 'figs':
    # ===== 图1：收敛曲线（seen | unseen；线性坐标）=====
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, key, title in [(axes[0], 'acc', 'test_seen（留房外，房间见过）'),
                           (axes[1], 'accu', 'test_unseen（留出 80 房间）')]:
        for k in ARMS:
            eps = sorted(int(e) for e in cur[k][key])
            eps = [e for e in eps if e > 0]
            ax.plot(eps, [cur[k][key][str(e)] for e in eps], marker='o', ms=3,
                    lw=1.4, color=CLR[k], label=k)
        ax.set_xlabel('训练 epoch（每 5ep 评测一次）')
        ax.set_ylabel('test acc')
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.suptitle('D100 typ8 双评测：训练收敛曲线（har_scratch 60ep cosine；'
                 'ep20 明显欠训练，峰值区 ep30–40）', fontsize=12)
    fig.tight_layout(pad=2.0)
    fig.savefig(F_CUR, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # ===== 图2：Δunseen 逐类（相对 none，分组柱状；线性）=====
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    x = np.arange(len(classes))
    bw = 0.15
    for gi, k in enumerate([a for a in ARMS if a != 'none']):
        dv = [res[k]['test_unseen']['per_class_acc'][c]
              - res['none']['test_unseen']['per_class_acc'][c]
              for c in classes]
        ax.bar(x + (gi - 2) * bw, dv, bw, label=k, color=CLR[k])
    ax.axhline(0, color='#37352F', lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=9)
    ax.set_ylabel('Δ unseen acc（相对 none）')
    ax.set_title('逐类环境条件化增量（test_unseen；mat7 几乎全面为正，'
                 '裸 pc 在 fall/sit_down 上为负）', fontsize=11)
    ax.grid(alpha=0.3, axis='y')
    ax.legend(fontsize=8, ncol=5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout(pad=2.0)
    fig.savefig(F_DPC, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('->', F_CUR)
    print('->', F_DPC)
    sys.exit(0)


def embed_png(ws, path, anchor, target_w=1000):
    pil = PILImage.open(path)
    w, h = pil.size
    img = XlImage(path)
    img.width, img.height = target_w, int(h * target_w / w)
    ws.add_image(img, anchor)


def caption(ws, row, col, text):
    c = ws.cell(row, col, text)
    c.font = Font(size=9, italic=True, color='8C8A84')
    ws.row_dimensions[row].height = 24
    return c


def style_block(ws, r_hdr, c0, c1, n_rows):
    for j in range(c0, c1 + 1):
        c = ws.cell(r_hdr, j)
        c.fill = HDR_FILL
        c.font = HDR_FONT
        c.alignment = Alignment(horizontal='center', wrap_text=True)
    for i in range(n_rows):
        for j in range(c0, c1 + 1):
            ws.cell(r_hdr + 1 + i, j).font = Font(size=10)


wb = Workbook()

# ===== Sheet1: 收敛曲线 =====
ws = wb.active
ws.title = '收敛曲线'
ws.cell(1, 1, 'D100 typ8 双评测：训练收敛曲线（har_scratch，60ep cosine+warmup2，'
              '每 5ep 完整评测 test_seen/test_unseen）').font = Font(bold=True, size=13)
caption(ws, 2, 1, 'ep0 = 预训外随机初始化头的首次评测。峰值区 ep30–40；'
                  'ep45–60 train loss 降至 0.04–0.22（记忆尾巴，acc 轻微回落）——'
                  '旧 20ep 矩阵欠训练（本曲线 ep20 比峰值低 5–11pp）。')
hdr = ['epoch'] + [f'{k}·seen' for k in ARMS] + [f'{k}·unseen' for k in ARMS]
for j, h in enumerate(hdr):
    ws.cell(4, 1 + j, h)
style_block(ws, 4, 1, 1 + len(hdr) - 1, 0)
r = 5
for e in [e for e in acc_pts if e > 0]:
    ws.cell(r, 1, e)
    for j, k in enumerate(ARMS):
        v = cur[k]['acc'].get(str(e))
        ws.cell(r, 2 + j, round(v, 4) if v is not None else None)
        v = cur[k]['accu'].get(str(e))
        ws.cell(r, 2 + len(ARMS) + j, round(v, 4) if v is not None else None)
    r += 1
for row in range(5, r):
    for col in range(2, 2 + 2 * len(ARMS)):
        ws.cell(row, col).number_format = '0.0000'
for j, wd in enumerate([7] + [10] * (2 * len(ARMS))):
    ws.column_dimensions[get_column_letter(j + 1)].width = wd
embed_png(ws, F_CUR, f'A{r + 2}', target_w=1080)

# ===== Sheet2: 双评测指标 =====
ws2 = wb.create_sheet('双评测指标')
ws2.cell(1, 1, 'D100 typ8+dual 主矩阵：同一模型评 test_seen（留房外生产分层留出）'
               '与 test_unseen（留出 80 房间）').font = Font(bold=True, size=13)
caption(ws2, 2, 1, 'typ8 = walk/walk_slow/jog/stand_idle/sit_down/stand_up/fall/wave'
                   '（排除 type_keyboard、bend_pickup）；60ep 终点；单 seed。')
hdr2 = ['臂', 'seen acc', 'unseen acc', 'gap(unseen−seen)', 'seen macro',
        'unseen macro', 'Δseen vs none', 'Δunseen vs none']
for j, h in enumerate(hdr2):
    ws2.cell(4, 1 + j, h)
style_block(ws2, 4, 1, len(hdr2), 0)
base = res['none']
r = 5
for i, k in enumerate(ARMS):
    d = res[k]
    row = [k,
           round(d['accuracy'], 4), round(d['accuracy_unseen'], 4),
           round(d['accuracy_unseen'] - d['accuracy'], 4),
           round(d['macro_acc'], 4), round(d['macro_acc_unseen'], 4),
           round(d['accuracy'] - base['accuracy'], 4),
           round(d['accuracy_unseen'] - base['accuracy_unseen'], 4)]
    for j, v in enumerate(row):
        ws2.cell(r, 1 + j, v)
        if j:
            ws2.cell(r, 1 + j).number_format = '+0.0000;-0.0000;0.0000'
    r += 1
for j, wd in enumerate([8, 10, 11, 16, 11, 13, 14, 15]):
    ws2.column_dimensions[get_column_letter(j + 1)].width = wd
embed_png(ws2, F_DPC, f'A{r + 2}', target_w=1080)

# ===== Sheet3: 逐类 =====
ws3 = wb.create_sheet('逐类')
ws3.cell(1, 1, '逐类 acc：上=test_unseen（★=该类最佳臂），下=test_seen；'
               '末块=Δunseen（相对 none）').font = Font(bold=True, size=13)
r = 3
for tag, getf in [('—— test_unseen 逐类 ——',
                   lambda k, c: res[k]['test_unseen']['per_class_acc'][c]),
                  ('—— test_seen 逐类 ——',
                   lambda k, c: res[k]['per_class_acc'][c])]:
    ws3.cell(r, 1, tag).font = Font(bold=True)
    r += 1
    n_map = (res['none']['test_unseen']['test_class_counts']
             if 'unseen' in tag else
             {n: res['none']['test_class_counts'][n]
              for n in res['none']['class_names']})
    for j, h in enumerate(['class'] + ARMS + ['best', 'n']):
        ws3.cell(r, 1 + j, h)
    style_block(ws3, r, 1, len(ARMS) + 3, 0)
    r += 1
    for c in classes:
        vals = [getf(k, c) for k in ARMS]
        bi = int(np.nanargmax(vals))
        ws3.cell(r, 1, c)
        for j, v in enumerate(vals):
            ws3.cell(r, 2 + j, round(v, 4))
            ws3.cell(r, 2 + j).number_format = '0.0000'
        ws3.cell(r, 2 + len(ARMS), ARMS[bi])
        ws3.cell(r, 3 + len(ARMS), n_map.get(c))
        r += 1
    r += 1
    ws3.cell(r, 1, '注意：n=103 的 fall/sit_down n=198 为小样本类，逐类点估计在'
                   '评估实现间波动可达 ±5pp——稳健性以"McNemar 表的 3 种子'
                   '同向计数"为准。').font = Font(size=9, italic=True, color='C0392B')
    r += 2
ws3.cell(r, 1, '—— Δunseen（相对 none）——').font = Font(bold=True)
r += 1
for j, h in enumerate(['class'] + [k for k in ARMS if k != 'none']):
    ws3.cell(r, 1 + j, h)
style_block(ws3, r, 1, len(ARMS) + 1, 0)
r += 1
for c in classes:
    ws3.cell(r, 1, c)
    for j, k in enumerate([a for a in ARMS if a != 'none']):
        dv = res[k]['test_unseen']['per_class_acc'][c] - \
            base['test_unseen']['per_class_acc'][c]
        ws3.cell(r, 2 + j, round(dv, 4))
        ws3.cell(r, 2 + j).number_format = '+0.0000;-0.0000;0.0000'
    r += 1
for j, wd in enumerate([12] + [9] * len(ARMS)):
    ws3.column_dimensions[get_column_letter(j + 1)].width = wd

# ===== Sheet3b: 种子稳定性 =====
if all(res[k] is not None for k in ['none', 'pc', 'mat7']):
    ws5b = wb.create_sheet('种子稳定性')
    ws5b.cell(1, 1, '种子复核：none/pc/mat7 × train_seed {3407/3408/3409}'
                   '（划分不变 → 同一 test 集，可配对）').font = Font(bold=True, size=13)
    S = {}
    for a in ['none', 'pc', 'mat7']:
        S[a] = {}
        for sd in [3407, 3408, 3409]:
            run = f'D100_typ8dual_{a}_e60' if sd == 3407 \
                else f'D100_typ8dual_{a}_s{sd}'
            d = _load(run)
            if d:
                S[a][sd] = d
    hdr = ['臂', 'seed', 'seen acc', 'unseen acc', 'unseen macro']
    for j, h in enumerate(hdr):
        ws5b.cell(3, 1 + j, h)
    style_block(ws5b, 3, 1, len(hdr), 0)
    r = 4
    for a in ['none', 'pc', 'mat7']:
        for sd in [3407, 3408, 3409]:
            d = S[a].get(sd)
            if not d:
                continue
            for j, v in enumerate([a, sd, round(d['accuracy'], 4),
                                   round(d['accuracy_unseen'], 4),
                                   round(d['macro_acc_unseen'], 4)]):
                ws5b.cell(r, 1 + j, v)
                if j >= 2:
                    ws5b.cell(r, 1 + j).number_format = '0.0000'
            r += 1
        import numpy as _np
        a_s = _np.array([S[a][sd]['accuracy'] for sd in S[a]])
        a_u = _np.array([S[a][sd]['accuracy_unseen'] for sd in S[a]])
        ws5b.cell(r, 1, f'{a} 均值±std')
        ws5b.cell(r, 3, f'{a_s.mean():.4f}±{a_s.std():.4f}')
        ws5b.cell(r, 4, f'{a_u.mean():.4f}±{a_u.std():.4f}')
        r += 1
    r += 1
    # 逐种子配对差（mat7/pc − none）
    ws5b.cell(r, 1, '同种子配对差（unseen）').font = Font(bold=True)
    r += 1
    for j, h in enumerate(['臂', 's3407', 's3408', 's3409', '均值', '正向种子']):
        ws5b.cell(r, 1 + j, h)
    style_block(ws5b, r, 1, 6, 0)
    r += 1
    for a in ['pc', 'mat7']:
        ds = [S[a][sd]['accuracy_unseen'] - S['none'][sd]['accuracy_unseen']
              for sd in [3407, 3408, 3409]]
        for j, v in enumerate([a] + [round(d, 4) for d in ds]
                              + [round(float(_np.mean(ds)), 4),
                                 f'{sum(d > 0 for d in ds)}/3']):
            ws5b.cell(r, 1 + j, v)
            if 1 <= j <= 4:
                ws5b.cell(r, 1 + j).number_format = '+0.0000;-0.0000;0.0000'
        r += 1
    for j, wd in enumerate([14, 10, 10, 10, 18, 12]):
        ws5b.column_dimensions[get_column_letter(j + 1)].width = wd

# ===== Sheet3c: 融合消融 =====
_fus = {f: _load(f'D100_typ8dual_mat7_{f}_e60' if f not in ('concat',)
                 else 'D100_typ8dual_mat7_e60')
        for f in ['concat', 'film', 'cross', 'mgate', 'mgate2', 'tgate']}
_fus['tgate_s8'] = _load('D100_typ8dual_mat7_tgate_s3408')
_s8 = _load('D100_typ8dual_mat7_mgate_s3408')
if all(v is not None for v in _fus.values()):
    ws5c = wb.create_sheet('融合消融')
    ws5c.cell(1, 1, 'Point 3 第一步：场景融合机制消融（mat7，typ8 dual，'
                    's3407，60ep）').font = Font(bold=True, size=13)
    caption(ws5c, 2, 1, 'concat=token 拼接（主口径）；film=场景向量 (γ,β) 调制 CSI '
                        'token；cross=CSI token 内容驱动 cross-attend 场景；'
                        'mgate=运动统计量门控场景 token（零初始化=concat 起步）。'
                        'film/cross 负结果：朴素动态融合缺物理偏置；mgate 学出了'
                        '跨种子一致的运动依赖门结构（见"门值"表），但 fall 类'
                        '被错误关门（跌倒窗含运动爆发）→ fall 显著回退，'
                        '下一版门控需区分"遮蔽型运动"与"接触型姿态"。')
    for j, h in enumerate(['融合', 'seen acc', 'unseen acc', 'unseen macro',
                           'Δunseen vs concat']):
        ws5c.cell(4, 1 + j, h)
    style_block(ws5c, 4, 1, 5, 0)
    r = 5
    b_u = _fus['concat']['accuracy_unseen']
    for f in ['concat', 'film', 'cross', 'mgate', 'mgate2']:
        d = _fus[f]
        for j, v in enumerate([f, round(d['accuracy'], 4),
                               round(d['accuracy_unseen'], 4),
                               round(d['macro_acc_unseen'], 4),
                               round(d['accuracy_unseen'] - b_u, 4)]):
            ws5c.cell(r, 1 + j, v)
            if j:
                ws5c.cell(r, 1 + j).number_format = '+0.0000;-0.0000;0.0000'
        r += 1
    if _fus.get('tgate'):
        ws5c.cell(r, 1, 'token_gate')
        d = _fus['tgate']
        for j, v in enumerate([round(d['accuracy'], 4),
                               round(d['accuracy_unseen'], 4),
                               round(d['macro_acc_unseen'], 4),
                               round(d['accuracy_unseen'] - b_u, 4)]):
            ws5c.cell(r, 2 + j, v)
            ws5c.cell(r, 2 + j).number_format = '+0.0000;-0.0000;0.0000'
        r += 1
    if _fus.get('tgate_s8'):
        ws5c.cell(r, 1, 'token_gate·s3408')
        d = _fus['tgate_s8']
        for j, v in enumerate([round(d['accuracy'], 4),
                               round(d['accuracy_unseen'], 4),
                               round(d['macro_acc_unseen'], 4),
                               round(d['accuracy_unseen'] - b_u, 4)]):
            ws5c.cell(r, 2 + j, v)
            ws5c.cell(r, 2 + j).number_format = '+0.0000;-0.0000;0.0000'
        r += 1
    for lbl, run in [('mgate·s3408', 'D100_typ8dual_mat7_mgate_s3408'),
                     ('mgate2·s3408', 'D100_typ8dual_mat7_mgate2_s3408')]:
        d2 = _load(run)
        if not d2:
            continue
        ws5c.cell(r, 1, lbl)
        for j, v in enumerate([round(d2['accuracy'], 4),
                               round(d2['accuracy_unseen'], 4),
                               round(d2['macro_acc_unseen'], 4),
                               round(d2['accuracy_unseen'] - b_u, 4)]):
            ws5c.cell(r, 2 + j, v)
            ws5c.cell(r, 2 + j).number_format = '+0.0000;-0.0000;0.0000'
        r += 1
    r += 1
    ws5c.cell(r, 1, '逐类 Δunseen（相对 concat）').font = Font(bold=True)
    r += 1
    for j, h in enumerate(['class'] + ['film', 'cross']):
        ws5c.cell(r, 1 + j, h)
    style_block(ws5c, r, 1, 3, 0)
    r += 1
    for c in classes:
        ws5c.cell(r, 1, c)
        for j, f in enumerate(['film', 'cross']):
            dv = _fus[f]['test_unseen']['per_class_acc'][c] - \
                _fus['concat']['test_unseen']['per_class_acc'][c]
            ws5c.cell(r, 2 + j, round(dv, 4))
            ws5c.cell(r, 2 + j).number_format = '+0.0000;-0.0000;0.0000'
        r += 1
    for j, wd in enumerate([12, 12, 12, 13, 17]):
        ws5c.column_dimensions[get_column_letter(j + 1)].width = wd

# ===== Sheet3e: 门值（motion_gate 逐类，机制可解释性）=====
_g7 = _fus['mgate']['test_unseen'].get('gate_stats')
if _g7:
    ws5e = wb.create_sheet('门值')
    ws5e.cell(1, 1, 'motion_gate 逐类门值（unseen；g=1 即 concat 行为，'
                    '>1 多读环境，<1 少读）——"环境读取强度 = f(运动状态)"的'
                    '模型内部直接证据').font = Font(bold=True, size=13)
    caption(ws5e, 2, 1, '跨种子逐类门值 Pearson r=0.997——门结构可复制。'
                        '排序（两种子一致）：jog(0.18/0.34) < walk(0.39/0.55) < '
                        'fall(0.66/0.88) < walk_slow/sit_down(≈1.0-1.25) < '
                        'wave/stand_up(1.39-1.54) < stand_idle(1.70/1.75)，'
                        '与运动能量能级负相关。注意 fall 门值被运动爆发压低，'
                        '配对 McNemar 显示 fall 显著回退（Δ−12.6pp，p=0.024）——'
                        '门控先验需区分遮蔽型运动与接触型姿态。')
    for j, h in enumerate(['class', 'g v1 s3407', 'std', 'g v1 s3408',
                           'g v2 s3407', 'g v2 s3408', '运动能级']):
        ws5e.cell(4, 1 + j, h)
    style_block(ws5e, 4, 1, 7, 0)
    mo = {'walk': '高', 'walk_slow': '中', 'jog': '高', 'stand_idle': '零',
          'sit_down': '中', 'stand_up': '低', 'fall': '中', 'wave': '低'}
    _g72 = _fus['mgate2']['test_unseen'].get('gate_stats')
    _g72b = (_s8 or {}).get('test_unseen', {}).get('gate_stats')
    r = 5
    for c in classes:
        ws5e.cell(r, 1, c)
        ws5e.cell(r, 2, _g7[c]['mean'])
        ws5e.cell(r, 3, _g7[c]['std'])
        ws5e.cell(r, 4, _s8['test_unseen']['gate_stats'][c]['mean']
                  if _s8 and _s8['test_unseen'].get('gate_stats') else None)
        ws5e.cell(r, 5, _g72[c]['mean'] if _g72 else None)
        ws5e.cell(r, 6, _g72b[c]['mean'] if _g72b else None)
        ws5e.cell(r, 7, mo.get(c, ''))
        r += 1
    for row in range(5, r):
        for col in (2, 3, 4, 5, 6):
            ws5e.cell(row, col).number_format = '0.000'
    for j, wd in enumerate([12, 11, 9, 11, 11, 11, 10]):
        ws5e.column_dimensions[get_column_letter(j + 1)].width = wd

# ===== Sheet3d: McNemar =====
_mn_p = os.path.join(HERE, 'd100_mcnemar.json')
if os.path.exists(_mn_p):
    _mn = json.load(open(_mn_p))
    ws5d = wb.create_sheet('McNemar')
    ws5d.cell(1, 1, '逐类配对 McNemar（同 test 窗口精确二项双侧；'
                    'b=基臂错而对照对，c=基臂对而对照错）'
                ).font = Font(bold=True, size=13)
    r = 3
    for label in _mn:
        ws5d.cell(r, 1, f'—— {label} ——').font = Font(bold=True)
        r += 1
        for j, h in enumerate(['testset', 'class', 'b', 'c', 'p', 'dir',
                               'Δacc']):
            ws5d.cell(r, 1 + j, h)
        style_block(ws5d, r, 1, 7, 0)
        r += 1
        for tname in ['seen', 'unseen']:
            blk = _mn[label][tname]
            o = blk['overall']
            vals = [tname, 'overall', o['b'], o['c'], o['p'], o['dir'], None]
            for j, v in enumerate(vals):
                ws5d.cell(r, 1 + j, v)
            r += 1
            for cname in classes:
                v = blk[cname]
                vals = [tname, cname, v['b'], v['c'], v['p'], v['dir'],
                        v['delta']]
                for j, v2 in enumerate(vals):
                    ws5d.cell(r, 1 + j, v2)
                r += 1
        r += 1
    for j, wd in enumerate([10, 12, 8, 8, 10, 6, 10]):
        ws5d.column_dimensions[get_column_letter(j + 1)].width = wd

# ===== Sheet4: 要点结论 =====
ws4 = wb.create_sheet('要点结论')
m7u = res['mat7']['test_unseen']['per_class_acc']
n7u = base['test_unseen']['per_class_acc']
m7s = res['mat7']['per_class_acc']
ns = base['per_class_acc']
lines = [
    '=== 收敛/预算结论（回答"20ep 是否欠训练"）===',
    '是。60ep 曲线显示 ep20 时各臂 acc 比峰值低 5–11pp，峰值区 ep30–40，'
    'ep45–60 train loss 降到 0.04–0.22（记忆尾巴）acc 轻微回落——'
    '新协议预算取 40ep cosine（60ep 终点亦可用作臂间一致对比，均过峰值后微降）。',
    '逐评测点波动 ±2pp（单 seed）——臂间结论以曲线整体形态与逐类方向为准；'
    'none/pc/mat7 建议后续 2–3 种子复核。',
    '',
    '=== 双评测总体 ===',
    'mat7（6D 材质 + I_tx）双口径最优：seen 0.713（+1.8pp）/ unseen 0.724'
    '（+3.6pp），macro 同为最优——I_tx 辐射锚点再次胜出（与 loc 侧 mat7、'
    'HAR pc_tx 结论一致）。',
    'seen-unseen gap：none −0.6pp；条件化臂全部转正（+1.1 ~ +3.8pp）——'
    '环境信息提供的是"房间无关"的物理锚点，改善的恰是未见场景泛化。',
    '',
    '=== 逐类：交互方式因动作而异（论文 Point 2 的直接证据）===',
    '逐类稳健性以 McNemar 表为准（同 test 窗口配对精确检验）。mat7 vs none '
    'unseen 3 种子同向：fall（Δ +17.5/+3.9/+8.7pp，min_p=0.008）、stand_up '
    '（3/3，min_p=0.013）、wave（3/3）；jog 仅 1/3、stand_idle 0/3（none 已近'
    '饱和）——材质+Tx 对"接触/跌倒/起立"类增益最大且可跨种子复制。',
    'pc（裸几何）唯一 3/3 稳健的类也是 fall（+2/+7/+6pp）——几何与材质对'
    '跌倒类都有正贡献；但 pc 的 jog 增益不跨种子（1/3），sit_down/walk_slow '
    '方向摇摆。单 seed 评估实现里 pc fall 曾显示 −7.8pp，实为 n=103 小样本'
    '伪影（重评 +1.9pp）——逐类点估计必须配对检验 + 多种子。',
    '（评估实现噪声：同 ckpt 重评与训练时评估 overall 差 ±0.7pp，'
    '小样本类更大——论文逐类结论一律引用 McNemar 配对结果。）',
    'mat8（mat7 + I_rx）不及 mat7：I_rx 列冗余并引入噪声——'
    'Rx 锚点帮助有限，Tx 侧发射几何才是关键。',
    '',
    '=== 种子复核（3 seeds）===',
    'mat7 unseen 增益 3/3 种子为正（配对差 +3.6/+0.3/+1.5pp，均值 +1.8pp；'
    'mat7 自身 unseen std 仅 ±0.3pp）；seen 口径不稳健（+1.8/+0.0/−0.9pp）——'
    '结论修正为：环境条件化（材质+Tx）的价值在未见场景泛化，不在 seen。',
    'pc vs none unseen：+1.3/−1.3/+0.2pp——方向不一致，裸几何点云的泛化增益'
    '不稳健（与其逐类两极分化一致）。',
    '=== 融合消融（Point 3 第一步，负结果）===',
    'mat7 下 film −2.3pp / cross −5.2pp（unseen），逐类普遍受损——'
    '朴素动态融合缺少物理交互先验，反而丢掉 concat 的直接混合通路。'
    '机制设计下一步：注入可部署的物理门控（如 CSI 运动能量 → 环境读取强度），'
    '让"交互方式"显式成为运动状态的函数。',
    '=== 与旧 20ep 矩阵的关系 ===',
    '旧 ±3% 浮动的"总体不显著"结论在 60ep 下依然成立（seen 口径条件化臂'
    ' −1.6~+1.8pp）；但 unseen 口径 +1.3~+3.6pp 全正——单模型双评测协议'
    '把"泛化增益"从总体平均里分离了出来。',
    '旧矩阵绝对值（0.66-0.69）系统性低于本批峰值（0.69-0.75）：其中含 '
    '20ep 欠训练成分 + T10→typ8 类别更典型成分，两者不可直接相减。',
]
for i, txt in enumerate(lines):
    c = ws4.cell(1 + i, 1, txt)
    if txt.startswith('==='):
        c.font = Font(bold=True, size=11)
    else:
        c.font = Font(size=10)
ws4.column_dimensions['A'].width = 110

wb.move_sheet('要点结论', offset=3)
wb.save(OUT)
print('->', OUT)

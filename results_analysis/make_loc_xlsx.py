"""make_loc_xlsx.py — 定位（LOCv3）loss 与性能关系 xlsx 汇总表。

输入：loc_loss_tvt.json（loc_loss_tvt.py 产出：逐 epoch train 曲线 + last.pth
重评的末端 train 子样/test loss + 逐场景 loss/误差）。
输出：定位loss与性能关系.xlsx（5 表：loss 曲线、末端三口径、跨臂关系、
场景级关系、要点结论）+ figs/fig_loc_curves.png、figs/fig_loc_loss_err.png。

两环境分工（本仓库惯例）：
  conda run -n llm4cp python make_loc_xlsx.py figs   # 画图（matplotlib 环境）
  conda run -n xfi    python make_loc_xlsx.py        # 建表（openpyxl 环境）
"""
import json
import os
import sys

import numpy as np
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.environ.get('LOCTVT_JSON',
                           os.path.join(HERE, 'loc_loss_tvt.json'))
OUT = os.environ.get('LOC_XLSX_OUT',
                     os.path.join(HERE, '定位loss与性能关系.xlsx'))
FIGS = os.path.join(HERE, 'figs')
FIG1 = os.path.join(FIGS, 'fig_loc_curves.png')
FIG2 = os.path.join(FIGS, 'fig_loc_loss_err.png')

MODE = sys.argv[1] if len(sys.argv) > 1 else 'xlsx'
if MODE == 'figs':                      # ---- 画图模式（需 matplotlib） ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['AR PL UKai CN', 'Noto Sans CJK JP',
                                       'Noto Sans CJK SC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['mathtext.fontset'] = 'dejavusans'
else:                                   # ---- 建表模式（需 openpyxl） ----
    XLSX_SKILL_DIR = ('/home/ubuntu/users/wr/.zcode/cli/plugins/cache/'
                      'zcode-plugins-official/spreadsheets/0.2.10/skills/xlsx')
    for sub in [XLSX_SKILL_DIR, os.path.join(XLSX_SKILL_DIR, 'templates')]:
        if sub not in sys.path:
            sys.path.insert(0, sub)
    from base import (FORMATS, NEUTRAL_600, auto_fit_columns,           # noqa
                      auto_fit_row_heights, font_caption, setup_sheet,
                      style_data_row, style_header_row, style_total_row)
    from openpyxl import Workbook                                       # noqa
    from openpyxl.drawing.image import Image as XlImage                 # noqa
    from openpyxl.styles import Font                                    # noqa
    from PIL import Image as PILImage                                   # noqa

LBL = {'LOCv3_none': 'none', 'LOCv3_pc': 'pc', 'LOCv3_onehot': 'onehot',
       'LOCv3_mat6': 'mat6', 'LOCv3_mat7': 'mat7', 'LOCv3_mat7_s2': 'mat7·s2',
       'LOCv3_interp_none': 'interp·none', 'LOCv3_interp_pc': 'interp·pc',
       'LOCv3_interp_onehot': 'interp·onehot', 'LOCv3_interp_mat6': 'interp·mat6',
       'LOCv3_interp_mat7': 'interp·mat7'}
GRP_PLAIN = {'scene': '场景划分', 'interp': 'interp'}

data = json.load(open(JSON_PATH))
runs = data['runs']
for r in runs:                          # 场景划分组在前、interp 组在后，组内按 LBL 序
    r['_grp'] = r['split']
runs.sort(key=lambda r: (0 if r['_grp'] == 'scene' else 1,
                         list(LBL).index(r['run'])))
scene_runs = [r for r in runs if r['_grp'] == 'scene']
interp_runs = [r for r in runs if r['_grp'] == 'interp']

if MODE == 'figs':
    # ===== 图 1：逐 epoch train loss 曲线（左右两panel=两种划分；log y） =====
    def _curves():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, group, title in [(axes[0], scene_runs, '场景划分（未见场景）'),
                                 (axes[1], interp_runs,
                                  'interp 划分（同场景时序外推）')]:
            for r in group:
                steps = r['train_curve']['steps']
                ax.plot(steps, r['train_curve']['loss'], marker='o', ms=3,
                        label=LBL[r['run']])
            ax.set_xlabel('epoch')
            ax.set_ylabel('train loss（SmoothL1, β=1m，线性坐标）')
            ax.set_title(title, fontsize=11)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7.5, ncol=2)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        fig.suptitle('LOCv3 各臂 train loss 逐 epoch（tfevents Loss/train；'
                     '协议无 val/test 逐 epoch 记录）', fontsize=12)
        fig.tight_layout(pad=2.0)
        fig.savefig(FIG1, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)

    # ===== 图 2：loss↔误差 跨臂散点（左）+ 场景级散点（右），log-log =====
    def _loss_err():
        from matplotlib.ticker import FuncFormatter
        plain = FuncFormatter(lambda v, _: f'{v:g}')
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
        colors = {'scene': '#1B2A4A', 'interp': '#1B7D46'}
        ax = axes[0]
        for r in runs:
            f = r['final']
            ax.scatter(f['mean_err_m'], f['test_loss'], s=70,
                       color=colors[r['_grp']], zorder=3)
            ax.annotate(LBL[r['run']], (f['mean_err_m'], f['test_loss']),
                        fontsize=7, xytext=(4, 4), textcoords='offset points')
        sl = spearmanr([r['final']['mean_err_m'] for r in runs],
                       [r['final']['test_loss'] for r in runs])
        ax.set_xlabel('test 平均定位误差（m，log）')
        ax.set_ylabel('test loss（SmoothL1 重评，log）')
        ax.set_title(f'跨臂：loss 与误差（Spearman ρ={sl[0]:.3f}）',
                     fontsize=10.5)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.xaxis.set_major_formatter(plain)
        ax.yaxis.set_major_formatter(plain)
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))
        ax.grid(alpha=0.3, which='both')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax = axes[1]
        seen_lbl = set()
        for r in runs:
            xs = [v['mean_err_m'] for v in r['per_scene'].values()]
            ys = [v['loss'] for v in r['per_scene'].values()]
            lbl = (GRP_PLAIN[r['_grp']] if GRP_PLAIN[r['_grp']] not in seen_lbl
                   else None)
            seen_lbl.add(GRP_PLAIN[r['_grp']])
            ax.scatter(xs, ys, s=6, alpha=0.35, color=colors[r['_grp']],
                       label=lbl)
        sl2 = spearmanr(
            [v['mean_err_m'] for r in runs for v in r['per_scene'].values()],
            [v['loss'] for r in runs for v in r['per_scene'].values()])
        ax.set_xlabel('逐场景平均误差（m，log）')
        ax.set_ylabel('逐场景 test loss（log）')
        ax.set_title(f'场景级：loss 与误差（全部点 Spearman ρ={sl2[0]:.3f}）',
                     fontsize=10.5)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.xaxis.set_major_formatter(plain)
        ax.yaxis.set_major_formatter(plain)
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=8, markerscale=3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        fig.tight_layout(pad=2.0)
        fig.savefig(FIG2, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)

    _curves()
    _loss_err()
    print('->', FIG1)
    print('->', FIG2)
    sys.exit(0)


def embed_png(ws, path, anchor, target_w=900):
    pil = PILImage.open(path)
    w, h = pil.size
    img = XlImage(path)
    img.width, img.height = target_w, int(h * target_w / w)
    ws.add_image(img, anchor)


def embed_png(ws, path, anchor, target_w=900):
    pil = PILImage.open(path)
    w, h = pil.size
    img = XlImage(path)
    img.width, img.height = target_w, int(h * target_w / w)
    ws.add_image(img, anchor)


def caption(ws, row, col, text):
    "工作表顶部/中部说明行：加高行防裁剪 + caption 字体。"
    c = ws.cell(row, col, text)
    c.font = font_caption()
    ws.row_dimensions[row].height = max(26, 14 * (1 + len(text) // 90))
    return c


def fmt(ws, row, cols, spec):
    "按列 spec 设置数字格式。"
    for col, code in zip(cols, spec):
        ws.cell(row=row, column=col).number_format = code


# ============ Sheet1: loss 曲线（逐 epoch train） ============
wb = Workbook()
ws = wb.active
ws.title = 'loss曲线·train逐epoch'
n_runs = len(runs)
last_col = 2 + n_runs
setup_sheet(ws, title='LOCv3 各臂 train loss 逐 epoch（SmoothL1 β=1m，'
                      'tfevents Loss/train）', last_col=last_col)
caption(ws, 3, 2, '定位下游协议（pc_csi_downstream_fp.py）仅在训练期逐 epoch 记录 '
                  'train loss；无 val 划分、中间 epoch 无 checkpoint，'
                  '故 val/test 无逐 epoch 曲线（末端口径见下一工作表）')
hdr = ['epoch'] + [LBL[r['run']] for r in runs]
for j, h in enumerate(hdr):
    ws.cell(4, 1 + j, h)
style_header_row(ws, 4, 1, last_col)
n_ep = max(len(r['train_curve']['steps']) for r in runs)
for i in range(n_ep):
    row = 5 + i
    ws.cell(row, 2, int(runs[0]['train_curve']['steps'][i]))
    for j, r in enumerate(runs):
        steps = r['train_curve']['steps']
        if i < len(steps):
            ws.cell(row, 3 + j, round(r['train_curve']['loss'][i], 4))
    style_data_row(ws, row, 1, last_col, i)
    fmt(ws, row, range(3, last_col + 1), ['0.0000'] * n_runs)
note_r = 5 + n_ep + 1
ws.cell(note_r, 2, f'注：各臂均为 fp_scratch（随机初始化，20 epoch）；'
                   f'interp 臂的训练窗为每场景前 90%，场景划分臂为 800 场景全部快照。'
          ).font = font_caption()
auto_fit_columns(ws, header_row=4, data_start_row=5)
auto_fit_row_heights(ws, header_row=4, data_start_row=5)
p1 = FIG1                    # figs 模式已生成
embed_png(ws, p1, f'B{note_r + 2}', target_w=1050)

# ============ Sheet2: 末端三口径 loss 与误差 ============
ws2 = wb.create_sheet('末端loss与误差')
setup_sheet(ws2, title='末端（ep20=last.pth）train/test loss 三口径 × 定位误差',
            last_col=12)
caption(ws2, 3, 2, 'train 子样 = 逐场景 5% 分层抽样（同 seed 各臂同样本）；'
                   'test = 各臂官方测试集重评；重评 mean_err 与 results.json '
                   '记录值逐位对账（见对账列）。协议无 val 划分。')
hdr2 = ['组', '臂', 'train loss\n(日志·ep20)', 'train loss\n(子样重评)',
        'test loss\n(重评)', '泛化鸿沟\ntest−train', 'mean err\n(m)',
        'median\n(m)', 'p90\n(m)', '%<1m', '对账\n重评−记录(m)']
for j, h in enumerate(hdr2):
    ws2.cell(4, 2 + j, h)
style_header_row(ws2, 4, 2, 12)
r_i = 5
max_recalc_gap = 0.0
for gi, group in enumerate([scene_runs, interp_runs]):
    for i, r in enumerate(group):
        f = r['final']
        row = r_i
        max_recalc_gap = max(max_recalc_gap,
                             abs(f['mean_err_m'] - f['logged_mean_err_m']))
        ws2.cell(row, 2, GRP_PLAIN[r['_grp']])
        ws2.cell(row, 3, LBL[r['run']])
        ws2.cell(row, 4, round(r['train_curve']['loss'][-1], 4))
        ws2.cell(row, 5, round(f['train_sub_loss'], 4))
        ws2.cell(row, 6, round(f['test_loss'], 4))
        ws2.cell(row, 7, round(f['test_loss'] - f['train_sub_loss'], 4))
        ws2.cell(row, 8, round(f['mean_err_m'], 3))
        ws2.cell(row, 9, round(f['median_err_m'], 3))
        ws2.cell(row, 10, round(f['p90_err_m'], 3))
        ws2.cell(row, 11, f['pct_within_1m'])
        ws2.cell(row, 12, round(f['mean_err_m'] - f['logged_mean_err_m'], 4))
        style_data_row(ws2, row, 2, 12, i)
        fmt(ws2, row, range(4, 12),
            ['0.0000', '0.0000', '0.0000', '0.0000', '0.000', '0.000',
             '0.000', '0.0%'])
        ws2.cell(row, 12).number_format = '0.0000'
        r_i += 1
    r_i += 1                          # 组间空行
caption(ws2, r_i + 1, 2,
        f'重评一致性：各臂重评 mean_err 与 results.json 记录值最大差 '
        f'{max_recalc_gap:.4f}m（对账列）——last.pth + run config 的重建可信。'
        '数据来源：pc_eval_results/<run>/{events.out.tfevents.*, last.pth, '
        'results.json}；脚本 results_analysis/loc_loss_tvt.py'
        '（JSON：loc_loss_tvt.json）')
auto_fit_columns(ws2, header_row=4, data_start_row=5)
auto_fit_row_heights(ws2, header_row=4, data_start_row=5)

# ============ Sheet3: loss ↔ 误差（跨臂） ============
ws3 = wb.create_sheet('loss↔误差·跨臂')
setup_sheet(ws3, title='末端 test loss 与平均定位误差的跨臂关系', last_col=8)
hdr3 = ['组', '臂', 'test loss', 'mean err (m)', 'train子样 loss', 'median (m)']
for j, h in enumerate(hdr3):
    ws3.cell(4, 2 + j, h)
style_header_row(ws3, 4, 2, 7)
r3 = 5
for i, r in enumerate(runs):
    f = r['final']
    ws3.cell(r3, 2, GRP_PLAIN[r['_grp']])
    ws3.cell(r3, 3, LBL[r['run']])
    ws3.cell(r3, 4, round(f['test_loss'], 4))
    ws3.cell(r3, 5, round(f['mean_err_m'], 3))
    ws3.cell(r3, 6, round(f['train_sub_loss'], 4))
    ws3.cell(r3, 7, round(f['median_err_m'], 3))
    style_data_row(ws3, r3, 2, 7, i)
    fmt(ws3, r3, range(4, 8), ['0.0000', '0.000', '0.0000', '0.000'])
    r3 += 1


r3 += 1
caption(ws3, r3, 2, '—— 相关性汇总（末端 test loss × mean err）——')
r3 += 1
c_start = r3
for j, h in enumerate(['范围', 'n', 'Spearman ρ', 'p', 'Pearson r', 'p']):
    ws3.cell(r3, 2 + j, h)
style_header_row(ws3, r3, 2, 7)
r3 += 1
corr_blocks = [('全部臂', runs, 'test loss'),
               ('场景划分组', scene_runs, 'test loss'),
               ('interp 组', interp_runs, 'test loss')]
for label, grp, _ in corr_blocks:
    row = [label, f'n={len(grp)}']
    sl = spearmanr([g['final']['mean_err_m'] for g in grp],
                   [g['final']['test_loss'] for g in grp])
    pe = pearsonr([g['final']['mean_err_m'] for g in grp],
                  [g['final']['test_loss'] for g in grp])
    row += [round(sl[0], 4), round(sl[1], 4),
            round(pe[0], 4), round(pe[1], 4)]
    for j, v in enumerate(row):
        ws3.cell(r3, 2 + j, v)
    style_data_row(ws3, r3, 2, 7, r3 - c_start)
    fmt(ws3, r3, range(4, 8), ['0.0000', '0.0000', '0.0000', '0.0000'])
    r3 += 1
auto_fit_columns(ws3, header_row=4, data_start_row=5)
auto_fit_row_heights(ws3, header_row=4, data_start_row=5)
p2 = FIG2
embed_png(ws3, p2, f'B{r3 + 2}', target_w=1050)

# ============ Sheet4: loss ↔ 误差（场景级） ============
ws4 = wb.create_sheet('loss↔误差·场景级')
setup_sheet(ws4, title='逐场景 test loss 与逐场景平均误差的相关（臂内）',
            last_col=8)
caption(ws4, 3, 2, '每臂在测试集上按场景聚合：loss = 该场景全部窗口 SmoothL1 均值，'
                   'err = 该场景欧氏误差均值；ρ/r 为臂内跨场景相关。'
                   '场景划分臂 200 场景 / interp 臂 1000 场景。')
hdr4 = ['组', '臂', '场景数', 'Spearman ρ', 'p', 'Pearson r', 'p']
for j, h in enumerate(hdr4):
    ws4.cell(4, 2 + j, h)
style_header_row(ws4, 4, 2, 8)
r4 = 5
group_rho = {'scene': [], 'interp': []}
for i, r in enumerate(runs):
    xs = [v['mean_err_m'] for v in r['per_scene'].values()]
    ys = [v['loss'] for v in r['per_scene'].values()]
    sl = spearmanr(xs, ys)
    pe = pearsonr(xs, ys)
    group_rho[r['_grp']].append(sl[0])
    ws4.cell(r4, 2, GRP_PLAIN[r['_grp']])
    ws4.cell(r4, 3, LBL[r['run']])
    ws4.cell(r4, 4, len(xs))
    ws4.cell(r4, 5, round(sl[0], 4))
    ws4.cell(r4, 6, float(f'{sl[1]:.2e}'))
    ws4.cell(r4, 7, round(pe[0], 4))
    ws4.cell(r4, 8, float(f'{pe[1]:.2e}'))
    style_data_row(ws4, r4, 2, 8, i)
    fmt(ws4, r4, range(5, 9), ['0.0000', '0.00E+00', '0.0000', '0.00E+00'])
    r4 += 1
for gname, grp in [('场景划分组均值', scene_runs), ('interp 组均值', interp_runs)]:
    ws4.cell(r4, 2, gname)
    ws4.cell(r4, 5, round(float(np.mean(group_rho['scene'
                                                   if '场景' in gname
                                                   else 'interp'])), 4))
    style_total_row(ws4, r4, 2, 8)
    ws4.cell(r4, 5).number_format = '0.0000'
    r4 += 1
auto_fit_columns(ws4, header_row=4, data_start_row=5)
auto_fit_row_heights(ws4, header_row=4, data_start_row=5)

# ============ Sheet5: 要点结论 ============
ws5 = wb.create_sheet('要点结论')
best_scene = min(scene_runs, key=lambda r: r['final']['mean_err_m'])
best_interp = min(interp_runs, key=lambda r: r['final']['mean_err_m'])
all_sl = spearmanr([r['final']['mean_err_m'] for r in runs],
                   [r['final']['test_loss'] for r in runs])
gap_scene = np.mean([r['final']['test_loss'] - r['final']['train_sub_loss']
                     for r in scene_runs])
gap_interp = np.mean([r['final']['test_loss'] - r['final']['train_sub_loss']
                      for r in interp_runs])
mem = [r for r in scene_runs if r['final']['train_sub_loss'] < 1.0]
plateau = [r for r in scene_runs if r['final']['train_sub_loss'] >= 1.0]
mem_txt = '/'.join(LBL[r['run']] for r in mem)
plat_txt = '/'.join(LBL[r['run']] for r in plateau)
mem_v = '/'.join(f"{r['final']['train_sub_loss']:.3f}" for r in mem)
mem_test_lo = min(r['final']['test_loss'] for r in mem)
mem_test_hi = max(r['final']['test_loss'] for r in mem)
mem_best = min(mem, key=lambda r: r['final']['test_loss'])
mem_worst = max(mem, key=lambda r: r['final']['test_loss'])
ep1_cond = [r['train_curve']['loss'][0] for r in runs
            if not (r['scene_mode'] == 'none')]
ep1_none = [r['train_curve']['loss'][0] for r in runs
            if r['scene_mode'] == 'none']
plat_v = '/'.join(f"{r['final']['train_sub_loss']:.2f}" for r in plateau)
cond_interp = [r for r in interp_runs if r['scene_mode'] == 'pc']
ci_last = np.mean([r['train_curve']['loss'][-1] for r in cond_interp])
in_last = [r for r in interp_runs if r['scene_mode'] == 'none'][0]
in_last_v = in_last['train_curve']['loss'][-1]
in_test_v = in_last['final']['test_loss']
sc_rho = np.mean([v for k, v in group_rho.items() if k == 'scene'])
ip_rho = np.mean([v for k, v in group_rho.items() if k == 'interp'])
worst_scene = max(scene_runs, key=lambda r: r['final']['mean_err_m'])
lines = [
    ('== 协议说明 ==', True),
    ('定位下游（pc_csi_downstream_fp.py，fp_scratch，20ep）训练期只逐 epoch 记录 '
     'train loss（SmoothL1 β=1m，tfevents）；无 val 划分、中间 epoch 无 '
     'checkpoint——因此 val/test 无逐 epoch 曲线；末端 train/test loss 由 '
     'last.pth 事后重评（train=逐场景 5% 分层子样，test=各臂官方测试集）。', False),
    (f'重评一致性：各臂重评 mean_err 与 results.json 记录值最大差 '
     f'{max_recalc_gap:.4f}m——last.pth + run config 的重建可信。', False),
    ('', False),
    ('== train 曲线形态 ==', True),
    (f'场景划分臂分两类：{plat_txt} 的 train loss 卡在 ~{plat_v} 平台'
     '（模型拿不到场景身份→无法记忆，只能学"平均房间"先验）；'
     f'{mem_txt} 的 train loss 降至 {mem_v}（有场景输入→逐场景记忆）。'
     f'但记忆组内部 test loss 分化巨大（{LBL[mem_best["run"]]} '
     f'{mem_test_lo:.2f} vs {LBL[mem_worst["run"]]} {mem_test_hi:.2f}）——'
     '训练曲线只反映"记没记住"，泛化好坏取决于环境信息是否提供'
     '场景无关的锚点（mat7 的 I_tx）。', False),
    (f'epoch1 观察：条件化臂首 epoch train loss（{min(ep1_cond):.2f}–'
     f'{max(ep1_cond):.2f}）已远低于 none 臂（{np.mean(ep1_none):.2f}）——'
     '场景 token 从第一步起就是可回归的捷径，条件化加快收敛'
     '（与"记忆"解释自洽）。', False),
    (f'interp 臂：条件化臂（pc/mat6/mat7）train loss 降至 {ci_last:.3f} 量级'
     f'（同场景训练窗可被记忆/插值），而 none 臂仍卡在 {in_last_v:.2f}'
     f'（test {in_test_v:.2f} 同量级）——环境条件化改变模型可利用的信息量，'
     '这一点在训练曲线上就已显现，无需等测试。', False),
    ('', False),
    ('== 泛化鸿沟（test − train子样） ==', True),
    (f'场景划分组平均鸿沟 {gap_scene:.3f}：条件化臂鸿沟巨大（train≈0 而 '
     'test≈2.2——记忆只覆盖见过的场景，未见场景完全失效）；none 臂鸿沟最小但'
     '两口径都差（无信息可用）。', False),
    (f'interp 组平均鸿沟 {gap_interp:.3f}：条件化臂 train≈test（同场景时序'
     f'尾部外推接近插值，记忆=泛化）；none 臂 train {in_last_v:.2f} / test '
     f'{in_test_v:.2f} 两口径同高——既记不住也推不出，失败在绝对性能'
     '而非泛化。', False),
    ('', False),
    ('== loss ↔ 定位误差 ==', True),
    (f'跨臂：test loss 与 mean err Spearman ρ={all_sl[0]:.3f}'
     f'（p={all_sl[1]:.1e}）——SmoothL1(β=1m) 在 |x|>1 区是误差的线性变换，'
     '任务 loss 与性能强单调对应；分组内（场景划分/interp）同样成立。', False),
    (f'场景级：臂内 per-scene loss ↔ per-scene err 的 ρ 均值 '
     f'场景组 {sc_rho:.3f} / interp 组 {ip_rho:.3f}——loss 可直接定位"难场景"'
     '（诊断用途）。', False),
    ('', False),
    ('== 与 HAR 侧 SSL loss 的对照 ==', True),
    ('定位任务的 SmoothL1 是"性能同义的 loss"（值低=误差低）；HAR 的 JEPA 潜空间 '
     'SSL loss 与下游 acc 解耦（非单调对应）——两类 loss 可用性截然不同：'
     '任务 loss 可监控/早停，SSL loss 只能做相对参考（explained var 更可靠）。', False),
    ('', False),
    ('== 环境条件化增益与 loss ==', True),
    (f'场景划分组最优：{LBL[best_scene["run"]]}（mean err '
     f'{best_scene["final"]["mean_err_m"]:.2f}m，test loss '
     f'{best_scene["final"]["test_loss"]:.3f}）；最差 {LBL[worst_scene["run"]]} '
     f'（{worst_scene["final"]["mean_err_m"]:.2f}m）。'
     f'interp 组最优：{LBL[best_interp["run"]]}'
     f'（{best_interp["final"]["mean_err_m"]:.2f}m）。'
     'mat7（mat6 + I_tx 辐射列）在两种划分下均最优——Tx 锚点信息是增益主因，'
     '与 HAR 侧 pc_tx 结论一致；xyz/onehot/mat6（无 I_tx）在未见场景上无增益甚至'
     '为负，在 seen 场景上接近 pc。', False),
]
for i, (txt, bold) in enumerate(lines):
    c = ws5.cell(1 + i, 2, txt)
    c.font = Font(bold=bold, size=11, color='37352F' if not bold else '1B2A4A')
ws5.column_dimensions['A'].width = 3
ws5.column_dimensions['B'].width = 110

wb.properties.creator = 'Z.ai'
wb.save(OUT)
print('->', OUT)

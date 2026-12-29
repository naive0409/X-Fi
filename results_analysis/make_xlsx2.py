"""make_xlsx2.py — 向完整版工作簿追加 Loss与性能 / 分类法对比 sheet（xfi）。

输入：taxonomy_results.json（taxonomy_loss_analysis.py 产物）
"""
import json
import os

import openpyxl
from openpyxl.styles import Font

HERE = os.path.dirname(os.path.abspath(__file__))
WB = os.path.join(HERE, 'HAR条件化实验汇总_完整版.xlsx')

d = json.load(open(os.path.join(HERE, 'taxonomy_results.json')))
CN_CN = {'walk': '行走', 'walk_slow': '慢走', 'jog': '慢跑',
         'stand_idle': '站立', 'wave': '挥手', 'type_keyboard': '打字',
         'sit_down': '坐下', 'stand_up': '起身', 'fall': '跌倒',
         'bend_pickup': '弯腰拾物'}

wb = openpyxl.load_workbook(WB)
for sn in ['Loss与性能', '分类法对比']:
    if sn in wb.sheetnames:
        del wb[sn]

# ---- Loss与性能（test CE / val CE(记忆探针) / acc / macro × T10,T6,T4,typ7）
ws = wb.create_sheet('Loss与性能')
hdr = ['split', '组别(arm)', 'T10 CE', 'T10 valCE(记忆探针)', 'T10 acc',
       'T10 macro', 'T6 acc', 'T4 acc', 'typical7 macro']
for j, h in enumerate(hdr):
    ws.cell(1, 1 + j, h).font = Font(bold=True)
r = 2
LBL = {'A_none': 'none', 'B_none': 'none·确定性', 'A_pc': 'pc',
       'B_pc': 'pc·确定性', 'A_onehot': 'onehot', 'A_pc_tx': 'pc_tx(2s集成)',
       'A_mat6': 'mat6', 'A_mat7': 'mat7', 'A_mat8': 'mat8(2s集成)',
       'B_mat8_det': 'mat8·确定性', 'B_C3_pc_map': 'C3 pc_map',
       'B_C3b_none_map': 'C3b none_map', 'B_C5_pc_ctr': 'C5 pc_ctr',
       'B_pctx_ctr': 'pc_tx+ctr', 'B_C6_gnn': 'C6 gnn',
       'B_gnn_ctr': 'gnn+ctr', 'B_mat8_ctr': 'mat8+ctr',
       'B_ctr01': 'ctr 0.1', 'B_ctr05': 'ctr 0.5',
       'C_aug_pc': 'aug·pc', 'C_aug_mat8': 'aug·mat8',
       'C_aug_pc_tx': 'aug·pc_tx'}
for split in ['prod', 'room']:
    for arm in ['A_none', 'B_none', 'A_pc', 'B_pc', 'A_onehot', 'A_pc_tx',
                'A_mat6', 'A_mat7', 'A_mat8', 'B_mat8_det', 'B_C3_pc_map',
                'B_C3b_none_map', 'B_C5_pc_ctr', 'B_pctx_ctr', 'B_C6_gnn',
                'B_gnn_ctr', 'B_mat8_ctr', 'B_ctr01', 'B_ctr05',
                'C_aug_pc', 'C_aug_mat8', 'C_aug_pc_tx']:
        if arm not in d[split]:
            continue
        x = d[split][arm]
        vals = [split, LBL.get(arm, arm), round(x['T10']['ce'], 4),
                round(x['T10']['val_ce'], 4), round(x['T10']['acc'], 4),
                round(x['T10']['macro'], 4), round(x['T6']['acc'], 4),
                round(x['T4']['acc'], 4), round(x['typical7_macro'], 4)]
        for j, v in enumerate(vals):
            ws.cell(r, 1 + j, v)
        r += 1
    r += 1
ws.column_dimensions['A'].width = 8
ws.column_dimensions['B'].width = 18
for j in range(3, 10):
    ws.column_dimensions[openpyxl.utils.get_column_letter(j)].width = 14

# ---- 分类法对比（Δacc vs 同节 none，随分类法粗化）
ws2 = wb.create_sheet('分类法对比')
ws2.cell(1, 1, '条件化增益 Δacc (pp) 随分类法粗化的变化（vs 同节 none；'
               'A_pc_tx/A_mat8 为 2seed 概率集成口径）').font = Font(bold=True)
tax = ['T10', 'T6', 'T4']
tax_lbl = ['T10 10类', 'T6 合并6类', 'T4 广义4类']
r = 3
for split in ['prod', 'room']:
    base = d[split]['A_none']
    ws.cell(r + 0, 1, f'{split} split').font = Font(bold=True)
    for j, h in enumerate(['臂'] + [t + ' Δ' for t in tax] + ['典型7 Δ']):
        ws.cell(r + 1, 1 + j, h).font = Font(bold=True)
    arms = [('pc', 'A_pc'), ('pc_tx(2s集成)', 'A_pc_tx'), ('mat6', 'A_mat6'),
            ('mat7', 'A_mat7'), ('mat8(2s集成)', 'A_mat8'),
            ('C5 pc_ctr', 'B_C5_pc_ctr'), ('gnn(C6)', 'B_C6_gnn')]
    for k, (lbl, arm) in enumerate(arms):
        x = d[split].get(arm)
        if x is None:
            continue
        ws.cell(r + 2 + k, 1, lbl)
        vals = [100 * (x[t]['acc'] - base[t]['acc']) for t in tax]
        vals.append(100 * (x['typical7_macro'] - base['typical7_macro']))
        for j, v in enumerate(vals):
            ws.cell(r + 2 + k, 2 + j, round(v, 2))
    r += len(arms) + 4
ws.column_dimensions['A'].width = 18

wb.save(WB)
print('->', WB, '| sheets:', wb.sheetnames)

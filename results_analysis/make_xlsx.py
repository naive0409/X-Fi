"""make_xlsx.py — 在用户工作簿基础上补混淆矩阵 sheet（xfi 环境，有 openpyxl）。

用法：conda run -n xfi python make_xlsx.py
输入：HAR条件化实验汇总_1225-1228.xlsx（原表） + all_runs_confmat.json
输出：HAR条件化实验汇总_完整版.xlsx（原 4 sheet + 混淆矩阵-prod/room + 混淆转移摘要 + 逐类Δ汇总 + 图目录）
"""
import json
import os

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'HAR条件化实验汇总_1225-1228.xlsx')
DST = os.path.join(HERE, 'HAR条件化实验汇总_完整版.xlsx')

d = json.load(open(os.path.join(HERE, 'all_runs_confmat.json')))
pcd = json.load(open(os.path.join(HERE, 'perclass_delta.json')))
CN = d['class_names']
CN_CN = ['行走', '慢走', '慢跑', '站立静止', '挥手', '打字', '坐下', '起身',
         '跌倒', '弯腰拾物']

HEAD_FILL = PatternFill('solid', fgColor='D9E1F2')
BEST_FILL = PatternFill('solid', fgColor='C6EFCE')


def cm_block(ws, r0, c0, arm, title):
    "在 (r0,c0) 写一个 11x11 混淆矩阵块（含表头），返回 (宽, 高)。"
    cm = np.array(d['arms'][arm]['confusion_matrix'], dtype=np.float64)
    nn = int(cm.sum())
    ws.cell(r0, c0, f'{title}（acc={d["arms"][arm]["accuracy"]:.3f}, '
                    f'n={nn}）').font = Font(bold=True)
    ws.cell(r0 + 1, c0, '真值＼预测')
    for j in range(10):
        ws.cell(r0 + 1, c0 + 1 + j, CN_CN[j]).font = Font(bold=True)
        ws.cell(r0 + 1, c0 + 1 + j).alignment = Alignment(
            horizontal='center', text_rotation=45)
    for i in range(10):
        ws.cell(r0 + 2 + i, c0, CN_CN[i]).font = Font(bold=True)
        tot = cm[i][i]
        for j in range(10):
            rate = cm[i][j] / max(1, cm[i].sum())
            ws.cell(r0 + 2 + i, c0 + 1 + j, round(rate, 3))
    return 12, 12


def main():
    wb = openpyxl.load_workbook(SRC)
    for sn in ['混淆矩阵-prod', '混淆矩阵-room', '混淆转移摘要', '逐类Δ汇总',
               '图目录']:
        if sn in wb.sheetnames:
            del wb[sn]

    # ---- 混淆矩阵 sheet（关键臂并排）
    key_sets = {
        '混淆矩阵-prod': [('prod_none_det', 'none 基线（确定性）'),
                          ('prod_pc_det', '普通点云 pc'),
                          ('prod_mat8_2s', 'mat8（2seed 池化）'),
                          ('prod_none_map', '仅辐射图 none_map'),
                          ('prod_pc_ctr', 'pc+对比对齐 C5'),
                          ('prod_gnn', 'Delaunay GNN C6')],
        '混淆矩阵-room': [('room_none_det', 'none 基线（确定性）'),
                          ('room_pc_det', '普通点云 pc'),
                          ('room_mat8_det', 'mat8（确定性）'),
                          ('room_none_map', '仅辐射图 none_map'),
                          ('room_pc_ctr', 'pc+对比对齐 C5'),
                          ('room_pc_tx_2s', 'pc_tx（2seed 池化）')],
    }
    for sn, arms in key_sets.items():
        ws = wb.create_sheet(sn)
        ws.cell(1, 1, f'{sn}（单元格 = 行归一化率；行 = 真值，列 = 预测；'
                      f'2seed 臂 = 两 run 混淆矩阵求和后归一）').font = Font(
            bold=True)
        for k, (arm, title) in enumerate(arms):
            r0, c0 = 3, 2 + k * 12
            w, h = cm_block(ws, r0, c0, arm, title)
            ws.column_dimensions[get_column_letter(c0)].width = 14
            for j in range(1, 11):
                ws.column_dimensions[get_column_letter(c0 + j)].width = 8
        ws.freeze_panes = 'C5'

    # ---- 混淆转移摘要（关注的 真值→预测 对 × 全臂）
    ws = wb.create_sheet('混淆转移摘要')
    ws.cell(1, 1, '关注的混淆对（行归一化率；none 两列 = 非确定性/确定性基线；'
                  '其余 = 环境臂）').font = Font(bold=True)
    pairs = [('bend_pickup', 'stand_up', '弯腰拾物→起身'),
             ('bend_pickup', 'sit_down', '弯腰拾物→坐下'),
             ('bend_pickup', 'walk_slow', '弯腰拾物→慢走'),
             ('walk', 'walk_slow', '行走→慢走'),
             ('walk', 'bend_pickup', '行走→弯腰拾物'),
             ('sit_down', 'walk_slow', '坐下→慢走（room 主转移）'),
             ('sit_down', 'stand_up', '坐下→起身'),
             ('fall', 'walk', '跌倒→行走'),
             ('fall', 'lie?', '跌倒→（占位）')]
    pairs = [p for p in pairs if p[1] in CN]
    arm_cols = [('none(非确定)', 'prod_none', 'room_none'),
                ('none(确定)', 'prod_none_det', 'room_none_det'),
                ('pc', 'prod_pc', 'room_pc'),
                ('pc(det)', 'prod_pc_det', 'room_pc_det'),
                ('onehot', 'prod_onehot', 'room_onehot'),
                ('pc_tx(2s)', 'prod_pc_tx_2s', 'room_pc_tx_2s'),
                ('mat6', 'prod_mat6', 'room_mat6'),
                ('mat7', 'prod_mat7', 'room_mat7'),
                ('mat8(2s)', 'prod_mat8_2s', 'room_mat8_2s'),
                ('mat8(det)', 'prod_mat8_ctr', 'room_mat8_det'),
                ('pc_map', 'prod_pc_map', 'room_pc_map'),
                ('none_map', 'prod_none_map', 'room_none_map'),
                ('pc_ctr', 'prod_pc_ctr', 'room_pc_ctr'),
                ('pctx_ctr', 'prod_pctx_ctr', 'room_pctx_ctr'),
                ('gnn', 'prod_gnn', 'room_gnn'),
                ('gnn_ctr', 'prod_gnn_ctr', 'room_gnn_ctr'),
                ('mat8_ctr', 'prod_mat8_ctr', 'room_mat8_ctr')]
    ws.cell(2, 1, '混淆对').font = Font(bold=True)
    ws.cell(2, 2, 'split').font = Font(bold=True)
    for j, (lbl, _, _) in enumerate(arm_cols):
        ws.cell(2, 3 + j, lbl).font = Font(bold=True)
        ws.cell(2, 3 + j).alignment = Alignment(
            horizontal='center', text_rotation=45)
    r = 3
    for split in ['prod', 'room']:
        for ti, tj, lbl in pairs:
            ws.cell(r, 1, lbl)
            ws.cell(r, 2, split)
            i, j = CN.index(ti), CN.index(tj)
            for k, (_, pa, ra) in enumerate(arm_cols):
                arm = pa if split == 'prod' else ra
                if arm not in d['arms']:
                    continue
                cm = np.array(d['arms'][arm]['confusion_matrix'])
                rate = cm[i, j] / max(1, cm[i].sum())
                c = ws.cell(r, 3 + k, round(rate, 3))
                if arm in ('prod_none_det', 'room_none_det', 'prod_none',
                           'room_none') and split == 'prod' and \
                        arm in ('prod_none_det', 'prod_none'):
                    c.font = Font(bold=True)
            r += 1
    ws.column_dimensions['A'].width = 18
    ws.column_dimensions['B'].width = 8

    # ---- 逐类Δ汇总
    ws = wb.create_sheet('逐类Δ汇总')
    ws.cell(1, 1, '逐类环境条件化平均 Δ（10 环境臂均值，相对同 split none；'
                  '单位 pp）与方向一致臂数（↑正/↓负，阈值 ±1pp）').font = Font(
        bold=True)
    hdr = ['类别', 'prod 平均Δ', 'prod ↑', 'prod ↓', 'prod 臂数',
           'room 平均Δ', 'room ↑', 'room ↓', 'room 臂数', 'room-prod 差']
    for j, h in enumerate(hdr):
        ws.cell(3, 1 + j, h).font = Font(bold=True)
    for i, c in enumerate(CN):
        pr, rm = pcd['prod'][c], pcd['room'][c]
        vals = [CN_CN[i], round(pr['mean'], 2), pr['pos'], pr['neg'], pr['n'],
                round(rm['mean'], 2), rm['pos'], rm['neg'], rm['n'],
                round(rm['mean'] - pr['mean'], 2)]
        for j, v in enumerate(vals):
            ws.cell(4 + i, 1 + j, v)
        if pr['mean'] > 1 and rm['mean'] > 1:
            for j in range(1, 11):
                ws.cell(4 + i, j).fill = BEST_FILL
    ws.column_dimensions['A'].width = 12

    # ---- 图目录
    ws = wb.create_sheet('图目录')
    figs = [('fig_cm_prod.png', '见过场景混淆矩阵网格（6 关键臂，行归一化%）'),
            ('fig_cm_room.png', '未见场景混淆矩阵网格（6 关键臂）'),
            ('fig_cm_diff.png', '环境臂均值 - none 差分热力图（prod/room）'
             '——混淆转移直接可见'),
            ('fig_perclass_delta.png', '逐类环境平均 Δ 分组柱状（标注方向一致率）'),
            ('fig_seen_vs_unseen.png', '逐类 seen vs unseen Δ 散点（四象限）'),
            ('fig_confusion_transfer.png', '弯腰拾物/行走 真值行去向变化')]
    ws.cell(1, 1, '图目录（PNG 在 figs/ 子目录）').font = Font(bold=True)
    for i, (fn, desc) in enumerate(figs):
        ws.cell(3 + i, 1, fn).font = Font(bold=True)
        ws.cell(3 + i, 2, desc)
    ws.column_dimensions['A'].width = 30
    ws.column_dimensions['B'].width = 60

    wb.save(DST)
    print('->', DST)


if __name__ == '__main__':
    main()

"""点云条件化模型（Phase PC；组合而非改动——csi_jepa/model.py 与 floorplan.py 零改动）。

PointPatchTokenizer  环境点云 -> K 个 patch token（Point-MAE 式连续 patch，跳过
                     dVAE——dVAE 留二期消融）：FPS 中心 + kNN 分组（非学习，逐场景
                     预计算缓存，与 DLocRasterBuilder 的"栅格常驻内存"同模式）->
                     Mini-PointNet（共享 MLP + max-pool）per-patch embed；位置编码 =
                     度量式 MLP(patch 中心 xyz 按 bbox 归一化)（跨场景迁移友好，与
                     AP 连续坐标 token 同哲学）。geo_dropout（Sonata）：训练期以
                     概率 p 把中心坐标置零——防绝对位置记忆捷径（Phase B 查表教训
                     的"预防版"）。
OneHotPatchEncoder   查表对照：场景 id embedding 广播到 K 个 patch 位置 + 度量式
                     位置编码（"id+坐标"能给的 = patch 内容几何给不了的差值）。
PCSIJEPA             [pc tokens K; csi tokens 8] 单 encoder（结构镜像 FPCSIJEPA，
                     MUSE-FM 可比拼接、场景 tokens 保留到输出）；CSI tokenizer
                     (2,256) patch(2,32) -> grid (1,8)；csi_only_view() 供
                     CSIEMATargetEncoder 做场景无关 EMA 目标；full_view() 供
                     target_mode='dual'（Sonata 式：EMA 目标含 pc 位置——对照消融，
                     重开 D47"场景恒定输出"风险，默认不用）。
P1Head / P2Head      物理辅助：池化 pc tokens -> 逐 (TX,频带) mean|CSI|（8 维，
                     槽位=8 防场景查表）/ 逐 TX 路径统计 (3)。无参数 LN 两侧在
                     训练脚本内施加（D17/D30 纪律）。
"""

import numpy as np
import torch
from torch import nn

from csi_jepa.model import CSITokenizer
from jepa_modules import PreLNBlock

def apply_feat_norm(pts, mean, std, log_sigma=False):
    """点云附加列标准化（D94b，泛化版）：可选 col3 log10（σ 列，消 metal
    σ=1e7 量纲爆炸），然后 cols[3:] 按训练集逐列 mean/std 做 z-score 并截断 ±4。
    pts: (N,D≥3) [x,y,z,feat...]；mean/std 长度 = D-3，与 cols[3:] 对齐。"""
    pts = np.asarray(pts, dtype=np.float32).copy()
    if pts.shape[1] <= 3:
        return pts
    if log_sigma:
        pts[:, 3] = np.log10(np.maximum(pts[:, 3], 1e-12))
    m = np.asarray(mean, dtype=np.float32)
    s = np.maximum(np.asarray(std, dtype=np.float32), 1e-6)
    k = pts.shape[1] - 3
    assert len(m) >= k and len(s) >= k, (pts.shape, m.shape, s.shape)
    pts[:, 3:] = (pts[:, 3:] - m[:k]) / s[:k]
    pts[:, 3:] = np.clip(pts[:, 3:], -4.0, 4.0)
    return pts


def apply_mat_norm(pts, mean, std):
    """材质/辐射附加列标准化：col3 σ 先 log10，再 z-score（见 apply_feat_norm）。
    pts: (N,D≥3) [x,y,z,σ,ε,t,(I_tx),(I_rx)]。"""
    return apply_feat_norm(pts, mean, std, log_sigma=True)


# ---------------------------------------------------------------- patch 预计算
def build_scene_patches(xyz, n_patches=64, patch_size=32, seed=3407):
    """(N,D≥3) 点云 -> dict(centers (K,3), patches (K,S,D), center_norm (K,3))。

    FPS 选中心（确定性首点 = 距质心最远点，避免逐场景随机）、kNN 分组、中心坐标
    按 bbox 归一化到 [-1,1]（跨场景共享同一编码空间）。numpy 预计算、
    场景级缓存（点云是静态量，与 DLocRasterBuilder 同模式）。
    D=3 为 xyz（原协议）；D>3 时附加列（如材质 σ/ε/t、辐射强度）随 patch 内容
    携带，bbox/距离/center_norm 仍只按 xyz 列计算（位置语义不变）。
    **D94b 修正**：patches 的 xyz 列也按 bbox 归一化到 [-1,1]（与 center_norm
    同一坐标系）——此前 patches 为米制绝对坐标而 PointPatchTokenizer 减的是
    center_norm（[-1,1]），相对坐标错配（均值差 ~4m）；附加列保持调用方已
    标准化的特征（见 apply_mat_norm）。"""
    xyz = np.asarray(xyz, dtype=np.float64)
    assert xyz.ndim == 2 and xyz.shape[1] >= 3, xyz.shape
    geo = xyz[:, :3]                                   # 位置语义列
    lo, hi = geo.min(axis=0), geo.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    n = len(xyz)
    k = min(n_patches, n)

    # FPS：首点 = 距质心最远（确定性、无 rng）
    c0 = int(np.argmax(np.linalg.norm(geo - geo.mean(axis=0), axis=1)))
    sel = np.empty(k, dtype=np.int64)
    sel[0] = c0
    dist = np.linalg.norm(geo - geo[c0], axis=1)
    for i in range(1, k):
        j = int(np.argmax(dist))
        sel[i] = j
        dist = np.minimum(dist, np.linalg.norm(geo - geo[j], axis=1))
    centers = geo[sel]
    # kNN 分组：每中心取 patch_size 近邻（含中心自身；点数 < patch_size 时循环补）
    d2 = ((geo[None, :, :] - centers[:, None, :]) ** 2).sum(-1)     # (K, N)
    idx = np.argsort(d2, axis=1)[:, :patch_size]
    patches = xyz[idx].copy()                                       # (K, S, D)
    patches[:, :, :3] = 2.0 * (patches[:, :, :3] - lo) / span - 1.0  # xyz 归一 [-1,1]
    center_norm = 2.0 * (centers - lo) / span - 1.0                 # [-1,1]^3
    return {'centers': centers.astype(np.float32),
            'patches': patches.astype(np.float32),
            'center_norm': center_norm.astype(np.float32)}


class PatchProvider:
    """场景级 patch 缓存（key -> dict）；dict 直接喂 tokenizer（torch 侧再 to GPU）。"""

    def __init__(self, n_patches=64, patch_size=32):
        self.n_patches, self.patch_size = n_patches, patch_size
        self._cache = {}

    def get(self, key, xyz):
        if key not in self._cache:
            seed = (hash(key) % (2 ** 31)) + 17
            self._cache[key] = build_scene_patches(
                xyz, self.n_patches, self.patch_size, seed=seed)
        return self._cache[key]


# ---------------------------------------------------------------- 模型件
class PointPatchTokenizer(nn.Module):
    """patch (K,S,D) -> token (K,dim)：Mini-PointNet + 度量式位置编码。
    D=3 为原协议（xyz）；D>3 时附加列（材质/辐射强度）经 in_dim 进入 patch 内容。"""

    def __init__(self, dim=256, geo_dropout=0.0, in_dim=3):
        super().__init__()
        self.geo_dropout = float(geo_dropout)
        self.in_dim = int(in_dim)
        self.pnet = nn.Sequential(
            nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, dim))   # Mini-PointNet
        self.pos_mlp = nn.Sequential(
            nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))   # 度量式 pos（Sonata
            # 几何 dropout 的作用点：训练期把 center_norm 置零 -> pos 退化为纯偏置）
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, patches, center_norm):
        # patches (B,K,S,D)：xyz 列已与 center_norm 同系归一化到 [-1,1]（D94b
        # 修正；build_scene_patches 负责）；D>3 附加列（已标准化材质/辐射）直通。
        # 局部坐标 = xyz 列减中心；位置语义只在 xyz 上
        if patches.shape[-1] > 3:
            rel = torch.cat([patches[..., :3] - center_norm.unsqueeze(2),
                             patches[..., 3:]], dim=-1)
        else:
            rel = patches - center_norm.unsqueeze(2)             # patch 内局部坐标
        h = self.pnet(rel).max(dim=2).values                     # (B,K,dim)
        cn = center_norm
        if self.training and self.geo_dropout > 0:
            drop = (torch.rand(cn.shape[0], 1, 1, device=cn.device)
                    < self.geo_dropout).float()
            cn = cn * (1.0 - drop)                               # 整样本置零
        return self.norm_out(h + self.pos_mlp(cn))


class OneHotPatchEncoder(nn.Module):
    """查表对照（BG3 对应物）：场景 id embedding 广播到 K 位置 + 同款度量 pos。
    'id + 中心坐标' 给不了 patch 内容几何——差值即点云内容的净贡献。"""

    def __init__(self, n_scenarios, dim=256):
        super().__init__()
        self.emb = nn.Embedding(n_scenarios, dim)
        self.pos_mlp = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.norm_out = nn.LayerNorm(dim)
        nn.init.trunc_normal_(self.emb.weight, std=0.02)

    def forward(self, center_norm, scenario_id):
        h = self.emb(scenario_id).unsqueeze(1).expand(-1, center_norm.shape[1], -1)
        return self.norm_out(h + self.pos_mlp(center_norm))


class RadiationMapEncoder(nn.Module):
    """C3（D97）：ChannelFM-GT Eq.1–2 式坐标辐射图 → tokens。

    输入 (B, C, R, R) 俯视网格：通道 = TX / 合并 RX（圆内 = 节点高度/3，圆外 0），
    由调用方按场景 bbox + 收发坐标渲染（下游 MapBank 缓存）。3 层 stride-2 卷积
    → 1×1 升维 → 自适应池化 out_grid×out_grid → 展平 tokens。独立于点云支路
    （模态分离——与逐点 I_tx 标量列的"涂色"式注入相对）。"""

    def __init__(self, dim=256, in_ch=2, out_grid=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, 2, 1), nn.GELU(),      # R   → R/2
            nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(),         # R/2 → R/4
            nn.Conv2d(64, 128, 3, 2, 1), nn.GELU(),        # R/4 → R/8
            nn.Conv2d(128, dim, 1), nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(out_grid)
        self.norm = nn.LayerNorm(dim)

    def forward(self, img):
        h = self.pool(self.net(img))                       # (B, dim, og, og)
        h = h.flatten(2).transpose(1, 2)                   # (B, og², dim)
        return self.norm(h)


class DelaunayGNNSceneEncoder(nn.Module):
    """C6（D97）：SigMap (Map-as-a-Prompt) 式 Delaunay 图 GNN 场景编码器。

    节点 = 环境点（xyz[, 材质列]）；邻接 = 2D Delaunay (x,y) 三角化的边（双向）；
    2 轮 mean-aggregate 消息传递（残差）；按 patch 中心（复用 build_scene_patches
    的 FPS 中心）软分配聚合出 K 个场景 tokens。替代 PointPatchTokenizer 的
    "kNN 邻接 + Mini-PointNet"——保留显式三角邻接结构。"""

    def __init__(self, dim=256, in_dim=3, rounds=2):
        super().__init__()
        self.node_mlp = nn.Sequential(
            nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, dim))
        self.rounds = rounds
        self.up = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim), nn.GELU(),
                          nn.Linear(dim, dim)) for _ in range(rounds)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, nodes, edge_index, assign):
        "nodes (M,in_dim) / edge_index (2,E) / assign (K,M) 行归一化 → (K,dim)。"
        h = self.node_mlp(nodes)
        for r in range(self.rounds):
            agg = torch.zeros_like(h)
            agg.index_add_(0, edge_index[0], h[edge_index[1]])
            deg = torch.zeros(h.size(0), 1, device=h.device)
            deg.index_add_(0, edge_index[0],
                           torch.ones(edge_index.size(1), 1, device=h.device))
            h = h + self.up[r](agg / deg.clamp(min=1.0))
        tok = assign @ h                                   # (K, dim)
        return self.norm(tok)


class _CSIOnlyView(nn.Module):
    """CSI-only 前向视图（共享子模块引用）——CSIEMATargetEncoder deepcopy 目标：
    目标分支 forward = 完整 CSI、无掩码、无场景（Phase B 验证设计）。"""

    def __init__(self, tokenizer, norm_in, blocks, norm_out):
        super().__init__()
        self.tokenizer, self.norm_in = tokenizer, norm_in
        self.blocks, self.norm_out = blocks, norm_out

    def forward(self, csi):
        h = self.norm_in(self.tokenizer(csi))
        for blk in self.blocks:
            h = blk(h)
        return self.norm_out(h)


class _FullView(nn.Module):
    """[pc; csi] 全 token 视图（target_mode='dual' 专用；共享子模块引用）。
    EMA 目标含 pc 位置 -> 被掩 pc token 也有潜空间预测目标（Sonata 式）。"""

    def __init__(self, tokenizer, scene, patch_net, norm_in, blocks, norm_out):
        super().__init__()
        self.tokenizer = tokenizer
        self.scene, self.patch_net = scene, patch_net
        self.norm_in, self.blocks, self.norm_out = norm_in, blocks, norm_out

    def forward(self, csi, patches, center_norm, scenario_id=None):
        c = self.norm_in(self.tokenizer(csi))
        if self.scene is not None:                             # onehot
            s = self.scene(center_norm, scenario_id)
        elif self.patch_net is not None:                       # pc
            s = self.patch_net(patches, center_norm)
        else:
            s = None
        if s is not None:
            c = torch.cat([s, c], dim=1)
        for blk in self.blocks:
            c = blk(c)
        return self.norm_out(c)


class PCSIJEPA(nn.Module):
    """[pc K; csi 8] 单 encoder。scene_mode: 'pc'（主）/ 'onehot'（查表对照）/ 'none'。

    n_scene_tokens = K（pc/onehot）或 0（none）；CSI grid = (1, 8) = 8 tokens
    （patch_c=2 覆盖 re/im 两行，patch_t=32 -> 8 频带；P1 的 8 维与之一一对应）。"""

    def __init__(self, dim=256, depth=8, num_heads=4, ffn_dim=1024, dropout=0.0,
                 scene_mode='pc', n_scenarios=8, n_patches=64, csi_channels=2,
                 csi_time_steps=256, csi_patch_c=None, csi_patch_t=32,
                 geo_dropout=0.0, pc_in_dim=3, use_cls=False,
                 scene_fusion='concat', map_in_ch=0, map_out_grid=4,
                 scene_tokenizer='patch'):
        """csi_patch_c/patch_t：CSI token 化 patch（缺省 = 全通道 × 32 → sionna
        grid (1,8)；room638 HAR：channels=90/time=1600/patch(30,100) → grid
        (3,16)=48 token，每 token = 一条 RX × 100 包（~0.22s））。pc_in_dim：
        点云 patch 特征维度（3=xyz 原协议；6/7/8=ChannelFM-GT 式材质点云）。
        use_cls：在 token 序列最前追加一个可学习 [CLS] token（下游 α-2 读出实验；
        预训默认关闭，旧 ckpt 无此参数 → strict=False 时随机初始化）。
        scene_fusion：场景条件化融合方式（D94 机制仿照实验）：
          concat = 原协议 [scene; csi] 同序列；
          film   = 场景池化向量 -> (γ,β) 调制 CSI token（只变换序列，不占用 token 槽）；
          cross  = CSI token 编码后 cross-attention 读取 scene tokens（ChannelFM-GT
                   式分模态编码 + 跨模态融合的轻量版）；
          motion_gate = concat + 物理门控（D101 Point 3）：从 CSI 直接可算的运动
                   统计量（时域波动/差分能量/子载波分布）→ 零初始化标量门
                   g ∈ (0,2) 缩放场景 token（初始 = concat 行为）。film/cross
                   负结果（D100）后的机制设计：让"环境读取强度"显式成为运动
                   状态的函数，门值逐窗可解释（g per class 即交互方式证据）。"""
        super().__init__()
        assert scene_mode in ('pc', 'onehot', 'none')
        assert scene_fusion in ('concat', 'film', 'cross', 'motion_gate',
                                'token_gate')
        assert scene_tokenizer in ('patch', 'gnn')
        self.scene_mode = scene_mode
        self.scene_fusion = scene_fusion
        self.scene_tokenizer = scene_tokenizer
        patch_c = csi_patch_c if csi_patch_c is not None else csi_channels
        self.tokenizer = CSITokenizer(csi_channels, csi_time_steps,
                                      patch_c=patch_c, patch_t=csi_patch_t, dim=dim,
                                      input_norm='channel_std')
        # 场景支路参数初始化用独立 RNG 流：消耗后恢复到分支前状态，使
        # scene_mode {pc,onehot,none} 在相同 seed 下共享模块（blocks/norm/
        # mask_token/下游 head 与 DataLoader 随机序）初始化完全一致——
        # 否则 pc 支路建参消耗全局 RNG，pc vs none 对比被初始化+数据序混淆。
        _rng_state = torch.get_rng_state()
        if scene_mode == 'pc':
            if scene_tokenizer == 'gnn':                   # C6：Delaunay GNN（D97）
                self.patch_net = DelaunayGNNSceneEncoder(dim, in_dim=pc_in_dim)
            else:
                self.patch_net = PointPatchTokenizer(dim, geo_dropout,
                                                     in_dim=pc_in_dim)
            self.scene = None
        elif scene_mode == 'onehot':
            self.patch_net = None
            self.scene = OneHotPatchEncoder(n_scenarios, dim)
        else:
            self.patch_net = None
            self.scene = None
        torch.set_rng_state(_rng_state)
        self.geo_dropout = float(geo_dropout)
        self.norm_in = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList(
            [PreLNBlock(dim, num_heads, ffn_dim, dropout) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.use_cls = bool(use_cls)
        if self.use_cls:                                  # α-2 读出实验：[CLS] token
            self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        # 融合模块建参同样隔离 RNG → 同 seed 下 concat/film/cross 共享模块与
        # 下游 head 初始化逐位一致（fusion 是唯一变量）。
        self.film = None
        self.cross_attn = None
        self.cross_norm = None
        self.motion_gate = None
        self.token_gate = None
        self.last_gate = None
        if scene_mode != 'none' and scene_fusion != 'concat':
            _fs = torch.get_rng_state()
            if scene_fusion == 'film':
                self.film = nn.Sequential(
                    nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2 * dim))
                nn.init.zeros_(self.film[-1].weight)       # 初始恒等调制
                nn.init.zeros_(self.film[-1].bias)
            elif scene_fusion == 'cross':
                self.cross_norm = nn.LayerNorm(dim)
                self.cross_attn = nn.MultiheadAttention(
                    dim, num_heads, dropout=dropout, batch_first=True)
            elif scene_fusion == 'motion_gate':
                self.register_buffer('mf_mean', torch.zeros(5))
                self.register_buffer('mf_var', torch.ones(5))
                self.motion_gate = nn.Linear(5, 1)
                nn.init.zeros_(self.motion_gate.weight)    # 初始 g≡1 = concat 行为
                nn.init.zeros_(self.motion_gate.bias)
            elif scene_fusion == 'token_gate':
                # GMU/ODConv 式：门由 [CSI 内容池化; 运动统计量] 联合生成，
                # 逐环境 patch 一个门值；零初始化 → 初始 g≡1（=concat 行为）
                self.register_buffer('mf_mean', torch.zeros(5))
                self.register_buffer('mf_var', torch.ones(5))
                self.token_gate = nn.Linear(dim + 5, int(n_patches))
                # n_scene_tokens 在其后才赋值，此处两者恒等（pc/onehot 均为 n_patches）
                nn.init.zeros_(self.token_gate.weight)
                nn.init.zeros_(self.token_gate.bias)
            torch.set_rng_state(_fs)
        # C3：坐标辐射图编码器（RNG 隔离；--use-map 时由下游传 map_img）
        self.map_net = None
        self.n_map_tokens = 0
        if map_in_ch > 0:
            _fm = torch.get_rng_state()
            self.map_net = RadiationMapEncoder(dim, in_ch=map_in_ch,
                                               out_grid=map_out_grid)
            self.n_map_tokens = map_out_grid * map_out_grid
            torch.set_rng_state(_fm)
        self.n_patches = n_patches
        self.n_scene_tokens = 0 if scene_mode == 'none' else n_patches
        self.csi_grid = (csi_channels // patch_c, csi_time_steps // csi_patch_t)
        self.num_tokens = self.n_scene_tokens + self.csi_grid[0] * self.csi_grid[1]
        self._csi_view = _CSIOnlyView(self.tokenizer, self.norm_in, self.blocks,
                                      self.norm_out)
        self._full_view = (_FullView(self.tokenizer, self.scene, self.patch_net,
                                     self.norm_in, self.blocks, self.norm_out)
                           if scene_mode != 'none' else None)

    def csi_only_view(self):
        return self._csi_view

    def full_view(self):
        assert self._full_view is not None, 'full_view 需要 scene_mode != none'
        return self._full_view

    def _motion_feats(self, csi):
        """部署可算的运动统计量（|CSI| 直接推导，无标签）：标准化后 5 维。
        f1-f3（v1）：时域波动 / 差分能量 / 子载波分布宽度——编码运动量级，
        但对 fall 失效（跌倒窗含运动爆发，快带能量高，门被错误关小）。
        f4-f5（v2，D101 第三步）：低通姿态带（0.3s 段均值）慢变方差与最大
        跃迁——fall/sit/stand_up 的持续贴地/缓慢姿态转移在慢带显著，
        walk 的步态能量集中在快带——给门一条区分遮蔽型运动与接触型姿态的通路。
        """
        a = csi.abs() if torch.is_complex(csi) else csi
        f1 = a.std(dim=2).mean(dim=1)                   # 窗内时域波动
        f2 = a.diff(dim=2).abs().mean(dim=(1, 2))       # 时域差分能量
        f3 = a.std(dim=1).mean(dim=1)                   # 子载波间分布宽度
        K = max(1, a.size(2) // 10)                     # 低通核 ≈ 0.3s（300 帧）
        slow = a.unfold(2, K, K).mean(dim=3)            # 慢带（0.3s 段均值）
        f4 = slow.std(dim=2).mean(dim=1)                # 姿态带慢变方差
        f5 = slow.diff(dim=2).abs().amax(dim=2).mean(dim=1)  # 姿态带最大跃迁
        f = torch.stack([f1, f2, f3, f4, f5], dim=1)
        if self.training:
            with torch.no_grad():                       # EMA 统计（训练期更新，
                m = f.mean(dim=0)                       # 评测期冻结 → 确定性）
                v = f.var(dim=0, unbiased=False)
                self.mf_mean.mul_(0.99).add_(0.01 * m)
                self.mf_var.mul_(0.99).add_(0.01 * v)
        return (f - self.mf_mean) / torch.sqrt(self.mf_var.clamp_min(1e-8))

    def forward(self, csi, token_mask=None, patches=None, center_norm=None,
                scenario_id=None, scene_tokens=None, map_img=None):
        """token_mask: (B, 8) bool 只作用于 CSI 位置 -> (B, num_tokens, dim)。

        scene_tokens 直通入口（与 FPCSIJEPA 同模式）：调用方按唯一场景分组编码后
        gather 传入，避免批内重复栅格/点云编码（脚本侧 forward_scene_grouped）。"""
        c = self.norm_in(self.tokenizer(csi))
        if token_mask is not None:
            c = torch.where(token_mask.unsqueeze(-1), self.mask_token, c)
        if scene_tokens is not None:
            s = scene_tokens
        elif self.scene_mode == 'pc':
            s = self.patch_net(patches, center_norm)
        elif self.scene_mode == 'onehot':
            s = self.scene(center_norm, scenario_id)
        else:
            s = None
        if s is not None and self.scene_fusion == 'film':
            gamma, beta = self.film(s.mean(dim=1)).chunk(2, dim=-1)
            x = c * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        elif s is not None and self.scene_fusion == 'motion_gate':
            g = 1.0 + torch.tanh(self.motion_gate(
                self._motion_feats(csi)))              # (B,1) ∈ (0,2)，零初始化 g≡1
            self.last_gate = g.detach().squeeze(-1)    # 逐窗门值（可解释性收集）
            s = s * g.unsqueeze(-1)                    # 环境读取强度 = f(运动状态)
            x = torch.cat([s, c], dim=1)
        elif s is not None and self.scene_fusion == 'token_gate':
            f = self._motion_feats(csi)
            gate_in = torch.cat([c.mean(dim=1), f], dim=1)   # 内容主导 + 物理辅助
            g = 1.0 + torch.tanh(self.token_gate(gate_in))   # (B, n_scene)
            self.last_gate = g.detach()                      # 逐 patch 门矩阵
            s = s * g.unsqueeze(-1)
            x = torch.cat([s, c], dim=1)
        elif s is not None and self.scene_fusion == 'concat':
            x = torch.cat([s, c], dim=1)
        else:
            x = c
        if self.map_net is not None and map_img is not None:
            x = torch.cat([self.map_net(map_img), x], dim=1)   # map tokens 置于最前
        if self.use_cls:                                  # [CLS] 置于序列最前
            x = torch.cat([self.cls_token.expand(x.size(0), -1, -1), x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        if s is not None and self.scene_fusion == 'cross':
            q = x
            attn, _ = self.cross_attn(self.cross_norm(q), s, s,
                                      need_weights=False)
            x = q + attn
        return self.norm_out(x)


class P1Head(nn.Module):
    """物理辅助 P1：池化 pc tokens -> 逐 (TX, 频带) mean|CSI|（1x8=8 维）。
    输出槽位是频带而非场景——场景身份必须经场景表征传导（防查表，Phase B 教训）。
    无参数 LN 两侧在训练脚本内施加。"""

    def __init__(self, dim=256, n_bands=8):
        super().__init__()
        self.fc = nn.Linear(dim, n_bands)

    def forward(self, scene_tokens):
        "scene_tokens: (B, S, dim) pc 位置切片 -> (B, 8)。"
        return self.fc(scene_tokens.mean(dim=1))


class P2Head(nn.Module):
    """物理辅助 P2：池化 pc tokens -> 逐 TX 路径统计回归。
    scene 模式（out_dim=3）= 每场景聚合统计 [mean n_paths, median first_delay_ns,
    mean sum_gain_db]（绝对量纲差异大 -> 目标标准化后在标准化域回归）；
    rich 模式（out_dim=11）= 逐快照目标 [8 频带功率; n_paths; first_delay_ns;
    gain_db]（随 UE 位置变化——onehot 的 id 只能背每场景均值，判别力所在；
    目标取样本真实物理，不随 shuffled 置换）。"""

    def __init__(self, dim=256, out_dim=3):
        super().__init__()
        self.fc = nn.Linear(dim, out_dim)

    def forward(self, scene_tokens):
        return self.fc(scene_tokens.mean(dim=1))


class CenterAuxHead(nn.Module):
    """Point-JMAE 式中心点辅助：被掩 patch 位置预测其中心坐标（归一化域，L2）。"""

    def __init__(self, dim=256):
        super().__init__()
        self.fc = nn.Linear(dim, 3)

    def forward(self, tokens):
        "tokens: (B, K, dim) pc 位置切片 -> (B, K, 3)。"
        return self.fc(tokens)

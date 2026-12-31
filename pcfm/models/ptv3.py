"""Base Point Transformer V3 (PTv3-style) for 2D or 3D point sets.
The coordinate dimension D (2 or 3) is read from the input.

  1. Serialization: points are sorted along space-filling curves (Z-order, Hilbert, and their transposed versions).
  2. Patch attention: the sorted sequence is cut into fixed-size patches; attention only inside a patch.
  3. Patch interaction: "Shift Order" (block i uses curve i mod 4) + "Shuffle Order" (random curve order per stage, training only).
  4. xCPE: conditional positional encoding = conv over spatial neighbours + linear + norm, added with a skip, before attention.
  5. Pre-norm blocks (xCPE -> LN -> attention -> LN -> MLP), all with residuals.
  6. U-Net: 4 encoder stages with pooling, decoder stages with unpooling + skip connections.

Additions:
  * xCPE: depthwise 3x3 (2D) / 3x3x3 (3D) conv on a dense grid (scatter points -> grid, conv, gather back) instead of a sparse conv.
  * Pooling: merge `stride` consecutive points along the Z-curve (fixed point count) instead of merging points in the same grid cell.
  * Number of points per cloud must be fixed and divisible by stride**(stages-1) (2D: 256 -> 128 -> 64 -> 32; 3D: 2048 -> 1024 -> 512 -> 256).
  * LayerNorm in the pooling layers by default (pool_norm="bn" gives BatchNorm as in the paper). No drop-path.

No time/class conditioning inside the blocks (time + class embedding is merely added to the input features)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from pcfm.models.layers import FourierEmbed, LabelEmbedder, TimestepEmbedder

ORDERS = ("z", "z-trans", "hilbert", "hilbert-trans")


# serialization
def _quantize(coord, bits, extent):
    n = 1 << bits
    return ((coord + extent) / (2 * extent) * n).floor().long().clamp_(0, n - 1)


def _interleave(axes, bits):
    """bit i of axis d goes to position D*i + (D-1-d): axis 0 is the most significant of every bit group"""
    D, code = len(axes), torch.zeros_like(axes[0])
    for i in range(bits):
        for d, a in enumerate(axes):
            code = code | (((a >> i) & 1) << (D * i + (D - 1 - d)))
    return code

def _z_code(x, y, bits):
    return _interleave([x, y], bits)

def _hilbert_code(x, y, bits):
    """vectorised version of the classic xy2d algorithm (2D)"""
    n = 1 << bits
    d = torch.zeros_like(x)
    s = n >> 1
    while s > 0:
        rx = ((x & s) > 0).long()
        ry = ((y & s) > 0).long()
        d = d + s * s * ((3 * rx) ^ ry)
        flip = (ry == 0) & (rx == 1)
        x = torch.where(flip, n - 1 - x, x)
        y = torch.where(flip, n - 1 - y, y)
        swap = ry == 0
        x, y = torch.where(swap, y, x), torch.where(swap, x, y)
        s >>= 1
    return d


def _hilbert_code_nd(axes, bits):
    """Hilbert index in any dimension, vectorised.
    Used for 3D; the 2D path keeps the classic xy2d above so that 2D results do not change."""
    X = [a.clone() for a in axes]
    n = len(X)
    Q = 1 << (bits - 1)
    while Q > 1:    # inverse undo of the excess work
        P = Q - 1
        for i in range(n):
            bit = (X[i] & Q) > 0
            t = (X[0] ^ X[i]) & P
            x0_inv = X[0] ^ P       # branch 1: invert the low bits of X[0]
            x0_exc, xi_exc = X[0] ^ t, X[i] ^ t        # branch 2: exchange the low bits of X[0] and X[i]
            if i == 0:                                   
                X[0] = torch.where(bit, x0_inv, X[0])
            else:
                X[0] = torch.where(bit, x0_inv, x0_exc)
                X[i] = torch.where(bit, X[i], xi_exc)
        Q >>= 1
    for i in range(1, n):    # Gray encode
        X[i] = X[i] ^ X[i - 1]
    t = torch.zeros_like(X[0])
    Q = 1 << (bits - 1)
    while Q > 1:
        t = torch.where((X[n - 1] & Q) > 0, t ^ (Q - 1), t)
        Q >>= 1
    X = [a ^ t for a in X]
    return _interleave(X, bits)     # transposed form -> single integer


def serialize(coord, order, bits=10, extent=2.0):
    """coord (B,N,D) with D = 2 or 3 -> perm, inv (B,N).
    The '-trans' orders swap the first two axes (as in PTv3).
    """
    g = _quantize(coord, bits, extent)
    axes = [g[..., d] for d in range(g.shape[-1])]
    if order.endswith("trans"):
        axes[0], axes[1] = axes[1], axes[0]
    if order.startswith("z"):
        code = _interleave(axes, bits)
    elif len(axes) == 2:
        code = _hilbert_code(axes[0], axes[1], bits)
    else:
        code = _hilbert_code_nd(axes, bits)
    perm = code.argsort(dim=1)
    return perm, perm.argsort(dim=1)


def cell_index(coord, res, extent=2.0):
    """flat index of the cell of a res^D grid over [-extent, extent]^D (points outside are clamped to the border).
    axis 0 varies fastest, so a (res, ..., res) view of the flat grid is ordered (z, y, x) in 3D and (y, x) in 2D.
    """
    g = ((coord + extent) / (2 * extent) * res).floor().long().clamp_(0, res - 1)
    idx = torch.zeros_like(g[..., 0])
    for d in range(g.shape[-1]):
        idx = idx + g[..., d] * res ** d
    return idx


# building blocks
class XCPE(nn.Module):
    """conditional positional encoding: neighbours in space exchange information (replaces the 3D sparse conv)"""

    def __init__(self, dim, res, ndim=2):
        super().__init__()
        self.res, self.ndim = res, ndim
        Conv = nn.Conv2d if ndim == 2 else nn.Conv3d
        self.conv = Conv(dim, dim, 3, padding=1, groups=dim)        # depthwise
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, cell):
        B, N, C = h.shape
        R, G = self.res, self.res ** self.ndim
        idx = cell.unsqueeze(1).expand(-1, C, -1)                                    # (B,C,N)
        grid = h.new_zeros(B, C, G).scatter_add_(2, idx, h.transpose(1, 2))
        cnt = h.new_zeros(B, 1, G).scatter_add_(2, cell.unsqueeze(1), h.new_ones(B, 1, N))
        grid = (grid / cnt.clamp(min=1)).view(B, C, *([R] * self.ndim))              # mean of the points per cell
        grid = self.conv(grid).view(B, C, G)
        return self.norm(self.proj(grid.gather(2, idx).transpose(1, 2)))             # read back at the points' cells


class PatchAttention(nn.Module):
    """sort along a curve, cut into patches of `patch` points, self-attention inside each patch, undo the sort"""

    def __init__(self, dim, heads, patch):
        super().__init__()
        self.heads, self.patch = heads, patch
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, h, perm, inv):
        B, N, C = h.shape
        P = min(self.patch, N)
        hs = h.gather(1, perm.unsqueeze(-1).expand(-1, -1, C))                       # points in curve order
        pad = (-N) % P
        if pad:                                                                      # borrow the first points to fill the last patch
            hs = torch.cat([hs, hs[:, :pad]], 1)
        T = hs.shape[1]
        qkv = self.qkv(hs).view(B * T // P, P, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])                 # (B*T/P, heads, P, d)
        out = out.transpose(1, 2).reshape(B, T, C)[:, :N]
        out = self.proj(out)
        return out.gather(1, inv.unsqueeze(-1).expand(-1, -1, C))                    # back to the original point order


class PTv3Block(nn.Module):
    """Base PTv3 block: xCPE -> LN -> attention -> LN -> MLP, residuals everywhere. No conditioning."""

    def __init__(self, dim, heads, patch, grid_res, mlp_ratio=4.0, ndim=2):
        super().__init__()
        self.cpe = XCPE(dim, grid_res, ndim)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = PatchAttention(dim, heads, patch)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

    def forward(self, h, st, order_i, c=None):                     # c is accepted and ignored here
        h = h + self.cpe(h, st["cell"])
        h = h + self.attn(self.norm1(h), st["perm"][order_i], st["inv"][order_i])
        return h + self.mlp(self.norm2(h))


class _TokenNorm(nn.Module):
    def __init__(self, dim, kind):
        super().__init__()
        self.kind = kind
        self.norm = nn.LayerNorm(dim) if kind == "ln" else nn.BatchNorm1d(dim)

    def forward(self, x):
        if self.kind == "ln":
            return self.norm(x)
        B, N, C = x.shape
        return self.norm(x.reshape(B * N, C)).view(B, N, C)


class SerializedPool(nn.Module):
    """merge `stride` consecutive points along the first curve: max of the features, mean of the coordinates"""

    def __init__(self, cin, cout, stride=2, norm="ln"):
        super().__init__()
        self.stride = stride
        self.proj, self.norm, self.act = nn.Linear(cin, cout), _TokenNorm(cout, norm), nn.GELU()

    def forward(self, h, coord, st):
        B, N, _ = h.shape
        k = self.stride
        if N % k:
            raise ValueError(f"number of points ({N}) must be divisible by the pooling stride ({k}) at every stage")
        perm, inv = st["perm"][0], st["inv"][0]
        h = self.act(self.norm(self.proj(h)))
        hs = h.gather(1, perm.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        D = coord.shape[-1]
        cs = coord.gather(1, perm.unsqueeze(-1).expand(-1, -1, D))
        h = hs.view(B, N // k, k, -1).max(2).values
        coord = cs.view(B, N // k, k, D).mean(2)
        return h, coord, inv // k                    # parent[i] = index of the coarse token that point i went into


class SerializedUnpool(nn.Module):
    def __init__(self, c_coarse, c_skip, cout):
        super().__init__()
        self.p1, self.n1 = nn.Linear(c_coarse, cout), nn.LayerNorm(cout)
        self.p2, self.n2 = nn.Linear(c_skip, cout), nn.LayerNorm(cout)
        self.act = nn.GELU()

    def forward(self, h_coarse, skip, parent):
        up = self.act(self.n1(self.p1(h_coarse)))
        up = up.gather(1, parent.unsqueeze(-1).expand(-1, -1, up.shape[-1]))        # copy the coarse feature to its children
        return up + self.act(self.n2(self.p2(skip)))


# backbone
class PTv3(nn.Module):
    """(coord (B,N,D), feat (B,N,in_dim)[, c]) -> per-point features (B,N,dec_dims[0]). D = ndim = 2 or 3.
    """
    def __init__(self, in_dim=64, enc_dims=(64, 128, 256, 512), enc_depths=(2, 2, 2, 2), enc_heads=(2, 4, 8, 16),
                 dec_dims=(64, 128, 256), dec_depths=(1, 1, 1), dec_heads=(2, 4, 8),
                 patch=64, grid_res=32, orders=ORDERS, shuffle_orders=True, stride=2, mlp_ratio=4.0,
                 pool_norm="ln", bits=10, extent=2.0, block_cls=PTv3Block, block_kw=None, ndim=2):
        super().__init__()
        S, kw = len(enc_dims), dict(block_kw or {}, ndim=ndim)
        assert len(dec_dims) == len(dec_depths) == len(dec_heads) == S - 1
        self.S, self.orders, self.shuffle_orders, self.bits, self.extent = S, list(orders), shuffle_orders, bits, extent
        self.res = [max(grid_res >> s, 4) for s in range(S)]       # grid resolution of the xCPE per stage
        self.stem = nn.Sequential(nn.Linear(in_dim, enc_dims[0]), nn.LayerNorm(enc_dims[0]), nn.GELU())
        self.down, self.enc, self.up, self.dec = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for s in range(S):
            if s > 0:
                self.down.append(SerializedPool(enc_dims[s - 1], enc_dims[s], stride, pool_norm))
            self.enc.append(nn.ModuleList([block_cls(enc_dims[s], enc_heads[s], patch, self.res[s], mlp_ratio, **kw)
                                           for _ in range(enc_depths[s])]))
        for s in range(S - 1):                                     # decoder stage s goes from stage s+1 to stage s
            coarse = enc_dims[s + 1] if s == S - 2 else dec_dims[s + 1]
            self.up.append(SerializedUnpool(coarse, enc_dims[s], dec_dims[s]))
            self.dec.append(nn.ModuleList([block_cls(dec_dims[s], dec_heads[s], patch, self.res[s], mlp_ratio, **kw)
                                           for _ in range(dec_depths[s])]))
        self.out_dim = dec_dims[0]

    def _stage(self, coord, s):
        perms, invs = [], []
        for o in self.orders:
            p, i = serialize(coord, o, self.bits, self.extent)
            perms.append(p); invs.append(i)
        return dict(perm=perms, inv=invs, cell=cell_index(coord, self.res[s], self.extent))

    def _order_idx(self, n_blocks):
        """Shift Order: block b uses curve b mod K. Shuffle Order: the curve sequence is randomly permuted (training only)."""
        K = len(self.orders)
        base = torch.randperm(K).tolist() if (self.training and self.shuffle_orders) else list(range(K))
        return [base[b % K] for b in range(n_blocks)]

    def forward(self, coord, feat, c=None):
        h = self.stem(feat)
        stages, skips = [], []
        for s in range(self.S):
            if s > 0:
                h, coord, parent = self.down[s - 1](h, coord, stages[-1])
                stages[-1]["parent"] = parent
            st = self._stage(coord, s)
            stages.append(st)
            oi = self._order_idx(len(self.enc[s]))
            for b, blk in enumerate(self.enc[s]):
                h = blk(h, st, oi[b], c)
            skips.append(h)
        for s in reversed(range(self.S - 1)):
            st = stages[s]
            h = self.up[s](h, skips[s], st["parent"])
            oi = self._order_idx(len(self.dec[s]))
            for b, blk in enumerate(self.dec[s]):
                h = blk(h, st, oi[b], c)
        return h


# base generative wrapper
class PointPTv3(nn.Module):
    """Base PTv3 as a flow-matching network: forward(x_t (B,N,D), t (B,), y (B,)) -> (B,N,D), D = in_ch.
    Conditioning is a deliberately weak PLACEHOLDER: time + class embedding is added to input features only."""

    def __init__(self, num_classes, in_ch=2, fourier=8, in_dim=64, cond_dim=256, **backbone_kw):
        super().__init__()
        self.embed = FourierEmbed(in_ch, fourier, in_dim)
        self.t_embed = TimestepEmbedder(cond_dim)
        self.y_embed = LabelEmbedder(num_classes, cond_dim)
        self.cond = nn.Linear(cond_dim, in_dim)
        self.net = PTv3(in_dim=in_dim, ndim=in_ch, **backbone_kw)
        self.out_norm = nn.LayerNorm(self.net.out_dim)
        self.out = nn.Linear(self.net.out_dim, in_ch)
        nn.init.normal_(self.t_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embed.mlp[2].weight, std=0.02)
        nn.init.normal_(self.y_embed.table.weight, std=0.02)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, t, y):
        c = self.t_embed(t) + self.y_embed(y)
        feat = self.embed(x) + self.cond(c).unsqueeze(1)
        return self.out(self.out_norm(self.net(x, feat)))
"""In-context conditioning for the point-cloud DiT and PTv3.

Idea (DiT paper, Peebles & Xie 2023, Sec. 3.2): instead of letting the condition steer every
block through adaLN, the time t and the shape label y become two extra tokens next to the point
tokens. The blocks are plain transformer blocks; points read the condition through attention,
exactly as they read other points. After the last block the two tokens are removed.

    DiT :  [t_tok, y_tok, p_1 ... p_N] -> plain blocks -> drop the 2 tokens -> LayerNorm + Linear

PTv3 needs three extra decisions, because its attention runs inside patches and its U-Net
changes the number of points and channels:
  1. patches  : the 2 condition tokens join EVERY patch's attention. Their updated values are
                averaged over the patches (with patch 256 there is one patch per cloud, so nothing
                is averaged).
  2. pooling  : condition tokens are not merged; they go through the same Linear+LN+GELU as the
                points, so they change width together with the points.
  3. unpooling: like points: coarse condition tokens + skip from the encoder stage.
  Local encoding (xCPE) only applies to points, since condition tokens have no position.
"""
import torch
import torch.nn as nn

from dit import FourierEmbed, TimestepEmbedder
from ptv3 import ORDERS, LocalEncoding, Pool, PointPTv3, Unpool, take

N_COND = 2  # one time token, one label token


def condition_tokens(t_embed, label_embed, t, y, null_label):
    """(B, 2, D): token 0 = time, token 1 = shape label (the 'empty' label if y is None)."""
    if y is None:
        y = torch.full((len(t),), null_label, device=t.device, dtype=torch.long)
    return torch.stack([t_embed(t), label_embed(y)], dim=1)


class PlainBlock(nn.Module):
    """Standard pre-norm transformer block, no conditioning inside (ViT / DiT in-context)."""

    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class PlainFinal(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.linear = nn.Linear(dim, out_dim)

    def forward(self, x):
        return self.linear(self.norm(x))


# ----------------------------------------------------------------------------------------------
class InContextDiT(nn.Module):
    def __init__(self, point_dim=2, hidden=256, depth=8, heads=4, mlp_ratio=4.0, fourier=0, n_classes=0):
        super().__init__()
        self.point_embed = FourierEmbed(point_dim, fourier, hidden) if fourier else nn.Linear(point_dim, hidden)
        self.t_embed = TimestepEmbedder(hidden)
        self.null_label = n_classes
        self.label_embed = nn.Embedding(n_classes + 1, hidden)
        self.blocks = nn.ModuleList([PlainBlock(hidden, heads, mlp_ratio) for _ in range(depth)])
        self.final = PlainFinal(hidden, point_dim)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for layer in (self.t_embed.mlp[0], self.t_embed.mlp[2]):
            nn.init.normal_(layer.weight, std=0.02)
        nn.init.normal_(self.label_embed.weight, std=0.02)
        # the output starts at 0, as in the baseline
        nn.init.zeros_(self.final.linear.weight)
        nn.init.zeros_(self.final.linear.bias)

    def forward(self, z, t, y=None):
        cond = condition_tokens(self.t_embed, self.label_embed, t, y, self.null_label)
        x = torch.cat([cond, self.point_embed(z)], dim=1)  # (B, 2 + N, D)
        for block in self.blocks:
            x = block(x)
        return self.final(x[:, N_COND:])


# ----------------------------------------------------------------------------------------------
class InContextPatchAttention(nn.Module):
    """Curve-sorted patch attention where the condition tokens are added to every patch."""

    def __init__(self, dim, heads, patch):
        super().__init__()
        self.patch = patch
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, h, cond, perm, inv):
        B, N, D = h.shape
        P = min(self.patch, N)
        full = N // P * P
        rest = N - full
        tokens = take(h, perm)
        x = torch.cat([tokens[:, :full], tokens[:, -P:]], dim=1) if rest else tokens
        n_patches = x.shape[1] // P
        x = x.reshape(B * n_patches, P, D)
        c = cond.unsqueeze(1).expand(B, n_patches, N_COND, D).reshape(B * n_patches, N_COND, D)
        out = self.attn(torch.cat([c, x], 1), torch.cat([c, x], 1), torch.cat([c, x], 1), need_weights=False)[0]
        cond_out = out[:, :N_COND].reshape(B, n_patches, N_COND, D).mean(dim=1)
        x = out[:, N_COND:].reshape(B, -1, D)
        if rest:
            x = torch.cat([x[:, :full], x[:, -rest:]], dim=1)
        return take(x, inv), cond_out


class InContextPTv3Block(nn.Module):
    """Local encoding (points only) -> attention with condition tokens -> MLP (points and tokens)."""

    def __init__(self, dim, heads, patch, mlp_ratio=4.0):
        super().__init__()
        self.local = LocalEncoding(dim)
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = InContextPatchAttention(dim, heads, patch)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, h, cond, stage, order):
        h = h + self.local(h, stage["coord"], stage["knn"])
        dh, dc = self.attn(self.norm1(h), self.norm1(cond), stage["perm"][order], stage["inv"][order])
        h, cond = h + dh, cond + dc
        h = h + self.mlp(self.norm2(h))
        cond = cond + self.mlp(self.norm2(cond))
        return h, cond


class InContextPool(Pool):
    def forward(self, h, cond, stage):
        h, coord, parent = super().forward(h, stage)
        return h, coord, parent, self.net(cond)


class InContextUnpool(Unpool):
    def forward(self, h, cond, skip, cond_skip, parent):
        return super().forward(h, skip, parent), self.coarse(cond) + self.skip(cond_skip)


class InContextPTv3(PointPTv3):
    """Same U-Net, serialization and local encoding as PointPTv3; only the conditioning differs."""

    def __init__(
        self,
        point_dim=2,
        fourier=0,
        enc_dims=(64, 128, 192, 256),
        enc_depths=(2, 2, 2, 2),
        enc_heads=(2, 4, 8, 8),
        dec_dims=(64, 128, 192),
        dec_depths=(1, 1, 1),
        dec_heads=(2, 4, 8),
        patch=64,
        k=8,
        orders=ORDERS,
        shuffle_orders=True,
        bits=16,
        extent=4.0,
        n_classes=0,
    ):
        nn.Module.__init__(self)  # skip PointPTv3.__init__: it would build adaLN blocks
        self.stages = len(enc_dims)
        self.k, self.orders, self.shuffle_orders = k, tuple(orders), shuffle_orders
        self.bits, self.extent = bits, extent

        width = enc_dims[0]
        self.point_embed = FourierEmbed(point_dim, fourier, width) if fourier else nn.Linear(point_dim, width)
        self.t_embed = TimestepEmbedder(width)
        self.null_label = n_classes
        self.label_embed = nn.Embedding(n_classes + 1, width)

        def blocks(dim, heads, depth):
            return nn.ModuleList([InContextPTv3Block(dim, heads, patch) for _ in range(depth)])

        self.encoder = nn.ModuleList([blocks(*spec) for spec in zip(enc_dims, enc_heads, enc_depths)])
        self.pools = nn.ModuleList([InContextPool(a, b) for a, b in zip(enc_dims[:-1], enc_dims[1:])])
        coarse_dims = list(dec_dims[1:]) + [enc_dims[-1]]
        self.unpools = nn.ModuleList([InContextUnpool(c, e, d) for c, e, d in zip(coarse_dims, enc_dims[:-1], dec_dims)])
        self.decoder = nn.ModuleList([blocks(*spec) for spec in zip(dec_dims, dec_heads, dec_depths)])
        self.final = PlainFinal(dec_dims[0], point_dim)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for layer in (self.t_embed.mlp[0], self.t_embed.mlp[2]):
            nn.init.normal_(layer.weight, std=0.02)
        nn.init.normal_(self.label_embed.weight, std=0.02)
        # as in the baseline: the decoder's coarse branch and the output start at zero
        for unpool in self.unpools:
            nn.init.zeros_(unpool.coarse[-1].weight)
            nn.init.zeros_(unpool.coarse[-1].bias)
        nn.init.zeros_(self.final.linear.weight)
        nn.init.zeros_(self.final.linear.bias)

    def _run(self, blocks, h, cond, stage):
        for block, order in zip(blocks, self._block_orders(len(blocks))):
            h, cond = block(h, cond, stage, order)
        return h, cond

    def forward(self, z, t, y=None):
        cond = condition_tokens(self.t_embed, self.label_embed, t, y, self.null_label)
        h, _ = self.backbone(self.point_embed(z), cond, z)
        return self.final(h)

    def backbone(self, h, cond, coord):
        if h.shape[1] % 2 ** (self.stages - 1):
            raise ValueError(f"number of points must be divisible by {2 ** (self.stages - 1)}")
        prepared, skips, parents = [], [], []
        for s in range(self.stages):
            stage = self._prepare_stage(coord)
            prepared.append(stage)
            h, cond = self._run(self.encoder[s], h, cond, stage)
            if s < self.stages - 1:
                skips.append((h, cond))
                h, coord, parent, cond = self.pools[s](h, cond, stage)
                parents.append(parent)
        for s in reversed(range(self.stages - 1)):
            skip_h, skip_c = skips[s]
            h, cond = self.unpools[s](h, cond, skip_h, skip_c, parents[s])
            h, cond = self._run(self.decoder[s], h, cond, prepared[s])
        return h, cond

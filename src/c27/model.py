"""Knowledge-guided ViT: injects symptom priors into a timm DeiT.

Modes
  none     plain ViT (baseline)
  random   keep a random subset of patch tokens (control, same keep rate)
  hard     keep top-k patches ranked by the prior (training-free selection)
  soft     add lam * log(prior) to attention logits on the key axis (lam learnable per block)
  gate     same as soft but one learnable weight per (block, head), initialised at 0
  perhead  each head receives its own rule map (colour, spindle, circular, angular, rings)
  evit     EViT-lite: keep top-k tokens by CLS attention at block `evit_layer` (learned, no prior)
  tome     ToMe: merge tome_r token pairs per block (bipartite soft matching, proportional attention)
"""
from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import PRIOR_ORDER

PERHEAD_RULES = ["colour", "spindle", "circular", "angular", "rings"]


def _attn(attn_mod, x, bias=None, need_cls=False):
    B, N, C = x.shape
    H = attn_mod.num_heads
    qkv = attn_mod.qkv(x).reshape(B, N, 3, H, C // H).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q = getattr(attn_mod, "q_norm", nn.Identity())(q)
    k = getattr(attn_mod, "k_norm", nn.Identity())(k)
    a = (q * attn_mod.scale) @ k.transpose(-2, -1)
    if bias is not None:
        a = a + bias  # [B, H or 1, 1, N] broadcast over queries
    a = a.softmax(-1)
    cls_att = a.mean(1) if need_cls == "full" else (a[:, :, 0, 1:].mean(1) if need_cls else None)
    a = attn_mod.attn_drop(a)
    y = (a @ v).transpose(1, 2).reshape(B, N, C)
    y = getattr(attn_mod, "norm", nn.Identity())(y)
    y = attn_mod.proj_drop(attn_mod.proj(y))
    return y, cls_att


def _block(blk, x, bias=None, need_cls=False):
    y, cls_att = _attn(blk.attn, blk.norm1(x), bias, need_cls)
    x = x + blk.drop_path1(blk.ls1(y))
    x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))
    return x, cls_att


def _gather(x, idx):
    """x: [B, 1+N, C]; idx: [B, k] patch indices -> [B, 1+k, C] (CLS kept)."""
    sel = torch.gather(x[:, 1:], 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    return torch.cat([x[:, :1], sel], 1)


_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def colour_prior_torch(x, patch=16, green_lo=33, red_wrap=160):
    """GPU twin of priors.colour_score (OpenCV hue scale 0-179) pooled per patch and max-normalised.
    x: normalised image batch [B,3,H,W] -> [B, H/patch * W/patch]. Cost: a few element-wise ops (counted in latency)."""
    rgb = (x.float() * _STD.to(x.device) + _MEAN.to(x.device)).clamp(0, 1)
    mx, _ = rgb.max(1); mn, _ = rgb.min(1); d = mx - mn
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    h = torch.zeros_like(mx); nz = d > 1e-6
    hr = ((g - b) / (d + 1e-12)) % 6; hg = (b - r) / (d + 1e-12) + 2; hb = (r - g) / (d + 1e-12) + 4
    h = torch.where(nz & (mx == r), hr, h); h = torch.where(nz & (mx == g) & (mx != r), hg, h)
    h = torch.where(nz & (mx == b) & (mx != r) & (mx != g), hb, h)
    h = h * 30.0  # degrees/2 = OpenCV hue
    s = torch.where(mx > 0, d / (mx + 1e-12), torch.zeros_like(mx))
    score = ((h < green_lo + 5) | (h > red_wrap)).float() * ((s - 0.08) / 0.2).clamp(0, 1) * ((mx > 0.1) & (mx < 0.97)).float()
    m = F.avg_pool2d(score.unsqueeze(1), patch).flatten(1)
    return m / m.amax(1, keepdim=True).clamp_min(1e-6)


def _tome_merge(x, size, r):
    """ToMe bipartite soft matching (Bolya et al. 2023) on token features; CLS never merged; size-weighted mean."""
    cls, t = x[:, :1], x[:, 1:]
    s_cls, s = size[:, :1], size[:, 1:]
    a, b, sa, sb = t[:, ::2], t[:, 1::2], s[:, ::2], s[:, 1::2]
    r = min(r, a.shape[1])
    if r <= 0:
        return x, size
    sc = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).transpose(1, 2)
    node_max, node_idx = sc.max(-1)
    order = node_max.argsort(-1, descending=True)
    src_idx, unm_idx = order[:, :r], order[:, r:]
    dst_idx = node_idx.gather(1, src_idx)
    C = x.shape[-1]
    g = lambda z, i: z.gather(1, i.unsqueeze(-1).expand(-1, -1, z.shape[-1]))
    bw = (b * sb).scatter_add(1, dst_idx.unsqueeze(-1).expand(-1, -1, C), g(a * sa, src_idx))
    sb2 = sb.scatter_add(1, dst_idx.unsqueeze(-1), g(sa, src_idx))
    tn = torch.cat([g(a * sa, unm_idx), bw], 1); sn = torch.cat([g(sa, unm_idx), sb2], 1)
    return torch.cat([cls, tn / sn], 1), torch.cat([s_cls, sn], 1)


class GuidedViT(nn.Module):
    def __init__(self, arch="deit_tiny_patch16_224", num_classes=38, pretrained=True,
                 mode="none", prior="colour_shape", keep=0.5, lam=1.0, evit_layer=3, eps=0.1,
                 img_size=224, gpu_prior=True, tome_r=13):
        super().__init__()
        self.vit = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes, img_size=img_size)
        self.prior, self.tome_r = prior, tome_r
        # the colour prior is computed on the GPU inside forward (so its cost is in every latency number)
        self.gpu_colour = bool(gpu_prior) and prior == "colour"
        self.mode, self.keep, self.evit_layer = mode, keep, evit_layer
        self.eps = eps  # floor of the soft bias: log(eps) = -2.3 outside the prior at lam=1 (soft, not a hidden hard mask)
        self.pidx = PRIOR_ORDER.index(prior)
        self.rule_idx = [PRIOR_ORDER.index(r) for r in PERHEAD_RULES]
        L = len(self.vit.blocks)
        H = self.vit.blocks[0].attn.num_heads
        if mode == "soft" or mode == "perhead":
            self.lam = nn.Parameter(torch.full((L,), float(lam)))
        elif mode == "gate":
            self.lam = nn.Parameter(torch.zeros(L, H))
        self.n_tokens_log = []

    def _k(self, n):
        return max(1, int(math.ceil(self.keep * n)))

    def needs_cpu_priors(self):
        return self.mode == "perhead" or (self.mode in ("hard", "soft", "gate") and not self.gpu_colour)

    def _pmap(self, x_in, p):
        """[B, N] prior map used for selection / bias."""
        if self.gpu_colour:
            return colour_prior_torch(x_in, self.vit.patch_embed.patch_size[0])
        return p[:, self.pidx].flatten(1)

    def _bias(self, p, l, pm=None):
        """p: [B, C, h, w] priors (or pm: [B, N] map) -> additive key bias [B, H|1, 1, 1+N]."""
        B = (pm if pm is not None else p).shape[0]
        if self.mode == "perhead":
            H = self.vit.blocks[l].attn.num_heads
            maps = torch.stack([p[:, self.rule_idx[h % len(self.rule_idx)]].flatten(1) for h in range(H)], 1)
            b = self.lam[l] * torch.log(maps + self.eps)
        else:
            m = (pm if pm is not None else p[:, self.pidx].flatten(1)).unsqueeze(1)
            w = self.lam[l].view(1, -1, 1) if self.mode == "gate" else self.lam[l]
            b = w * torch.log(m + self.eps)
        cls = torch.zeros(B, b.shape[1], 1, device=b.device, dtype=b.dtype)
        return torch.cat([cls, b], -1).unsqueeze(2)

    def forward(self, x, p=None):
        v = self.vit
        x_in = x
        x = v.patch_embed(x)
        x = v._pos_embed(x)
        x = v.patch_drop(x)
        x = v.norm_pre(x)
        n = x.shape[1] - 1
        pm = self._pmap(x_in, p) if self.mode in ("hard", "soft", "gate") else None
        idx = None
        if self.mode == "hard":
            idx = (pm + 1e-6 * torch.rand_like(pm)).topk(self._k(n), 1).indices
        elif self.mode == "random":
            idx = torch.rand(x.shape[0], n, device=x.device).topk(self._k(n), 1).indices
        if idx is not None:
            x = _gather(x, idx)
        size = torch.ones(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype) if self.mode == "tome" else None
        for l, blk in enumerate(v.blocks):
            if self.mode in ("soft", "gate", "perhead"):
                bias = self._bias(p, l, pm)
            elif self.mode == "tome":
                bias = torch.log(size).transpose(1, 2).unsqueeze(1)  # proportional attention
            else:
                bias = None
            need = self.mode == "evit" and l == self.evit_layer
            x, cls_att = _block(blk, x, bias, need)
            if need:
                x = _gather(x, cls_att.topk(self._k(x.shape[1] - 1), 1).indices)
            if self.mode == "tome":
                x, size = _tome_merge(x, size, self.tome_r)
        x = v.norm(x)
        return v.forward_head(x)

    def tokens_per_block(self, n=None):
        """Number of tokens (incl. CLS) entering each block, for analytic FLOPs."""
        n = n or self.vit.patch_embed.num_patches
        L = len(self.vit.blocks)
        if self.mode == "tome":
            out, t = [], n
            for _ in range(L):
                out.append(1 + t); t -= min(self.tome_r, (t + 1) // 2)
            return out
        if self.mode in ("hard", "random"):
            return [1 + self._k(n)] * L
        if self.mode == "evit":
            return [1 + n] * (self.evit_layer + 1) + [1 + self._k(n)] * (L - self.evit_layer - 1)
        return [1 + n] * L

    @torch.no_grad()
    def attention_maps(self, x, p=None):
        """CLS->patch attention of the last block (mean over heads), full-token modes only."""
        assert self.mode not in ("hard", "random", "evit", "tome")
        v = self.vit
        pm = self._pmap(x, p) if self.mode in ("soft", "gate") else None
        x = v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x))))
        for l, blk in enumerate(v.blocks):
            bias = self._bias(p, l, pm) if self.mode in ("soft", "gate", "perhead") else None
            x, cls_att = _block(blk, x, bias, need_cls=(l == len(v.blocks) - 1))
        return cls_att

    @torch.no_grad()
    def attention_rollout(self, x, p=None):
        """Attention rollout (Abnar & Zuidema 2020): CLS->patch relevance through all blocks, full-token modes only."""
        assert self.mode not in ("hard", "random", "evit", "tome")
        v = self.vit
        pm = self._pmap(x, p) if self.mode in ("soft", "gate") else None
        x = v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x))))
        R = None
        for l, blk in enumerate(v.blocks):
            bias = self._bias(p, l, pm) if self.mode in ("soft", "gate", "perhead") else None
            x, A = _block(blk, x, bias, need_cls="full")
            A = 0.5 * A + 0.5 * torch.eye(A.shape[-1], device=A.device)
            A = A / A.sum(-1, keepdim=True)
            R = A if R is None else A @ R
        return R[:, 0, 1:]

    @torch.no_grad()
    def kept_patches(self, x, p=None):
        """Indices of patch tokens kept by hard/random selection (for visualisation)."""
        n = self.vit.patch_embed.num_patches
        sc = self._pmap(x, p) if self.mode == "hard" else torch.rand(x.shape[0], n, device=x.device)
        return sc.topk(self._k(n), 1).indices


def build(cfg, run, num_classes, pretrained=None):
    """Single place where a run spec (configs/*.yaml) becomes a model."""
    return GuidedViT(run.get("arch", cfg["arch"]), num_classes, cfg.get("pretrained", True) if pretrained is None else pretrained,
                     run["mode"], run.get("prior", "colour_shape"), run.get("keep", 1.0), run.get("lam", 1.0),
                     run.get("evit_layer", 3), run.get("eps", 0.1), run.get("img_size", cfg["img_size"]),
                     cfg.get("gpu_prior", True), run.get("tome_r", 13))

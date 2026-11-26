"""CMR-LiTS: frozen text prompts, Lorentz geometry, TCL, LHSL, residual U-Net and ECD."""
import hashlib
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn
from torch.nn import functional as F


# Frozen CLIP text prompts

NODE_NAMES = ("root", "no_tumor", "tumor", "focality", "size", "single",
              "multifocal", "small", "medium", "large")


NODE = {name: i for i, name in enumerate(NODE_NAMES)}


def prompts():
    return {
        "root": "a liver CT volume",
        "no_tumor": "a liver CT volume without a visible tumor",
        "tumor": "a liver CT volume containing a tumor lesion",
        "focality": "the number and focality of liver tumor lesions",
        "size": "the physical size of a liver tumor lesion",
        "single": "a liver CT volume containing one tumor lesion",
        "multifocal": "a liver CT volume containing multiple spatially separated tumor lesions",
        "small": "a small liver tumor below 30 millimeters in CT",
        "medium": "a medium liver tumor from 30 to 50 millimeters in CT",
        "large": "a large liver tumor above 50 millimeters in CT",
    }


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def encode_text(path, pretrained="openai"):
    if Path(path).exists():
        raise FileExistsError("Text cache already exists; choose a new output")
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained=pretrained, device="cpu")
    model.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer("ViT-B-16")
    with torch.no_grad():
        values = F.normalize(model.encode_text(tokenizer([prompts()[n] for n in NODE_NAMES])).float(), dim=-1)
    source = {"architecture": "ViT-B-16", "pretrained": pretrained}
    if Path(pretrained).is_file():
        source["weights_sha256"] = sha256(pretrained)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"schema": "cmr-lits-clip-v1", "source": source,
                "prompts": prompts(), "embeddings": values.cpu()}, path)


def load_text(path):
    value = torch.load(path, map_location="cpu", weights_only=True)
    if value.get("schema") != "cmr-lits-clip-v1" or value.get("prompts") != prompts():
        raise ValueError("Encode the exact manuscript prompts with the text command first")
    if value.get("source", {}).get("architecture") != "ViT-B-16":
        raise ValueError("The manuscript requires CLIP ViT-B/16")
    x = value["embeddings"].float()
    if x.shape != (10, 512) or not torch.isfinite(x).all() or (x.norm(dim=-1) < 1e-6).any():
        raise ValueError("Invalid CLIP text embeddings")
    return F.normalize(x, dim=-1)


# Unit-curvature Lorentz geometry

def minkowski(x, y):
    return -(x[..., :1] * y[..., :1]).sum(-1) + (x[..., 1:] * y[..., 1:]).sum(-1)


def exp_origin(u):
    z = u.double()
    radius = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
    # sinh(r)/r has continuous value 1 at zero; avoid 0/0 in autograd.
    ratio = torch.sinh(radius) / radius.clamp_min(1e-15)
    ratio = torch.where(radius < 1e-8, 1 + radius.square() / 6, ratio)
    return torch.cat([torch.cosh(radius), ratio * z], -1)


def distance(x, y):
    # Equivalent to acosh(-<x,y>_L), with an exact zero at coincident points.
    # clamp stabilizes the derivative at the manifold's numerical boundary.
    dot = -minkowski(x.double(), y.double())
    return (torch.acosh(dot.clamp_min(1. + 1e-12)) -
            torch.acosh(torch.ones_like(dot) + 1e-12)).clamp_min(0)


def centroid(points):
    total = points.double().sum(-2)
    return total / (-minkowski(total, total)).clamp_min(1e-15).sqrt().unsqueeze(-1)


def radius(point):
    # asinh(||spatial||) equals acosh(time) and is stable at the origin.
    return torch.asinh(torch.linalg.vector_norm(point[..., 1:], dim=-1))


def bounded_scale_map(vectors, kappa=1., maximum=3.):
    """Manuscript Eq. (3); deliberately does NOT normalize vectors first."""
    return maximum * vectors / (kappa ** 2 + vectors.square().sum(-1, keepdim=True)).sqrt()


# Text-guided counterfactual learning (TCL)

def hsic(x, y):
    """Gaussian-kernel HSIC with detached median bandwidths."""
    n = len(x)
    if n < 4:
        return x.sum() * 0
    def rbf(a):
        d2 = torch.cdist(a, a).square()
        bandwidth = d2.detach().median().clamp_min(1e-4)
        return torch.exp(-d2 / (2 * bandwidth))
    h = torch.eye(n, device=x.device, dtype=x.dtype) - 1./n
    return (rbf(x) @ h @ rbf(y) @ h).diagonal().sum() / ((n-1)**2 + 1e-6)


class TCL(nn.Module):
    def __init__(self, dim, text, cfg):
        super().__init__()
        self.cfg = cfg
        self.alpha_gate = nn.Conv3d(dim, 1, 1)
        self.channel_gate = nn.Parameter(torch.zeros(dim))
        self.phi = nn.Sequential(nn.Linear(text.shape[1], dim), nn.ReLU(), nn.Linear(dim, dim))
        self.register_buffer("text_difference", (text[NODE["tumor"]]-text[NODE["no_tumor"]]).clone())
        self.register_buffer("proto_t", torch.zeros(dim))
        self.register_buffer("proto_b", torch.zeros(dim))
        self.register_buffer("proto_ready", torch.tensor(False))

    @torch.no_grad()
    def update_visual(self, fm, mask):
        foreground, background = mask.float(), (~mask).float()
        nf, nb = foreground.sum(), background.sum()
        if not nf or not nb:
            return
        ft = (fm * foreground).sum((0, 2, 3, 4)) / nf
        fb = (fm * background).sum((0, 2, 3, 4)) / nb
        if not self.proto_ready:
            self.proto_t.copy_(ft); self.proto_b.copy_(fb); self.proto_ready.fill_(True)
        else:
            self.proto_t.lerp_(ft, .01); self.proto_b.lerp_(fb, .01)

    def direction(self):
        visual = F.normalize(self.proto_t-self.proto_b, dim=0).detach()
        direction = F.normalize(self.phi(self.text_difference), dim=0)
        alignment = (1-(direction*visual).sum()).clamp_min(0)
        if not self.proto_ready:
            alignment = alignment * 0
        return direction, alignment

    def forward(self, fm, full_mask, focus_mask=None, scales=None):
        cfg = self.cfg
        full = F.adaptive_max_pool3d(full_mask.float(), fm.shape[2:]) > .5
        selected = full
        if focus_mask is not None:
            focus = F.adaptive_max_pool3d(focus_mask.float(), fm.shape[2:]) > .5
            valid = focus.flatten(1).any(1).view(-1, 1, 1, 1, 1)
            selected = torch.where(valid, focus, full)
        if self.training:
            self.update_visual(fm.detach(), full)
        direction, align = self.direction()
        d = direction.view(1, -1, 1, 1, 1)
        delta = torch.sigmoid(self.alpha_gate(fm)) * (fm*d).sum(1, keepdim=True) * d
        residual = fm-delta
        gated = delta * torch.sigmoid(self.channel_gate).view(1, -1, 1, 1, 1)
        losses = {k: fm.sum()*0 for k in ("hsic", "prototype", "scale")}
        losses["alignment"] = align
        eligible = 0
        for i in range(len(fm)):
            fg = selected[i, 0].flatten().nonzero().flatten()
            bg = (~full[i, 0]).flatten().nonzero().flatten()
            if not len(fg) or not len(bg):
                continue
            fi = fg[torch.randperm(len(fg), device=fm.device)[:cfg.sample_points]]
            bi = bg[torch.randperm(len(bg), device=fm.device)[:cfg.sample_points]]
            points = lambda tensor, index: tensor[i].flatten(1).T[index]
            positive, observed, negative = points(gated, fi), points(fm, bi), points(residual, bi)
            n = min(cfg.hsic_points, len(fi), len(bi))
            losses["hsic"] = losses["hsic"] + hsic(positive[:n], observed[:n])
            zf = exp_origin(F.normalize(positive, dim=-1)*cfg.prototype_tangent_radius)
            zb = exp_origin(F.normalize(negative, dim=-1)*cfg.prototype_tangent_radius)
            pf, pb = centroid(zf), centroid(zb)
            logits = -torch.stack([distance(zf, pf), distance(zf, pb)], -1)
            losses["prototype"] = losses["prototype"] + F.cross_entropy(
                logits / cfg.prototype_temperature, torch.zeros(len(fi), dtype=torch.long, device=fm.device))
            # Eq. (3) is a SEPARATE path from the unit-normalized prototype loss.
            scaled = bounded_scale_map(positive.double(), cfg.scale_kappa, cfg.scale_max_tangent)
            mu_scale = centroid(exp_origin(scaled))
            sn = float(scales[i]) if scales is not None and float(scales[i]) >= 0 else min(
                math.log1p(len(fi))/math.log1p(cfg.scale_max_voxels), 1.)
            target_r = (1-sn)*cfg.r_max + sn*cfg.r_min
            rho = math.log((1+target_r)/(1-target_r))
            losses["scale"] = losses["scale"] + (radius(mu_scale)-rho).square()
            eligible += 1
        if eligible:
            for key in ("hsic", "prototype", "scale"):
                losses[key] = losses[key] / eligible
        return losses


# Lorentz hierarchical semantic learning (LHSL)

NODE_DEPTH = torch.tensor([.10, .90, .90, 1.65, 1.65, 2.40, 2.40, 2.40, 2.40, 2.40])


class LHSLHead(nn.Module):
    """Fixed text directions with trainable Lorentz prototypes and radii."""

    def __init__(self, feat_dim: int, text_features: torch.Tensor, cfg):
        super().__init__()
        self.cfg = cfg
        self.feat_dim = int(feat_dim)
        self.register_buffer("text_features", text_features.float())
        self.text_adapter = nn.Sequential(
            nn.Linear(text_features.shape[1], feat_dim), nn.GELU(), nn.Linear(feat_dim, feat_dim))
        self.prototype_residual = nn.Parameter(torch.zeros(len(NODE_NAMES), feat_dim))
        init = torch.log(torch.expm1(NODE_DEPTH.clamp(min=0.05)))
        self.prototype_log_radius = nn.Parameter(init.clone())
        self.visual_proj = nn.Sequential(nn.Linear(feat_dim * 2, feat_dim), nn.LayerNorm(feat_dim), nn.GELU())
        self.visual_radius = nn.Linear(feat_dim, 1)
        nn.init.zeros_(self.visual_radius.weight)
        nn.init.constant_(self.visual_radius.bias, 0.55)
        # Hyperbolic distances are non-negative, so a learned bias is required
        # when the three independent size outputs are trained with multi-label
        # BCE rather than a mutually exclusive softmax alone.
        self.size_bias = nn.Parameter(torch.zeros(3))
        # Three intervention gates implement one shared presence gate followed
        # by parallel focality and size factors.  They regularise the bottleneck
        # and are never injected into the Euclidean segmentation decoder.
        self.cf_gate = nn.Sequential(nn.Linear(feat_dim, feat_dim // 2), nn.GELU(), nn.Linear(feat_dim // 2, 3))
        self.bag_mlp = nn.Sequential(nn.Linear(feat_dim, feat_dim), nn.GELU(), nn.Linear(feat_dim, feat_dim))
        self.bag_fuse = nn.Sequential(nn.Linear(feat_dim * 2 + 1, feat_dim), nn.LayerNorm(feat_dim), nn.GELU())

    def tokens(self, feature_map: torch.Tensor) -> torch.Tensor:
        avg = F.adaptive_avg_pool3d(feature_map, 1).flatten(1)
        mx = F.adaptive_max_pool3d(feature_map, 1).flatten(1)
        return self.visual_proj(torch.cat([avg, mx], dim=-1))

    def prototype_tangent(self) -> torch.Tensor:
        direction = F.normalize(self.text_adapter(self.text_features) + self.prototype_residual, dim=-1)
        radius = F.softplus(self.prototype_log_radius).clamp(0.05, 4.0).unsqueeze(-1)
        return direction * radius

    def visual_tangent(self, token: torch.Tensor) -> torch.Tensor:
        direction = F.normalize(token, dim=-1)
        radius = (0.05 + F.softplus(self.visual_radius(token))).clamp(0.10, 3.5)
        return direction * radius

    def distances(self, z: torch.Tensor, node_ids: Sequence[int]) -> torch.Tensor:
        proto = self.prototype_tangent()[list(node_ids)]
        zv = exp_origin(z)
        zp = exp_origin(proto)
        return distance(zv[:, None, :], zp[None, :, :]).to(z.dtype)

    def logits(self, token: torch.Tensor, node_ids: Sequence[int]) -> torch.Tensor:
        return -self.distances(self.visual_tangent(token), node_ids) / max(self.cfg.hierarchy_temperature, 1e-3)

    def patch_outputs(self, token: torch.Tensor) -> Dict[str, torch.Tensor]:
        presence = self.logits(token, [NODE["no_tumor"], NODE["tumor"]])
        multiplicity = self.logits(token, [NODE["single"], NODE["multifocal"]])
        size_ids = [NODE["small"], NODE["medium"], NODE["large"]]
        size = self.logits(token, size_ids) + self.size_bias
        z = self.visual_tangent(token)
        proto = self.prototype_tangent()
        presence_direction = F.normalize(
            proto[NODE["tumor"]] - proto[NODE["no_tumor"]], dim=-1)
        multiplicity_direction = F.normalize(
            proto[NODE["multifocal"]] - proto[NODE["single"]], dim=-1)
        branch_prob = torch.softmax(multiplicity, dim=-1)
        size_prob = torch.sigmoid(size)
        size_weight = size_prob / size_prob.sum(-1, keepdim=True).clamp_min(1e-6)
        size_direction = F.normalize(
            size_weight @ proto[size_ids] - proto[NODE["size"]], dim=-1)
        alpha = torch.sigmoid(self.cf_gate(token))
        delta_presence = (alpha[:, 0:1] *
                          F.relu((z * presence_direction).sum(-1, keepdim=True)) *
                          presence_direction)
        residual = z - delta_presence
        delta_multiplicity = (alpha[:, 1:2] *
                              (residual * multiplicity_direction).sum(-1, keepdim=True) *
                              multiplicity_direction)
        # Both factors see the same post-presence residual.  Size is not made a
        # child of focality, which permits mixed-size multifocal bags.
        delta_size = (alpha[:, 2:3] *
                      F.relu((residual * size_direction).sum(-1, keepdim=True)) *
                      size_direction)
        delta = delta_presence + delta_multiplicity + delta_size
        z_cf = z - delta
        factual = -self.distances(z, [NODE["no_tumor"], NODE["tumor"]])
        counterfactual = -self.distances(z_cf, [NODE["no_tumor"], NODE["tumor"]])
        influence = (factual[:, 1] - factual[:, 0]) - (counterfactual[:, 1] - counterfactual[:, 0])
        return {
            "presence_logits": presence,
            "presence_prob": torch.softmax(presence, -1)[:, 1],
            "multiplicity_logits": multiplicity,
            "multiplicity_prob": branch_prob,
            "size_logits": size,
            "size_prob": size_prob,
            "prompt_alpha": alpha,
            "intervention_intensity": torch.norm(delta, dim=-1),
            "prompt_influence": influence,
            "prompt_influence_score": torch.sigmoid(influence),
        }

    def aggregate(self, tokens: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        # DeepSets summary preserves both appearance and a soft lesion count.
        if tokens.shape[1] == 0:
            tokens = torch.zeros(tokens.shape[0], 1, self.feat_dim, device=tokens.device)
            weights = torch.zeros(tokens.shape[:2], device=tokens.device)
        h = self.bag_mlp(tokens)
        if weights is None:
            flat = self.patch_outputs(tokens.reshape(-1, tokens.shape[-1]))["presence_prob"]
            weights = flat.reshape(tokens.shape[:2])
        w = weights.clamp(0, 1).unsqueeze(-1).to(h.dtype)
        raw = (h * w).sum(1)
        count = w.sum(1).clamp(max=2.0)
        mean = raw / w.sum(1).clamp_min(1e-4)
        return self.bag_fuse(torch.cat([mean, mean * count, torch.log1p(count)], dim=-1))

    def case_outputs(self, tokens: torch.Tensor, weights: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        bag = self.aggregate(tokens, weights)
        logits = self.logits(bag, [NODE["no_tumor"], NODE["single"], NODE["multifocal"]])
        size_logits = (self.logits(
            bag, [NODE["small"], NODE["medium"], NODE["large"]]) + self.size_bias)
        return {"bag_token": bag, "count_logits": logits,
                "count_prob": torch.softmax(logits, -1),
                "case_size_logits": size_logits,
                "case_size_prob": torch.sigmoid(size_logits)}

    def structure_loss(self) -> torch.Tensor:
        p = self.prototype_tangent()
        radii = torch.norm(p, dim=-1)
        loss = F.smooth_l1_loss(radii, NODE_DEPTH.to(p.device))
        edges = (("root", "no_tumor"), ("root", "tumor"),
                 ("tumor", "focality"), ("tumor", "size"),
                 ("focality", "single"), ("focality", "multifocal"),
                 ("size", "small"), ("size", "medium"), ("size", "large"))
        for parent, child in edges:
            a, b = NODE[parent], NODE[child]
            loss = loss + 0.25 * F.relu(radii[a] + 0.35 - radii[b])
            loss = loss + 0.05 * (1.0 - F.cosine_similarity(p[a:a + 1], p[b:b + 1]).mean())
        for a, b in (("no_tumor", "tumor"), ("focality", "size"),
                     ("single", "multifocal"), ("small", "medium"),
                     ("medium", "large"), ("small", "large")):
            d = torch.norm(p[NODE[a]] - p[NODE[b]])
            loss = loss + 0.10 * F.relu(self.cfg.hierarchy_margin - d)
        return loss + 0.01 * self.prototype_residual.pow(2).mean()


# Residual 3D U-Net and the complete CMR-LiTS model

class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, padding=1, bias=False)
        self.n1 = nn.InstanceNorm3d(cout, affine=True)
        self.c2 = nn.Conv3d(cout, cout, 3, padding=1, bias=False)
        self.n2 = nn.InstanceNorm3d(cout, affine=True)
        self.act = nn.LeakyReLU(.01, inplace=True)
        self.skip = nn.Conv3d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()

    def forward(self, x):
        out = self.n2(self.c2(self.act(self.n1(self.c1(x)))))
        return self.act(out + self.skip(x))


class UNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c1, c2, c3, c4 = [cfg.base_channels * k for k in (1, 2, 4, 8)]
        block = ConvBlock
        first = (2, 2, 2)
        self.enc1, self.enc2, self.enc3, self.bott = block(1, c1), block(c1, c2), block(c2, c3), block(c3, c4)
        self.p1, self.p2, self.p3 = nn.MaxPool3d(first), nn.MaxPool3d(2), nn.MaxPool3d(2)
        self.u3, self.u2, self.u1 = (nn.ConvTranspose3d(c4, c3, 2, 2),
                                   nn.ConvTranspose3d(c3, c2, 2, 2),
                                   nn.ConvTranspose3d(c2, c1, first, first))
        self.d3, self.d2, self.d1 = block(2*c3, c3), block(2*c2, c2), block(2*c1, c1)
        self.out, self.a2, self.a3 = nn.Conv3d(c1, 1, 1), nn.Conv3d(c2, 1, 1), nn.Conv3d(c3, 1, 1)

    def encode(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(self.p1(x1))
        x3 = self.enc3(self.p2(x2))
        return x1, x2, x3, self.bott(self.p3(x3))

    def decode(self, features):
        x1, x2, x3, xb = features
        d3 = self.d3(torch.cat([self.u3(xb), x3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), x2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), x1], 1))
        return self.out(d1), [self.a2(d2), self.a3(d3)]

    def forward(self, x):
        return self.decode(self.encode(x))


class CMRLiTS(UNet):
    def __init__(self, cfg, text):
        super().__init__(cfg)
        channels = cfg.base_channels*8
        self.feat_proj = nn.Sequential(nn.Conv3d(channels, cfg.feature_dim, 1, bias=False),
                                       nn.InstanceNorm3d(cfg.feature_dim, affine=True))
        self.causal = TCL(cfg.feature_dim, text, cfg)
        self.hierarchy = LHSLHead(cfg.feature_dim, text, cfg)

    def forward_bag(self, batch):
        images, masks = batch["images"], batch["masks"]
        b, k = images.shape[:2]
        features = self.encode(images.flatten(0, 1))
        # Keep geometry, kernels and all semantic projections outside AMP.
        with torch.autocast(images.device.type, enabled=False):
            fm = self.feat_proj(features[-1].float())
            causal = self.causal(fm, masks.flatten(0, 1), batch["focus_masks"].flatten(0, 1),
                                 batch["patch_scales"].flatten())
            tokens = self.hierarchy.tokens(fm)
            patch = self.hierarchy.patch_outputs(tokens)
            case = self.hierarchy.case_outputs(tokens.reshape(b, k, -1), patch["presence_prob"].reshape(b, k))
        main, auxiliary = self.decode(features)
        return main, auxiliary, causal, {"B": b, "K": k, **patch, **case}

    @torch.no_grad()
    def evidence(self, patches):
        features = self.encode(patches)
        with torch.autocast(patches.device.type, enabled=False):
            fm = self.feat_proj(features[-1].float())
            tokens = self.hierarchy.tokens(fm)
            return {"token": tokens, **self.hierarchy.patch_outputs(tokens)}


# Evidence-guided candidate decision (ECD)

def case_dice(pred, gt):
    p, g = np.asarray(pred, bool), np.asarray(gt, bool)
    total = int(p.sum())+int(g.sum())
    return 2*int((p & g).sum())/total if total else 1.


PROPOSAL_CC = ndi.generate_binary_structure(3, 2)


FEATURES = ("segmentation", "semantic", "intervention")


def proposals(prob, cfg):
    initial, _ = ndi.label(prob >= cfg.proposal_threshold, PROPOSAL_CC)
    objects = ndi.find_objects(initial)
    ranked = [(float(prob[box][initial[box] == i].max()), i)
              for i, box in enumerate(objects, 1) if box is not None]
    labels = np.zeros_like(initial)
    rows = []
    count = max(1, cfg.max_candidates-cfg.peak_candidates)
    for _, old in sorted(ranked, reverse=True)[:count]:
        cid = len(rows)+1
        labels[initial == old] = cid
        rows.append({"candidate_id": cid, "threshold_derived": True})
    smooth = ndi.gaussian_filter(prob, sigma=(1., 1.5, 1.5))
    peaks = np.argwhere((smooth == ndi.maximum_filter(smooth, size=cfg.peak_window)) & (prob > 1e-8))
    if len(peaks):
        peaks = peaks[np.argsort(-smooth[tuple(peaks.T)])]
    accepted = []
    half = np.asarray(cfg.peak_crop)//2
    for point in peaks:
        if len(rows) >= cfg.max_candidates or len(accepted) >= cfg.peak_candidates:
            break
        if labels[tuple(point)] or any(np.linalg.norm((point-p)/np.asarray(cfg.peak_window)*2) < 1 for p in accepted):
            continue
        lo, hi = np.maximum(point-half, 0), np.minimum(point+half+1, prob.shape)
        box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        loc = point-lo
        local, _ = ndi.label(prob[box] >= max(1e-8, float(prob[tuple(point)])*cfg.peak_relative), PROPOSAL_CC)
        seed_id = local[tuple(loc)]
        if not seed_id:
            continue
        mask = (local == seed_id) & (labels[box] == 0)
        if not mask.any():
            continue
        cid = len(rows)+1
        labels[box][mask] = cid
        rows.append({"candidate_id": cid, "threshold_derived": False})
        accepted.append(point)
    return rows, labels


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x, -50, 50)))


def fit_logistic(rows, cfg):
    names = list(FEATURES)
    x = np.asarray([[r[k] for k in names] for r in rows], float).reshape(-1, len(names))
    y = np.asarray([r["target"] for r in rows], float)
    if not len(y) or len(np.unique(y)) != 2:
        return {"status": "raw_fallback_insufficient_classes", "features": names}
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
    z = (x-mean)/scale
    weights = np.asarray([2.+float(r.get("matched_small", 0))+.5*float(r["gt_lesions"] > 1)
                          if r["target"] else 1. for r in rows])
    weights *= len(weights)/weights.sum()
    coef, bias = np.zeros(z.shape[1]), 0.
    for _ in range(cfg.decision_steps):
        error = weights*(sigmoid(z@coef+bias)-y)
        coef -= cfg.decision_lr*(z.T@error/len(y)+cfg.decision_l2*coef)
        bias -= cfg.decision_lr*float(error.mean())
    return {"status": "fitted", "features": names, "mean": mean.tolist(), "scale": scale.tolist(),
            "coef": coef.tolist(), "bias": bias, "validation_candidates": len(rows), "positive_candidates": int(y.sum())}


def scores(rows, policy):
    if not rows:
        return np.empty(0)
    x = np.asarray([[r[k] for k in policy["features"]] for r in rows])
    return sigmoid(((x-policy["mean"])/policy["scale"])@np.asarray(policy["coef"])+policy["bias"])


def render(rows, labels, prob, policy):
    seg_thr = policy["segmentation_threshold"]
    if policy["status"] != "fitted":
        return prob >= seg_thr
    output = np.zeros_like(prob, bool)
    for row, score in zip(rows, scores(rows, policy)):
        # Only threshold-derived candidates are eligible for seed protection.
        protected = row["threshold_derived"] and row["seg_max"] >= seg_thr*policy["seed_ratio"]
        supported = row["seg_top20"] >= policy["proposal_threshold"] and (
            row["presence"] >= .5 or row["magnitude"] > 0)
        if not (protected or (score >= policy["threshold"] and supported)):
            continue
        cid = row["candidate_id"]
        # Candidate support bounds reconstruction; no GT enters this path.
        adaptive = max(policy["proposal_threshold"], min(seg_thr, row["seg_max"])*policy["boundary_ratio"])
        grow = (labels == cid) & (prob >= adaptive)
        seeds = (labels == cid) & (prob >= min(seg_thr*policy["seed_ratio"], .9*row["seg_max"]))
        output |= ndi.binary_propagation(seeds & grow, structure=PROPOSAL_CC, mask=grow)
    return output


def choose_thresholds(cases, policy, cfg, segmentation_threshold):
    """Cases contain VALIDATION labels only; evaluate reconstructed full masks."""
    policy = {**policy, "segmentation_threshold": segmentation_threshold,
              "proposal_threshold": cfg.proposal_threshold}
    if policy["status"] != "fitted":
        return policy
    candidates = [{**policy, "threshold": t, "seed_ratio": s, "boundary_ratio": b}
                  for t in cfg.decision_thresholds for s in cfg.seed_ratios for b in cfg.boundary_ratios]
    totals = np.zeros(len(candidates))
    count = 0
    # Stream one volume at a time instead of retaining an entire validation cohort.
    for rows, labels, prob, gt in cases:
        count += 1
        for i, candidate in enumerate(candidates):
            totals[i] += case_dice(render(rows, labels, prob, candidate), gt)
    if not count:
        raise ValueError("Calibration requires validation patients")
    index = int(np.argmax(totals))
    return {**candidates[index], "selection": "validation macro case Dice", "validation_dice": float(totals[index]/count)}

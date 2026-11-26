"""Segmentation, focus, boundary, TCL and hierarchical training objectives."""
import math
from typing import Any, Dict

import torch
from torch import nn
from torch.nn import functional as F


# Patch-level and case-level hierarchical supervision

def hierarchy_losses(model: nn.Module, meta: Dict[str, Any], batch: Dict[str, Any]):
    cfg = model.cfg
    B, K = int(meta["B"]), int(meta["K"])
    patch_target = batch["patch_presence"].reshape(-1)
    focus_size_target = batch["patch_sizes"].reshape(-1)
    patch_focality_target = batch["patch_focality"].reshape(-1)
    patch_size_multihot = batch["patch_size_multihot"].reshape(-1, 3)
    count_target = batch["case_count"]
    case_target = batch["case_presence"]
    case_size_multihot = batch["case_size_multihot"]
    patch_loss = F.cross_entropy(meta["presence_logits"], patch_target)
    count_loss = F.cross_entropy(meta["count_logits"], count_target)
    binary = torch.stack([meta["count_logits"][:, 0],
                          torch.logsumexp(meta["count_logits"][:, 1:], dim=-1)], dim=-1)
    case_loss = F.cross_entropy(binary, case_target)
    focus_valid = focus_size_target >= 0
    focus_size_loss = (F.cross_entropy(
        meta["size_logits"][focus_valid], focus_size_target[focus_valid])
        if focus_valid.any() else meta["size_logits"].sum() * 0.0)
    positive_patch = patch_target > 0
    patch_size_loss = (F.binary_cross_entropy_with_logits(
        meta["size_logits"][positive_patch], patch_size_multihot[positive_patch])
        if positive_patch.any() else meta["size_logits"].sum() * 0.0)
    focality_valid = patch_focality_target >= 0
    patch_focality_loss = (F.cross_entropy(
        meta["multiplicity_logits"][focality_valid],
        patch_focality_target[focality_valid])
        if focality_valid.any() else meta["multiplicity_logits"].sum() * 0.0)
    positive_case = case_target > 0
    case_size_loss = (F.binary_cross_entropy_with_logits(
        meta["case_size_logits"][positive_case], case_size_multihot[positive_case])
        if positive_case.any() else meta["case_size_logits"].sum() * 0.0)

    # Focality and size share presence-conditioned visual evidence but should
    # not collapse into the same factor.  Penalise their empirical
    # cross-covariance; this is distinct from the original tumour/background
    # HSIC term and is deliberately weak.
    factor_valid = positive_patch & focality_valid
    if int(factor_valid.sum()) >= 2:
        focality_margin = (meta["multiplicity_logits"][factor_valid, 1] -
                           meta["multiplicity_logits"][factor_valid, 0])
        size_factor = meta["size_logits"][factor_valid]
        focality_margin = focality_margin - focality_margin.mean()
        size_factor = size_factor - size_factor.mean(0, keepdim=True)
        cross_covariance = (focality_margin[:, None] * size_factor).mean(0)
        factor_independence = cross_covariance.pow(2).mean()
    else:
        factor_independence = meta["size_logits"].sum() * 0.0
    influence = meta["prompt_influence"]
    pos = patch_target > 0
    neg = ~pos
    cf = influence.sum() * 0.0
    if pos.any():
        cf = cf + F.relu(cfg.cf_margin - influence[pos]).mean()
    if neg.any():
        cf = cf + F.smooth_l1_loss(influence[neg], torch.zeros_like(influence[neg]))
    patch_prob = meta["presence_prob"].reshape(B, K)
    bag_or = 1.0 - torch.prod(1.0 - patch_prob.clamp(1e-5, 1 - 1e-5), dim=1)
    case_prob = torch.softmax(binary, -1)[:, 1]
    consistency = F.mse_loss(case_prob, bag_or)
    return {"patch": patch_loss, "case": case_loss, "count": count_loss,
            "focus_size": focus_size_loss, "patch_size": patch_size_loss,
            "patch_focality": patch_focality_loss,
            "case_size": case_size_loss,
            "factor_independence": factor_independence,
            "structure": model.hierarchy.structure_loss(),
            "prompt_cf": cf, "consistency": consistency}


# Joint training objective and scheduled auxiliary weights

def dice_ce(logits, target):
    p = logits.sigmoid()
    axes = tuple(range(1, p.ndim))
    dice = 1-(2*(p*target).sum(axes)+1)/(p.sum(axes)+target.sum(axes)+1)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(axes)
    return (dice+ce).mean()


def segmentation_loss(main, auxiliary, target):
    values = [dice_ce(main, target)]
    for logits in auxiliary:
        values.append(dice_ce(logits, F.adaptive_max_pool3d(target, logits.shape[2:])))
    weights = [1., .35, .15][:len(values)]
    return sum(w*v for w, v in zip(weights, values))/sum(weights)


def focus_loss(main, auxiliary, target, full_mask, sizes):
    terms = []
    for logits, weight in zip([main, *auxiliary], [1., .5, .25]):
        focus = F.adaptive_max_pool3d(target, logits.shape[2:])
        full = F.adaptive_max_pool3d(full_mask, logits.shape[2:])
        valid = focus.flatten(1).sum(1) > 0
        if not valid.any():
            terms.append(logits.sum()*0)
            continue
        p, f = logits[valid].sigmoid(), focus[valid]
        # Other annotated lesions must not become negative targets for this focus.
        region = (full[valid] == 0) | (f > 0)
        axes = (1, 2, 3, 4)
        overlap = (p*f).sum(axes)
        dice = 1-(2*overlap+1)/((p*region).sum(axes)+f.sum(axes)+1)
        recall = 1-(overlap+1)/(f.sum(axes)+1)
        size = sizes.flatten()[valid]
        sample_weight = torch.ones_like(dice)
        sample_weight[size == 0], sample_weight[size == 1] = 2.5, 1.35
        terms.append(weight*((dice+.75*recall)*sample_weight).sum()/sample_weight.sum())
    return sum(terms)/1.75


def ramp(epoch, warmup, duration):
    return max(0., min(1., (epoch-warmup)/max(duration, 1)))


class EMANormalizer:
    def __init__(self):
        self.values = {}

    def __call__(self, name, value):
        scalar = abs(float(value.detach()))
        if not math.isfinite(scalar):
            raise FloatingPointError(f"Non-finite TCL loss: {name}")
        if scalar > .01:
            self.values[name] = .98*self.values[name]+.02*scalar if name in self.values else scalar
        return (value/max(self.values.get(name, 1.), .01)).clamp(-10., 10.)


def training_loss(model, batch, epoch, normalizer):
    cfg = model.cfg
    main, auxiliary, causal, meta = model.forward_bag(batch)
    full, focus = batch["masks"].flatten(0, 1), batch["focus_masks"].flatten(0, 1)
    seg = segmentation_loss(main, auxiliary, full)
    focus_term = focus_loss(main, auxiliary, focus, full, batch["patch_sizes"])
    outer = F.max_pool3d(full, 3, stride=1, padding=1)
    inner = 1-F.max_pool3d(1-full, 3, stride=1, padding=1)
    band = (outer-inner).clamp_min(0)
    boundary = (F.binary_cross_entropy_with_logits(main, full, reduction="none")*band).sum()/band.sum().clamp_min(1)
    result = seg + cfg.focus_weight*focus_term + cfg.boundary_weight*boundary
    log = {"segmentation": float(seg.detach()), "focus": float(focus_term.detach()),
           "boundary": float(boundary.detach())}
    cr = ramp(epoch, cfg.causal_warmup, cfg.causal_ramp)
    for key, value in causal.items():
        log["tcl_"+key] = float(value.detach())
        if cr and cfg.causal_weights[key]:
            result = result + cr*cfg.causal_weights[key]*normalizer(key, value)
    hr = ramp(epoch, cfg.hierarchy_warmup, cfg.hierarchy_ramp)
    for key, value in hierarchy_losses(model, meta, batch).items():
        result = result + hr*cfg.hierarchy_weights[key]*value
        log["lhsl_"+key] = float(value.detach())
    return result, log

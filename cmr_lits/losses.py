"""Training objectives for the tumor decoder, TCL and LHSL."""

import torch
from torch.nn import functional as F


def soft_dice_loss(logits, target):
    probability = logits.sigmoid().flatten(1)
    target = target.flatten(1)
    overlap = (probability * target).sum(1)
    total = probability.sum(1) + target.sum(1)
    return (1 - (2 * overlap + 1) / (total + 1)).mean()


def segmentation_loss(main, auxiliary, target):
    """Weighted soft Dice at the full, half and quarter resolutions (§3.3)."""
    half, quarter = auxiliary
    full_loss = soft_dice_loss(main, target)
    half_loss = soft_dice_loss(half, F.adaptive_max_pool3d(target, half.shape[2:]))
    quarter_loss = soft_dice_loss(quarter, F.adaptive_max_pool3d(target, quarter.shape[2:]))
    return (full_loss + .35 * half_loss + .15 * quarter_loss) / 1.5


def selected_cross_entropy(logits, targets, valid, multilabel=False):
    if not valid.any():
        return logits.sum() * 0
    loss = F.binary_cross_entropy_with_logits if multilabel else F.cross_entropy
    return loss(logits[valid], targets[valid])


def hierarchy_loss(cfg, outputs, batch):
    """Weighted patch and case supervision and the intervention loss (Eq. 13)."""
    patch_target = batch["patch_presence"].flatten()
    selected_size = batch["patch_sizes"].flatten()
    focality = batch["patch_focality"].flatten()
    case_target = batch["case_presence"]
    size_logits = outputs["size_logits"]
    count_logits = outputs["count_logits"]
    presence_logits = torch.stack(
        (count_logits[:, 0], count_logits[:, 1:].logsumexp(dim=-1)), dim=-1)
    terms = {
        "patch": F.cross_entropy(outputs["presence_logits"], patch_target),
        "patch_focality": selected_cross_entropy(outputs["multiplicity_logits"], focality, focality >= 0),
        "focus_size": selected_cross_entropy(size_logits, selected_size, selected_size >= 0),
        "patch_size": selected_cross_entropy(
            size_logits, batch["patch_size_multihot"].flatten(0, 1), patch_target > 0, multilabel=True),
        "case": F.cross_entropy(presence_logits, case_target),
        "count": F.cross_entropy(count_logits, batch["case_count"]),
        "case_size": selected_cross_entropy(
            outputs["case_size_logits"], batch["case_size_multihot"], case_target > 0, multilabel=True),
    }
    influence = outputs["prompt_influence"]
    positive = influence[patch_target > 0]
    negative = influence[patch_target == 0]
    positive_loss = F.relu(cfg.cf_margin - positive).sum() / max(positive.numel(), 1)
    negative_loss = F.smooth_l1_loss(negative, torch.zeros_like(negative), reduction="sum")
    intervention = positive_loss + negative_loss / max(negative.numel(), 1)
    classification = sum(cfg.hierarchy_weights[name] * term for name, term in terms.items())
    return classification + cfg.intervention_weight * intervention


def training_loss(model, batch, epoch):
    """Joint decoder, TCL and progressively introduced LHSL objectives (Eq. 14)."""
    cfg = model.cfg
    main, auxiliary, causal, outputs = model.forward_bag(batch)
    segmentation = segmentation_loss(main, auxiliary, batch["masks"].flatten(0, 1))
    causal_loss = causal["alignment"] + causal["hsic"] + causal["prototype"] + causal["scale"]
    hierarchy = hierarchy_loss(cfg, outputs, batch)
    ramp = min(1., max(0., (epoch - cfg.hierarchy_warmup) / max(cfg.hierarchy_ramp, 1)))
    return segmentation + causal_loss + ramp * hierarchy

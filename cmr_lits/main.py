"""Patient-level CSV input, two-stage training, ECD calibration and prediction."""
import argparse
import csv
from types import SimpleNamespace
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, RandomSampler

from .losses import EMANormalizer, segmentation_loss, training_loss
from .model import (CMRLiTS, UNet, encode_text, load_text, sha256, case_dice,
                    proposals, fit_logistic, scores, render, choose_thresholds)


# Shared training and inference parameters

class Config(SimpleNamespace):
    """Shared defaults; optional JSON overrides use the same parameter names."""
    def __init__(self, **overrides):
        defaults = dict(
            seed=42, patch_size=[64, 128, 128], spacing=None,
            hu_window=[-70., 220.], liver_window=[-200., 300.], liver_shape=[80, 192, 192],
            base_channels=32, feature_dim=128, bag_size=4, case_batch=3,
            bags_per_case=4, patch_budget_per_case=16, workers=4,
            epochs=320, liver_epochs=180, learning_rate=2e-4, weight_decay=1e-4,
            warmup_epochs=5, val_interval=10, grad_clip=12., overlap=.5, roi_margin_mm=16.,
            size_cutoffs=[30., 50.], scale_range_mm=None, sample_points=256, hsic_points=128,
            prototype_temperature=.5, prototype_tangent_radius=1.5,
            scale_kappa=1., scale_max_tangent=3., r_min=.2, r_max=.8, scale_max_voxels=20000,
            causal_weights={"alignment": .02, "hsic": .02, "prototype": .02, "scale": .01},
            causal_warmup=40, causal_ramp=40, hierarchy_warmup=10, hierarchy_ramp=30,
            hierarchy_temperature=.35, hierarchy_margin=.75, cf_margin=.2,
            hierarchy_weights={"patch": .05, "case": .04, "count": .06, "focus_size": .02,
                               "patch_size": .02, "patch_focality": .03, "case_size": .02,
                               "factor_independence": .01, "structure": .01,
                               "prompt_cf": .015, "consistency": .015},
            focus_weight=.2, boundary_weight=.08,
            segmentation_thresholds=[.2, .3, .4, .5, .6, .7], proposal_threshold=.12,
            max_candidates=32, peak_candidates=16, peak_window=[9, 21, 21],
            peak_crop=[24, 48, 48], peak_relative=.35, candidate_batch=2,
            decision_l2=.001, decision_steps=1200, decision_lr=.05,
            decision_thresholds=[.1, .25, .5, .75, .9], boundary_ratios=[.6, .8, 1.],
            seed_ratios=[1., .9, .8])
        if overrides.keys() - defaults.keys():
            raise ValueError("Unknown configuration parameter")
        super().__init__(**(defaults | overrides))

    def validate(self):
        if any(len(s) != 3 or any(v < 16 or v % 8 for v in s)
               for s in (self.patch_size, self.liver_shape)):
            raise ValueError("Spatial shapes require three multiples of 8, each >=16")
        if self.spacing is not None and (len(self.spacing) != 3 or min(self.spacing) <= 0):
            raise ValueError("spacing requires three positive values in z,x,y order")
        if self.bag_size < 2 or self.base_channels < 2 or self.feature_dim < 4 or not 0 <= self.overlap < 1:
            raise ValueError("Invalid bag size, model width or sliding-window overlap")
        if self.size_cutoffs != [30., 50.] or not 0 < self.r_min < self.r_max < 1:
            raise ValueError("Require 30/50-mm size groups and 0<r_min<r_max<1")
        if self.scale_kappa <= 0 or self.scale_max_tangent <= 2*math.atanh(self.r_max):
            raise ValueError("Scale mapping requires kappa>0 and Tmax>rho(0)")
        if self.scale_range_mm is not None and self.scale_range_mm[1] <= self.scale_range_mm[0]:
            raise ValueError("Invalid training size range")
        return self


def load_config(path=None):
    values = json.loads(Path(path).read_text()) if path else {}
    return Config(**values).validate()


def save_config(path, cfg):
    write_json(path, vars(cfg))


# Patient manifests, physical image grids and lesion-aware patch bags

CC = ndi.generate_binary_structure(3, 1)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_manifest(path):
    """Read case_id, patient_id, image, label, split from a patient-level CSV."""
    path = Path(path).resolve()
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    patients, ids, images = {}, set(), set()
    for row in rows:
        if any(not row.get(k) for k in ("case_id", "patient_id", "image", "label", "split")):
            raise ValueError("CSV requires case_id, patient_id, image, label and split")
        if row["split"] not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        if patients.setdefault(row["patient_id"], row["split"]) != row["split"]:
            raise ValueError("A patient occurs in multiple splits")
        for key in ("image", "label"):
            row[key] = str((path.parent / row[key]).resolve())
            if not Path(row[key]).is_file():
                raise FileNotFoundError(row[key])
        if row["case_id"] in ids or row["image"] in images or row["image"] == row["label"]:
            raise ValueError("Duplicate case/image or identical image and label")
        ids.add(row["case_id"])
        images.add(row["image"])
    if {r["split"] for r in rows} != {"train", "val", "test"}:
        raise ValueError("Each of train/val/test must contain patients")
    return rows


def image_grid(path):
    original = nib.load(str(path))
    image = nib.as_closest_canonical(original)
    if len(image.shape) != 3:
        raise ValueError("Expected a 3D CT volume")
    spacing = np.asarray(nib.affines.voxel_sizes(image.affine))[[2, 0, 1]]
    if np.any(spacing <= 0) or not np.isfinite(spacing).all():
        raise ValueError("Invalid physical spacing")
    # Sheared grids cannot be described by three independent voxel spacings.
    axes = image.affine[:3, :3]
    unit = axes / np.linalg.norm(axes, axis=0)
    if not np.allclose(unit.T @ unit, np.eye(3), atol=1e-4):
        raise ValueError("Resample a sheared CT to an orthogonal grid first")
    vol = np.asarray(image.dataobj, np.float32).transpose(2, 0, 1)
    if not np.isfinite(vol).all():
        raise ValueError("Non-finite CT intensities")
    return vol, spacing, image, original


def aligned_label(path, image):
    label = nib.load(str(path))
    if label.shape != image.shape or not np.allclose(label.affine, image.affine, atol=1e-4):
        label = resample_from_to(label, (image.shape, image.affine), order=0)
    arr = np.asarray(label.dataobj).transpose(2, 0, 1)
    if not np.isfinite(arr).all() or not np.isin(arr, [0, 1, 2]).all():
        raise ValueError("Use a combined label: background=0, liver=1, tumor=2")
    return arr.astype(np.uint8)


def save_mask(path, mask, canonical, original):
    img = nib.Nifti1Image(np.asarray(mask, np.uint8).transpose(1, 2, 0), canonical.affine)
    img = resample_from_to(img, (original.shape, original.affine), order=0)
    out = nib.Nifti1Image(np.asarray(img.dataobj, np.uint8), original.affine, original.header.copy())
    out.set_data_dtype(np.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(out, str(path))


def resize(array, shape, order):
    # Endpoint-aligned interpolation with an explicit output shape.
    grid = np.meshgrid(*[np.linspace(0, n-1, int(m)) for n, m in zip(array.shape, shape)], indexing="ij")
    return ndi.map_coordinates(array, np.asarray(grid), order=order, mode="nearest", prefilter=False)


def resample(array, old_spacing, target_spacing, order):
    shape = np.maximum(1, np.rint((np.asarray(array.shape)-1) * np.asarray(old_spacing) /
                                 np.asarray(target_spacing)).astype(int) + 1)
    # Affine transform preserves the physical location of voxel zero.
    return ndi.affine_transform(array, np.diag(np.asarray(target_spacing)/np.asarray(old_spacing)),
                                output_shape=tuple(shape), order=order, mode="nearest", prefilter=False)


def normalize(array, window):
    return ((np.clip(array, *window) - window[0]) / (window[1] - window[0])).astype(np.float32)


def extract(array, center, shape):
    start = np.rint(center).astype(int) - np.asarray(shape)//2
    stop = start + shape
    lo, hi = np.maximum(start, 0), np.minimum(stop, array.shape)
    out = np.zeros(shape, dtype=array.dtype)
    if np.all(hi > lo):
        dst = tuple(slice(int(a-b), int(c-b)) for a, b, c in zip(lo, start, hi))
        src = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        out[dst] = array[src]
    return out


def size_class(diameter):
    return 0 if diameter < 30 else 1 if diameter <= 50 else 2


def components(mask, spacing):
    labels, n = ndi.label(mask, CC)
    records = []
    for cid, box in enumerate(ndi.find_objects(labels), 1):
        if box is None:
            continue
        local = labels[box] == cid
        coords = np.argwhere(local) + np.asarray([s.start for s in box])
        diameter = float(max((s.stop-s.start)*v for s, v in zip(box, spacing)))
        records.append({"id": cid, "diameter": diameter, "size": size_class(diameter),
                        "center": coords.mean(0), "anchor": coords[len(coords)//2],
                        "voxels": len(coords)})
    return labels, records


def fit_training_geometry(rows, cfg):
    spacings, diameters = [], []
    for r in rows:
        if r["split"] != "train":
            continue
        _, sp, image, _ = image_grid(r["image"])
        spacings.append(sp)
        label = aligned_label(r["label"], image)
        if not np.any(label == 1):
            raise ValueError(f"Stage 1 needs a liver mask: {r['case_id']}")
        _, lesions = components(label == 2, sp)
        diameters.extend(x["diameter"] for x in lesions)
    if cfg.spacing is None:
        cfg.spacing = np.median(spacings, axis=0).tolist()
    if cfg.scale_range_mm is None:
        if not diameters:
            raise ValueError("No reference tumors in training set")
        lo, hi = min(diameters), max(diameters)
        cfg.scale_range_mm = [lo, max(hi, lo+1.)]
    return cfg.validate()


class BagDataset(Dataset):
    def __init__(self, rows, cfg, stage="tumor"):
        if any(r["split"] != "train" for r in rows):
            raise ValueError("Only training patients enter the optimizer dataset")
        self.rows, self.cfg, self.stage, self.epoch = rows, cfg, stage, 0
        self.index = []
        for i, r in enumerate(rows):
            if stage == "liver":
                repeats = 1
            else:
                # Header/label-only inventory; no CT intensities retained here.
                image = nib.as_closest_canonical(nib.load(r["image"]))
                label = aligned_label(r["label"], image)
                sp = np.asarray(nib.affines.voxel_sizes(image.affine))[[2, 0, 1]]
                _, lesions = components(label == 2, sp)
                small = any(x["size"] == 0 for x in lesions)
                repeats = cfg.bags_per_case + 2*small + 2*(len(lesions) > 1)
            self.index.extend((i, ordinal) for ordinal in range(repeats))

    def __len__(self):
        return len(self.index)

    @lru_cache(maxsize=1)
    def volume(self, i):
        r = self.rows[i]
        vol, spacing, image, _ = image_grid(r["image"])
        label = aligned_label(r["label"], image)
        return resample(vol, spacing, self.cfg.spacing, 1), resample(label, spacing, self.cfg.spacing, 0)

    def __getitem__(self, index):
        cfg = self.cfg
        i, ordinal = self.index[index]
        rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, self.epoch, index]))
        vol, seg = self.volume(i)
        if self.stage == "liver":
            x = resize(normalize(vol, cfg.liver_window), cfg.liver_shape, 1)
            y = resize((seg > 0).astype(np.float32), cfg.liver_shape, 0)
            for axis in range(3):
                if rng.random() < .5:
                    x, y = np.flip(x, axis), np.flip(y, axis)
            return {"image": torch.from_numpy(x.copy())[None], "mask": torch.from_numpy(y.copy())[None]}

        x = normalize(vol, cfg.hu_window)
        labels, lesions = components(seg == 2, cfg.spacing)
        lesions.sort(key=lambda r: (r["diameter"], r["id"]))
        by_id = {r["id"]: r for r in lesions}
        schedule = []
        for view in range(7):
            for lesion in lesions:
                nviews = (6, 3, 2)[lesion["size"]] + int(len(lesions) > 1)
                if view < nviews:
                    schedule.append((lesion, view))
        positives = max(1, cfg.bag_size - 1)
        offset = (self.epoch * sum(j == i for j, _ in self.index) + ordinal) * positives
        liver_coords = np.argwhere(seg > 0)
        safe = (seg > 0) & ~ndi.binary_dilation(seg == 2, iterations=6)
        safe &= (x > .45) & (x < .82)
        negative_coords = np.argwhere(safe)
        images, masks, focuses, presence, sizes, focality, multi, scales = ([] for _ in range(8))
        for k in range(cfg.bag_size):
            lesion = None
            if schedule and k < positives:
                lesion, view = schedule[(offset+k) % len(schedule)]
                center = lesion["anchor"].astype(float).copy()
                if view % 4 == 1:
                    focus_all = labels == lesion["id"]
                    boundary = np.argwhere(focus_all & ~ndi.binary_erosion(focus_all, CC))
                    center = boundary[rng.integers(len(boundary))].astype(float)
                elif view % 4 == 3:
                    center += rng.choice([-1, 1], 3) * rng.uniform(.3, .43, 3) * cfg.patch_size
                else:
                    center += rng.integers(-8, 9, 3)
            else:
                pool = negative_coords if k >= positives and len(negative_coords) else liver_coords
                center = pool[rng.integers(len(pool))] if len(pool) else np.asarray(x.shape)/2
            lp = extract(labels, center, cfg.patch_size)
            if lesion is not None and not np.any(lp == lesion["id"]):
                center = lesion["anchor"]
                lp = extract(labels, center, cfg.patch_size)
            xp = extract(x, center, cfg.patch_size)
            focus = (lp == lesion["id"]) if lesion is not None else np.zeros_like(lp, bool)
            # All geometric transforms share the same full mask, focus and component IDs.
            for axis in range(3):
                if rng.random() < .5:
                    xp, lp, focus = (np.flip(a, axis) for a in (xp, lp, focus))
            xp = np.clip(xp * rng.uniform(.85, 1.15) + rng.uniform(-.08, .08), 0, 1)
            xp = np.power(xp, rng.uniform(.7, 1.5)).astype(np.float32)
            visible = [int(v) for v in np.unique(lp) if v]
            # An incidental lesion in a search/background crop still needs a
            # single-lesion scale target rather than a mixed-foreground proxy.
            if lesion is None and visible:
                lesion = min((by_id[cid] for cid in visible), key=lambda r: (r["diameter"], r["id"]))
                focus = lp == lesion["id"]
            size_hot = np.zeros(3, np.float32)
            for cid in visible:
                size_hot[by_id[cid]["size"]] = 1
            valid = lesion is not None and focus.any()
            images.append(xp.copy()[None]); masks.append((lp > 0).astype(np.float32)[None])
            focuses.append(focus.astype(np.float32)[None])
            presence.append(int(bool(visible))); sizes.append(lesion["size"] if valid else -1)
            focality.append(int(len(visible) >= 2) if visible else -1); multi.append(size_hot)
            lo, hi = cfg.scale_range_mm
            scales.append(float(np.clip((lesion["diameter"]-lo)/(hi-lo), 0, 1)) if valid else -1.)
        case_sizes = np.zeros(3, np.float32)
        for lesion in lesions:
            case_sizes[lesion["size"]] = 1
        arrays = {"images": np.stack(images), "masks": np.stack(masks), "focus_masks": np.stack(focuses),
                  "patch_presence": np.asarray(presence, np.int64), "patch_sizes": np.asarray(sizes, np.int64),
                  "patch_focality": np.asarray(focality, np.int64), "patch_size_multihot": np.stack(multi),
                  "patch_scales": np.asarray(scales, np.float32),
                  "case_presence": np.asarray(bool(lesions), np.int64),
                  "case_count": np.asarray(min(len(lesions), 2), np.int64), "case_size_multihot": case_sizes}
        return {k: torch.from_numpy(v) for k, v in arrays.items()}


# Lesion matching and evaluation


def match_labels(pred_labels, gt_labels):
    pn, gn = int(pred_labels.max()), int(gt_labels.max())
    if not pn or not gn:
        return [], pn, gn
    pv = np.bincount(pred_labels.ravel(), minlength=pn+1)[1:]
    gv = np.bincount(gt_labels.ravel(), minlength=gn+1)[1:]
    valid = (pred_labels > 0) & (gt_labels > 0)
    code = pred_labels[valid].astype(np.int64)*(gn+1) + gt_labels[valid]
    inter = np.bincount(code, minlength=(pn+1)*(gn+1)).reshape(pn+1, gn+1)[1:, 1:]
    dice = 2*inter/np.maximum(pv[:, None]+gv, 1)
    iou = inter/np.maximum(pv[:, None]+gv-inter, 1)
    cover = inter/np.maximum(gv, 1)
    eligible = (inter > 0) & ((iou >= .1) | (cover >= .1))
    reward = np.where(eligible, 2*(min(pn, gn)+1)+dice+.1*cover, 0.)
    ii, jj = linear_sum_assignment(-reward)
    return [(int(i+1), int(j+1), float(dice[i, j])) for i, j in zip(ii, jj) if eligible[i, j]], pn, gn


def measure(pred, gt, spacing):
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    if pred.ndim != 3 or pred.shape != gt.shape or len(spacing) != 3 or min(spacing) <= 0:
        raise ValueError("Expected matching physical 3D grids")
    hd, assd = None, None
    if pred.any() and gt.any():
        pb = pred & ~ndi.binary_erosion(pred, CC, border_value=0)
        gb = gt & ~ndi.binary_erosion(gt, CC, border_value=0)
        ds = np.r_[ndi.distance_transform_edt(~gb, sampling=spacing)[pb],
                   ndi.distance_transform_edt(~pb, sampling=spacing)[gb]]
        hd, assd = float(np.percentile(ds, 95)), float(ds.mean())
    elif not pred.any() and not gt.any():
        hd, assd = 0., 0.
    pl, _ = ndi.label(pred, CC)
    gl, _ = ndi.label(gt, CC)
    pairs, pn, gn = match_labels(pl, gl)
    matches = {g: (p, dice) for p, g, dice in pairs}
    lesions = []
    for gid, box in enumerate(ndi.find_objects(gl), 1):
        if box is None:
            continue
        diameter = float(max((s.stop-s.start)*v for s, v in zip(box, spacing)))
        pid, dice = matches.get(gid, (0, 0.))
        lesions.append({"gt_id": gid, "pred_id": pid, "diameter_mm": diameter,
                        "size": ["small", "medium", "large"][size_class(diameter)],
                        "dice": dice, "detected": int(pid > 0)})
    return {"dice": case_dice(pred, gt), "hd95_mm": hd, "assd_mm": assd,
            "tp": len(pairs), "fp": pn-len(pairs), "fn": gn-len(pairs)}, lesions


def summarize(rows, lesions):
    tp, fp, fn = [sum(r[k] for r in rows) for k in ("tp", "fp", "fn")]
    out = {"cases": len(rows), "dice": float(np.mean([r["dice"] for r in rows])),
           "tp": tp, "fp": fp, "fn": fn,
           "recall": tp/(tp+fn) if tp+fn else None,
           "precision": tp/(tp+fp) if tp+fp else None,
           "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}
    for key in ("hd95_mm", "assd_mm"):
        valid = [r[key] for r in rows if r[key] is not None]
        out[key] = float(np.mean(valid)) if valid else None
        out[key+"_valid_cases"] = len(valid)
    for size in ("small", "medium", "large"):
        values = [r["dice"] for r in lesions if r["size"] == size]
        out[size+"_dice"] = float(np.mean(values)) if values else None
        out[size+"_lesions"] = len(values)
    return out


# Sliding-window prediction and liver localization

def starts(total, window, step):
    positions = list(range(0, max(total-window, 0)+1, step))
    if positions[-1] != total-window:
        positions.append(total-window)
    return positions


@torch.no_grad()
def sliding_window(model, image, cfg, device):
    shape = cfg.patch_size
    padding = [(0, max(0, n-m)) for n, m in zip(shape, image.shape)]
    padded = np.pad(image, padding)
    weight_axes = [np.exp(-.5*((np.arange(n)-(n-1)/2)/(n*.25))**2) for n in shape]
    weight = np.einsum("i,j,k->ijk", *weight_axes).astype(np.float32).clip(1e-5)
    numerator, denominator = np.zeros_like(padded), np.zeros_like(padded)
    indices = [starts(n, w, max(1, int(w*(1-cfg.overlap)))) for n, w in zip(padded.shape, shape)]
    for i in indices[0]:
        for j in indices[1]:
            for k in indices[2]:
                box = tuple(slice(s, s+w) for s, w in zip((i, j, k), shape))
                x = torch.from_numpy(padded[box].copy())[None, None].to(device)
                pred = model(x)[0].sigmoid()[0, 0].float().cpu().numpy()
                numerator[box] += weight*pred
                denominator[box] += weight
    return (numerator/denominator)[tuple(slice(0, n) for n in image.shape)]


@torch.no_grad()
def liver_probability(model, working_volume, cfg, device):
    x = resize(normalize(working_volume, cfg.liver_window), cfg.liver_shape, 1)
    logits = model(torch.from_numpy(x.copy())[None, None].to(device))[0]
    return resize(logits.sigmoid()[0, 0].cpu().numpy(), working_volume.shape, 1)


def liver_mask(probability, threshold):
    labels, n = ndi.label(probability >= threshold, CC)
    if not n:
        # A CT-only whole-volume fallback avoids a GT-dependent ROI.
        return np.ones_like(probability, bool)
    counts = np.bincount(labels.ravel()); counts[0] = 0
    return ndi.binary_fill_holes(labels == int(counts.argmax()))


def restore_grid(array, old_spacing, spacing, shape):
    return ndi.affine_transform(array, np.diag(np.asarray(spacing)/np.asarray(old_spacing)),
                                output_shape=tuple(shape), order=1, mode="nearest", prefilter=False)


@torch.no_grad()
def predict_volume(liver, tumor, volume, spacing, cfg, device, liver_threshold=.5):
    work = resample(volume, spacing, cfg.spacing, 1)
    lp = liver_probability(liver, work, cfg, device)
    lm = liver_mask(lp, liver_threshold)
    coords = np.argwhere(lm)
    margin = np.ceil(cfg.roi_margin_mm/np.asarray(cfg.spacing)).astype(int)
    lo, hi = np.maximum(coords.min(0)-margin, 0), np.minimum(coords.max(0)+margin+1, work.shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    prob = np.zeros(work.shape, np.float32)
    prob[box] = sliding_window(tumor, normalize(work[box], cfg.hu_window), cfg, device)
    return (restore_grid(prob, cfg.spacing, spacing, volume.shape).clip(0, 1),
            restore_grid(lm.astype(np.float32), cfg.spacing, spacing, volume.shape) >= .5)


# Evidence-guided candidate decision (ECD)


@torch.no_grad()
def evidence(model, volume, prob, spacing, cfg, device):
    rows, labels = proposals(prob, cfg)
    if not rows:
        return rows, labels
    working = normalize(resample(volume, spacing, cfg.spacing, 1), cfg.hu_window)
    patches = []
    for row, box in zip(rows, ndi.find_objects(labels)):
        cid = row["candidate_id"]
        coords = np.argwhere(labels[box] == cid) + np.asarray([s.start for s in box])
        center = coords.mean(0)
        values = prob[labels == cid]
        n = max(1, int(round(.2*len(values))))
        top = float(np.partition(values, -n)[-n:].mean())
        diameter = float(max((s.stop-s.start)*v for s, v in zip(box, spacing)))
        row.update({"seg_max": float(values.max()), "seg_mean": float(values.mean()),
                    "seg_top20": top, "diameter_mm": diameter, "size_class": size_class(diameter),
                    "segmentation": .5*top+.3*float(values.max())+.2*float(values.mean())})
        patches.append(extract(working, center*np.asarray(spacing)/np.asarray(cfg.spacing), cfg.patch_size))
    tokens = []
    for offset in range(0, len(rows), cfg.candidate_batch):
        x = torch.from_numpy(np.stack(patches[offset:offset+cfg.candidate_batch])[:, None]).to(device)
        result = model.evidence(x)
        tokens.append(result["token"])
        for j, row in enumerate(rows[offset:offset+len(x)]):
            presence = float(result["presence_prob"][j])
            size = float(result["size_prob"][j, row["size_class"]])
            magnitude = float(result["intervention_intensity"][j])
            margin = float(result["prompt_influence_score"][j])
            row.update({"presence": presence, "semantic": presence*size,
                        "magnitude": magnitude, "margin_score": margin})
    bag = torch.cat(tokens)[None]
    full = model.hierarchy.case_outputs(bag)["count_prob"][0, 1:].sum()
    for j, row in enumerate(rows):
        remaining = torch.cat([bag[:, :j], bag[:, j+1:]], 1)
        reduced = model.hierarchy.case_outputs(remaining)["count_prob"][0, 1:].sum()
        drop = float(torch.relu(full-reduced))
        row["case_probability_drop"] = drop
        row["intervention"] = .5*row["margin_score"]+.25*math.tanh(row["magnitude"])+.25*drop
    return rows, labels


def label_candidates(rows, labels, gt, spacing):
    gl, lesions = components(gt, spacing)
    pairs, _, _ = match_labels(labels, gl)
    matched = {p: g for p, g, _ in pairs}
    for row in rows:
        gid = matched.get(row["candidate_id"], 0)
        row.update(target=int(gid > 0), gt_lesions=len(lesions),
                   matched_small=int(gid > 0 and lesions[gid-1]["size"] == 0))


# Training, validation-only calibration and deployment


def atomic_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    torch.save(value, temp)
    temp.replace(path)


def initialize_run(manifest, run, config=None):
    rows = load_manifest(manifest)
    recipe = Path(run)/"recipe.json"
    if recipe.exists():
        _, cfg, _ = check_run(manifest, run)
        for key, value in (json.loads(Path(config).read_text()) if config else {}).items():
            if value is not None and value != vars(cfg)[key]:
                raise ValueError(f"Run configuration changed: {key}")
    else:
        cfg = fit_training_geometry(rows, load_config(config))
        write_json(recipe, {"manifest_sha256": sha256(manifest), "config": vars(cfg)})
    return rows, cfg


def check_run(manifest, run):
    record = json.loads((Path(run)/"recipe.json").read_text())
    if record["manifest_sha256"] != sha256(manifest):
        raise ValueError("Patient manifest differs from the training run")
    return load_manifest(manifest), Config(**record["config"]).validate(), record


def load_checkpoint(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = Config(**saved["config"]).validate()
    if saved["stage"] == "liver":
        model = UNet(cfg)
    else:
        model = CMRLiTS(cfg, saved["model"]["hierarchy.text_features"])
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).eval(), saved


@torch.no_grad()
def validation(model, stage, rows, cfg, device, liver=None, liver_threshold=.5):
    thresholds = cfg.segmentation_thresholds
    totals = np.zeros(len(thresholds))
    for row in rows:
        vol, spacing, image, _ = image_grid(row["image"])
        gt = aligned_label(row["label"], image)
        if stage == "liver":
            work = resample(vol, spacing, cfg.spacing, 1)
            prob = liver_probability(model, work, cfg, device)
            gt = resample((gt > 0).astype(np.uint8), spacing, cfg.spacing, 0) > 0
            preds = (liver_mask(prob, t) for t in thresholds)
        else:
            prob, _ = predict_volume(liver, model, vol, spacing, cfg, device, liver_threshold)
            gt = gt == 2
            preds = (prob >= t for t in thresholds)
        totals += [case_dice(p, gt) for p in preds]
    if not rows:
        raise ValueError("Empty validation cohort")
    idx = int(np.argmax(totals))
    return float(totals[idx]/len(rows)), thresholds[idx]


def train(manifest, run, stage, text=None, config=None, device="cuda"):
    rows, cfg = initialize_run(manifest, run, config)
    run = Path(run)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; pass --device cpu or install a CUDA-enabled PyTorch build")
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = run/stage
    if (output/"best.pt").exists():
        raise FileExistsError("Training already exists; choose a new run directory")
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    liver, liver_saved = None, None
    if stage == "tumor":
        liver, liver_saved = load_checkpoint(run/"liver/best.pt", device)
        if text is None:
            raise ValueError("Tumor training requires --text with a verified CLIP cache")
        embeddings = load_text(text)
        model = CMRLiTS(cfg, embeddings).to(device)
        epochs, batch_size = cfg.epochs, cfg.case_batch
    else:
        model = UNet(cfg).to(device)
        epochs, batch_size = cfg.liver_epochs, 1
    dataset = BagDataset(train_rows, cfg, stage)
    generator = torch.Generator().manual_seed(cfg.seed)
    sampler = None
    if stage == "tumor":
        sampler = RandomSampler(dataset, replacement=True,
                                num_samples=math.ceil(len(train_rows)*cfg.patch_budget_per_case/cfg.bag_size),
                                generator=generator)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=sampler is None, sampler=sampler,
                        num_workers=cfg.workers, pin_memory=device.startswith("cuda"),
                        generator=generator, persistent_workers=False)
    opt = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    def schedule(epoch):
        if epoch < cfg.warmup_epochs:
            return (epoch+1)/max(cfg.warmup_epochs, 1)
        progress = min(1., (epoch-cfg.warmup_epochs)/max(epochs-cfg.warmup_epochs-1, 1))
        return .01+.99*.5*(1+math.cos(math.pi*progress))
    scheduler = LambdaLR(opt, schedule)
    normalizer = EMANormalizer()
    best, threshold = -1., .5
    output.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        dataset.epoch = epoch
        model.train()
        total, steps = 0., 0
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            if stage == "liver":
                main, auxiliary = model(batch["image"])
                loss = segmentation_loss(main, auxiliary, batch["mask"])
            else:
                loss, _ = training_loss(model, batch, epoch+1, normalizer)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch+1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()); steps += 1
        scheduler.step()
        score = None
        if (epoch+1) % cfg.val_interval == 0 or epoch+1 == epochs:
            model.eval()
            score, selected_thr = validation(model, stage, val_rows, cfg, device, liver,
                                             liver_saved["threshold"] if liver_saved else .5)
            if score > best:
                best, threshold = score, selected_thr
                atomic_save(output/"best.pt", {"stage": stage, "config": vars(cfg), "epoch": epoch+1,
                                              "model": model.state_dict(), "threshold": threshold, "best_dice": best})
        log = {"epoch": epoch+1, "loss": total/max(steps, 1), "validation_dice": score,
               "best_dice": best, "threshold": threshold, "lr_next": scheduler.get_last_lr()[0]}
        print(f"[{stage}] {json.dumps(log)}", flush=True)


def deployment(run, device="cpu"):
    run = Path(run)
    record = json.loads((run/"recipe.json").read_text())
    liver, ls = load_checkpoint(run/"liver/best.pt", device)
    tumor, ts = load_checkpoint(run/"tumor/best.pt", device)
    binding = {"liver_sha256": sha256(run/"liver/best.pt"), "tumor_sha256": sha256(run/"tumor/best.pt"),
               "manifest_sha256": record["manifest_sha256"]}
    return liver, tumor, tumor.cfg, ls["threshold"], ts["threshold"], binding


def calibrate(manifest, run, device="cuda"):
    """Fit and freeze ECD on validation patients with fixed network weights."""
    rows, _, _ = check_run(manifest, run)
    policy_file = Path(run)/"decision.json"
    if policy_file.exists():
        raise FileExistsError("Decision parameters already exist")
    liver, tumor, cfg, lthr, sthr, binding = deployment(run, device)
    all_rows, cache = [], []
    with tempfile.TemporaryDirectory(dir=run) as temporary:
        for row in rows:
            if row["split"] != "val":
                continue
            vol, spacing, image, _ = image_grid(row["image"])
            prob, _ = predict_volume(liver, tumor, vol, spacing, cfg, device, lthr)
            candidates, labels = evidence(tumor, vol, prob, spacing, cfg, device)
            gt = aligned_label(row["label"], image) == 2
            label_candidates(candidates, labels, gt, spacing)
            all_rows.extend(candidates)
            path = Path(temporary)/f"{len(cache)}.npz"
            np.savez_compressed(path, probability=prob, labels=labels, gt=gt)
            cache.append((candidates, path))

        def cached_cases():
            for candidates, path in cache:
                with np.load(path, allow_pickle=False) as arrays:
                    yield candidates, arrays["labels"], arrays["probability"], arrays["gt"]

        policy = choose_thresholds(cached_cases(), fit_logistic(all_rows, cfg), cfg, sthr)
    write_json(policy_file, {**policy, "binding": binding, "fit_split": "val"})
    print(f"[calibration] {policy['status']}", flush=True)


def load_policy(run, binding):
    policy = json.loads((Path(run)/"decision.json").read_text())
    if policy["binding"] != binding or policy["fit_split"] != "val":
        raise ValueError("Decision parameters do not match the weights or validation protocol")
    return policy


def segment(image_path, context, device):
    liver, tumor, cfg, lthr, policy = context
    vol, spacing, image, original = image_grid(image_path)
    prob, lm = predict_volume(liver, tumor, vol, spacing, cfg, device, lthr)
    candidates, labels = evidence(tumor, vol, prob, spacing, cfg, device)
    mask = lm.astype(np.uint8)
    mask[render(candidates, labels, prob, policy)] = 2
    return mask, spacing, image, original


def prediction_context(run, device):
    liver, tumor, cfg, lthr, _, binding = deployment(run, device)
    return (liver, tumor, cfg, lthr, load_policy(run, binding)), binding


def predict(run, image_path, output, device="cuda"):
    """Predict from a CT without reference annotations."""
    if Path(output).exists():
        raise FileExistsError(output)
    context, _ = prediction_context(run, device)
    mask, _, image, original = segment(image_path, context, device)
    save_mask(output, mask, image, original)


def evaluate(manifest, run, output, device="cuda"):
    """Evaluate the fixed networks and ECD on the test split."""
    rows, _, _ = check_run(manifest, run)
    context, binding = prediction_context(run, device)
    out = Path(output)
    if (out/"summary.json").exists():
        raise FileExistsError("Evaluation already exists; choose another output directory")
    results, lesions = [], []
    for row in rows:
        if row["split"] != "test":
            continue
        mask, spacing, image, original = segment(row["image"], context, device)
        key = hashlib.sha256(row["case_id"].encode()).hexdigest()[:20]+".nii.gz"
        # Save the fixed prediction before reading the test annotation.
        save_mask(out/"predictions"/key, mask, image, original)
        metrics, ll = measure(mask == 2, aligned_label(row["label"], image) == 2, spacing)
        results.append({"case_id": row["case_id"], "prediction_file": key, **metrics})
        lesions.extend({"case_id": row["case_id"], **r} for r in ll)
        print(f"[test] Dice={metrics['dice']:.5f}", flush=True)
    write_json(out/"cases.json", results)
    write_json(out/"lesions.json", lesions)
    write_json(out/"summary.json", {**summarize(results, lesions), "weights": binding, "policy": context[-1]})


# Command-line entry point


def main(argv=None):
    parser = argparse.ArgumentParser(description="CMR-LiTS liver tumor segmentation")
    sub = parser.add_subparsers(dest="command", required=True)
    text = sub.add_parser("text", help="Encode the frozen CLIP ViT-B/16 prompts")
    text.add_argument("--output", required=True)
    text.add_argument("--pretrained", default="openai")
    for command in ("train", "calibrate", "predict", "evaluate"):
        p = sub.add_parser(command)
        p.add_argument("--run", required=True)
        p.add_argument("--device", default="cuda")
        if command != "predict":
            p.add_argument("--manifest", required=True, help="CSV with patient-level splits")
        if command in ("predict", "evaluate"):
            p.add_argument("--output", required=True)
        if command == "predict":
            p.add_argument("--image", required=True)
        if command == "train":
            p.add_argument("--stage", choices=("liver", "tumor"), required=True)
            p.add_argument("--text")
            p.add_argument("--config")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "text":
        encode_text(args["output"], args["pretrained"])
    elif command == "predict":
        predict(args["run"], args["image"], args["output"], args["device"])
    else:
        {"train": train, "calibrate": calibrate, "evaluate": evaluate}[command](**args)

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from modules.checkpoint import atomic_save
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader

from modules.morphology import (
    FRANCA_CHECKPOINT_URL, MorphologyBranch, MorphologyConfig, NestedPrototypeHeads,
    center_nll, ema_update, make_teacher, nested_consistency_loss,
)


def _integer_list(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(","))


def paired_translated_views(image: Tensor, valid: Tensor | None, grid_side: int, *, generator=None):


    if image.ndim != 4 or image.shape[1] != 1 or min(image.shape[-2:]) < 2:
        raise ValueError("Expected [B,1,H,W] current-frame images")
    if image.shape[-1] != image.shape[-2]:
        raise ValueError("Paired views currently require square source scenes")
    batch, _, source_side, _ = image.shape
    crop_fraction = .75

    max_origin = max(1, int(math.floor(grid_side * (1 / crop_fraction - 1))))
    origin_a = torch.randint(0, max_origin + 1, (batch, 2), generator=generator)
    origin_b = torch.randint(0, max_origin + 1, (batch, 2), generator=generator)
    equal = (origin_a == origin_b).all(-1)
    origin_b[equal, 0] = (origin_b[equal, 0] + 1) % (max_origin + 1)
    views, masks = [], []
    for origins in (origin_a, origin_b):
        theta = torch.zeros(batch, 2, 3, device=image.device, dtype=image.dtype)
        theta[:, 0, 0] = theta[:, 1, 1] = crop_fraction

        offset = origins.to(image.device, image.dtype) * (crop_fraction / grid_side)
        theta[:, :, 2] = 2 * offset + crop_fraction - 1
        sampling_grid = F.affine_grid(theta, image.size(), align_corners=False)
        views.append(F.grid_sample(image, sampling_grid, mode="bilinear", padding_mode="zeros", align_corners=False))
        source_valid = torch.ones_like(image, dtype=torch.float32) if valid is None else valid.float()
        sampled_valid = F.grid_sample(source_valid, sampling_grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        masks.append(F.adaptive_avg_pool2d(sampled_valid, (grid_side, grid_side)) > .999)
    return views[0], views[1], masks[0], masks[1], origin_a, origin_b


def corresponding_tokens(features_a: Tensor, features_b: Tensor, mask_a: Tensor, mask_b: Tensor,
                         origin_a: Tensor, origin_b: Tensor, *, return_a_indices=False):

    batch, dim, height, width = features_a.shape
    if height != width or features_b.shape != features_a.shape:
        raise ValueError("Both views must have equal square feature grids")
    all_a, all_b, coordinates, full_a_indices = [], [], [], []
    yy, xx = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    xy_a = torch.stack((xx, yy), -1).reshape(-1, 2)
    for b in range(batch):

        xy_b = xy_a + origin_a[b] - origin_b[b]
        keep = ((xy_b >= 0) & (xy_b < width)).all(-1)
        ia = xy_a[keep].to(features_a.device)
        ib = xy_b[keep].to(features_a.device)
        if ia.numel() == 0:
            continue
        good = mask_a[b, 0, ia[:, 1], ia[:, 0]] & mask_b[b, 0, ib[:, 1], ib[:, 0]]
        ia, ib = ia[good], ib[good]
        all_a.append(features_a[b, :, ia[:, 1], ia[:, 0]].T)
        all_b.append(features_b[b, :, ib[:, 1], ib[:, 0]].T)
        coordinates.append((ia - ib).to(features_a.dtype) / width)
        full_a_indices.append(b * height * width + ia[:, 1] * width + ia[:, 0])
    if not all_a or sum(x.shape[0] for x in all_a) < 2:
        raise ValueError("Fewer than two valid same-physical-patch correspondences")
    result = (torch.cat(all_a), torch.cat(all_b), torch.cat(coordinates))
    return (*result, torch.cat(full_a_indices)) if return_a_indices else result


class CropProbeAccumulator:


    def __init__(self, dim: int, *, centered: bool = False):
        self.xx = torch.zeros(dim, dim, dtype=torch.float64)
        self.yx = torch.zeros(2, dim, dtype=torch.float64)
        self.yy = torch.zeros(2, 2, dtype=torch.float64)
        self.count = 0
        self.centered = centered
        self.sum_z = torch.zeros(dim, dtype=torch.float64)
        self.sum_y = torch.zeros(2, dtype=torch.float64)

    def update(self, delta_z: Tensor, delta_coordinates: Tensor) -> None:
        z, y = delta_z.detach().double().cpu(), delta_coordinates.detach().double().cpu()
        self.xx.add_(z.T @ z)
        self.yx.add_(y.T @ z)
        self.yy.add_(y.T @ y)
        self.count += z.shape[0]
        self.sum_z.add_(z.sum(0))
        self.sum_y.add_(y.sum(0))

    def solve(self, ridge: float = 1e-3):
        if self.count < 3 or ridge <= 0:
            raise ValueError("Probe needs >=3 correspondences and positive ridge")
        if torch.linalg.eigvalsh(self.yy / self.count).min() < 1e-10:
            raise ValueError("Probe translations must cover both x and y, not one line")
        xx, yx = self.xx / self.count, self.yx / self.count
        yy = self.yy / self.count
        if self.centered:
            mean_z, mean_y = self.sum_z / self.count, self.sum_y / self.count
            xx = xx - mean_z[:, None] * mean_z[None]
            yx = yx - mean_y[:, None] * mean_z[None]
            yy = yy - mean_y[:, None] * mean_y[None]
        w = torch.linalg.solve(xx + ridge * torch.eye(xx.shape[0], dtype=xx.dtype), yx.T).T
        _, singular_values, vh = torch.linalg.svd(w, full_matrices=False)
        rank = int((singular_values > max(float(singular_values.max()) * 1e-6, 1e-10)).sum())
        basis = vh[:rank].T.float()
        mse = torch.trace(yy - 2 * w @ yx.T + w @ xx @ w.T)
        return basis, w.float(), {"correspondences": self.count, "rank": rank,
                                  "probe_mse": float(mse), "ridge": ridge,
                                  "singular_values": singular_values.tolist(),
                                  "intercept": ((self.sum_y / self.count) - w @ (self.sum_z / self.count)).tolist() if self.centered else [0.,0.]}


def _dataset(args, split: str):
    from modules.dataset import CenterDataset
    return CenterDataset(args.data_root, split=split, interval_hours=args.interval_hours,
                         size=args.output_size, image_size=args.image_size,
                         num_frames=max(1, args.frames),
                         radius_km=args.radius_km, guess="controlled", seed=args.guess_seed)


def _loader(args, split: str, *, shuffle: bool):
    return DataLoader(_dataset(args, split), batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.workers, pin_memory=args.device.startswith("cuda"),
                      generator=torch.Generator().manual_seed(args.seed))


def _build(args, *, trainable: bool):
    if args.init:
        model = MorphologyBranch.from_checkpoint(args.init, frozen=not trainable, repo=args.repo)
        if model.config.image_size != args.image_size or model.config.output_size != args.output_size:
            raise ValueError("Checkpoint image/output sizes differ from requested data configuration")
        if model.config.backend != args.backend:
            raise ValueError("Checkpoint backend must match explicit --backend")
        cfg = asdict(model.config)
        cfg["frames"] = args.frames
        if args.feature_prefix is not None:
            cfg["feature_prefix"] = args.feature_prefix
        if args.stage == "probe":
            cfg["position_rounds"] = args.position_rounds
        if cfg != asdict(model.config):
            rebuilt = MorphologyBranch(MorphologyConfig(**cfg), _load_pretrained=False)
            current = rebuilt.state_dict()
            compatible = {k: v for k, v in model.state_dict().items() if k in current and current[k].shape == v.shape}
            rebuilt.load_state_dict(compatible, strict=False)
            rebuilt.bounded_upstream=getattr(model,"bounded_upstream",False)
            if cfg["feature_prefix"] != model.config.feature_prefix:


                rebuilt.position.set_basis(torch.empty(rebuilt.encoder.dim,0))
            model = rebuilt
        model.set_encoder_trainable(trainable)
    else:
        model = MorphologyBranch(MorphologyConfig(backend=args.backend, image_size=args.image_size,
            output_size=args.output_size, checkpoint=args.checkpoint, repo=args.repo, frozen=not trainable,
            frames=args.frames, feature_prefix=args.feature_prefix or 0,
            franca_position=args.franca_position, rasa_checkpoint=args.rasa_checkpoint))
    return model.to(args.device)


@torch.no_grad()
def _validate(model, loader, device, *, precision="fp32"):
    model.eval()
    loss_sum, count = 0., 0
    for batch in loader:
        inside = batch["inside"].to(device).bool()
        if not inside.any():
            continue
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                            dtype=torch.bfloat16, enabled=precision == "bf16" and device.startswith("cuda")):
            logits = model(batch["frames"].to(device), batch["valid"].to(device))["logits"]
            loss = center_nll(logits.float(), batch["target"].to(device), inside)
        loss_sum += float(loss) * int(inside.sum())
        count += int(inside.sum())
    if not count:
        raise RuntimeError("Validation has no in-search-domain targets; cannot select an encoder snapshot")
    return loss_sum / count


def run_nested(args):
    model = _build(args, trainable=not args.freeze_encoder)
    if int(model.position.rank) != 0:
        raise ValueError("Stage-2 adaptation must precede the position-probe stage")
    mode = "none" if args.stage == "fit" else args.nested_mode
    dims = _integer_list(args.prefixes)
    counts = _integer_list(args.prototypes)
    if mode == "single":
        dims, counts = (model.encoder.dim,), (counts[-1],)
    heads = None if mode == "none" else NestedPrototypeHeads(dims, counts).to(args.device)
    if heads is not None and dims[-1] != model.encoder.dim:
        raise ValueError(f"Largest --prefixes dimension must be {model.encoder.dim}")
    teacher_encoder = make_teacher(model.encoder) if heads is not None else None
    teacher_heads = make_teacher(heads) if heads is not None else None
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.encoder_lr},
        {"params": list(model.adapter.parameters()) + list(model.temporal.parameters()) + list(model.heatmap.parameters()) + (list(heads.parameters()) if heads is not None else []), "lr": args.lr},
    ], weight_decay=.01, foreach=False)
    train_loader, val_loader = _loader(args, "train", shuffle=True), _loader(args, "val", shuffle=False)
    best, steps = float("inf"), 0
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(args.seed)
    amp_enabled = args.precision == "bf16" and args.device.startswith("cuda")
    if amp_enabled and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support bf16; choose --precision fp32")
    for epoch in range(args.epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            frames, valid = batch["frames"].to(args.device), batch["valid"].to(args.device)
            with torch.autocast(device_type="cuda" if args.device.startswith("cuda") else "cpu",
                                dtype=torch.bfloat16, enabled=amp_enabled):
                logits = model(frames, valid)["logits"]
                supervised = center_nll(logits.float(), batch["target"].to(args.device), batch["inside"].to(args.device))
                nested = supervised * 0
                if heads is not None:
                    side = model.grid_side
                    va, vb, ma, mb, oa, ob = paired_translated_views(frames[:, -1], valid[:, -1], side, generator=rng)
                    student_features = model.encoder(vb)
                    with torch.no_grad():
                        teacher_features = teacher_encoder(va)
                    _, zb, _, a_indices = corresponding_tokens(teacher_features, student_features, ma, mb, oa, ob, return_a_indices=True)
                    all_teacher = teacher_features.permute(0, 2, 3, 1).reshape(-1, model.encoder.dim)
                    valid_teacher = ma.flatten()
                    lookup = torch.full((len(all_teacher),), -1, device=frames.device, dtype=torch.long)
                    lookup[valid_teacher] = torch.arange(int(valid_teacher.sum()), device=frames.device)
                    with torch.no_grad():
                        teacher_scores = teacher_heads(all_teacher[valid_teacher])
                    nested = nested_consistency_loss(heads(zb), teacher_scores,
                        student_temperature=args.student_temperature, teacher_temperature=args.teacher_temperature,
                        teacher_index=lookup[a_indices])
                loss = args.nested_weight * nested + args.center_weight * supervised
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + (list(heads.parameters()) if heads is not None else []), 1., foreach=False)
            optimizer.step()
            if heads is not None:
                ema_update(teacher_encoder, model.encoder, args.ema)
                ema_update(teacher_heads, heads, args.ema)
            steps += 1
            if steps % args.log_every == 0:
                print(json.dumps({"stage": "nest", "epoch": epoch, "step": steps, "loss": float(loss.detach()),
                                  "nested": float(nested.detach()), "center": float(supervised.detach())}), flush=True)
            if args.max_steps and steps >= args.max_steps:
                break
        optimizer.zero_grad(set_to_none=True)
        validation_nll = _validate(model, val_loader, args.device, precision=args.precision)
        print(json.dumps({"epoch": epoch, "validation_nll": validation_nll}), flush=True)
        if validation_nll < best:
            best = validation_nll
            atomic_save(model.checkpoint_dict(stage="nested", epoch=epoch, step=steps, validation_nll=best,
                       bounded_upstream=bool(args.max_steps or getattr(model,"bounded_upstream",False)),
                       prefix_dims=dims if heads is not None else (), prototype_counts=counts if heads is not None else (),
                       heads=heads.state_dict() if heads is not None else {},
                       ema_encoder=teacher_encoder.state_dict() if heads is not None else {},
                       ema_heads=teacher_heads.state_dict() if heads is not None else {},
                       protocol={"training_split": "train", "selection_split": "val", "seed": args.seed,
                                 "interval_hours": args.interval_hours, "radius_km": args.radius_km,
                                 "nested_weight": args.nested_weight, "center_weight": args.center_weight,
                                 "ema": args.ema, "precision": args.precision,
                                 "nested_mode": mode, "frames": args.frames,
                                 "outside_center_targets": "excluded_not_clamped"}), output)
        if args.max_steps and steps >= args.max_steps:
            break


@torch.no_grad()
def run_probe(args):
    if not args.init:
        raise ValueError("probe requires --init with the validation-selected stage-2 snapshot")
    model = _build(args, trainable=False).eval()
    mode = args.position_mode
    probe_dim = model.adapter.in_channels
    model.position.set_basis(torch.empty(model.encoder.dim, 0, device=args.device), args.rho_crop)
    rng = torch.Generator().manual_seed(args.seed)
    diagnostics, probes = [], []
    for round_index in range(args.position_rounds if mode != "none" else 0):
        stats = CropProbeAccumulator(probe_dim, centered=mode == "absolute")
        for batch_index, batch in enumerate(_loader(args, "train", shuffle=False)):
            frame, valid = batch["frames"][:, -1].to(args.device), batch["valid"][:, -1].to(args.device)
            for _ in range(args.views_per_frame):
                va, vb, ma, mb, oa, ob = paired_translated_views(frame, valid, model.grid_side, generator=rng)
                fa = model.position(model.encoder(va))[:, :probe_dim]
                fb = model.position(model.encoder(vb))[:, :probe_dim]
                if mode == "absolute":
                    side = fa.shape[-1]
                    yy, xx = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
                    coordinates = (torch.stack((xx, yy), -1).reshape(1, -1, 2) + .5) / side
                    keep = ma.flatten()
                    z = fa.permute(0, 2, 3, 1).reshape(-1, probe_dim)[keep]
                    y = coordinates.expand(len(frame), -1, -1).reshape(-1, 2).to(args.device)[keep]
                    stats.update(z, y)
                else:
                    za, zb, delta = corresponding_tokens(fa, fb, ma, mb, oa, ob)
                    stats.update(za - zb, delta)
            if args.max_batches and batch_index + 1 >= args.max_batches:
                break
        candidate, probe, details = stats.solve(args.ridge)
        old = model.position.basis[:probe_dim, :int(model.position.rank)].double().cpu()
        if mode == "random":
            candidate = torch.randn(probe_dim, candidate.shape[1], generator=rng)

        candidate = candidate.double()
        candidate = candidate - old @ (old.T @ candidate)
        u, s, _ = torch.linalg.svd(candidate, full_matrices=False)
        fresh = u[:, s > 1e-6]
        combined = torch.cat((old, fresh), 1).float().to(args.device)
        full_basis = torch.zeros(model.encoder.dim, combined.shape[1], device=args.device)
        full_basis[:probe_dim] = combined
        model.position.set_basis(full_basis, args.rho_crop)
        details.update(round=round_index + 1, new_rank=fresh.shape[1], cumulative_rank=combined.shape[1], mode=mode)
        diagnostics.append(details)
        probes.append(probe)
    model.config.rho_crop = args.rho_crop
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(model.checkpoint_dict(stage="probe", source_checkpoint=str(Path(args.init)),
               bounded_upstream=bool(args.max_batches or getattr(model,"bounded_upstream",False)),
               probe=probes, probe_diagnostics=diagnostics,
               protocol={"probe_split": "train", "seed": args.seed, "views_per_frame": args.views_per_frame,
                         "same_physical_patch": mode in ("difference", "random"), "rho_crop": args.rho_crop,
                         "position_mode": mode, "position_rounds": args.position_rounds,
                         "actual_removed_rank": int(model.position.rank),
                         "probe_feature_dimension":probe_dim,
                         "encoder_frozen": True, "subspace_frozen": True}), output)
    print(json.dumps(diagnostics), flush=True)


@torch.no_grad()
def run_diagnostics(args):


    if not args.init:
        raise ValueError("diagnose needs --init with a frozen morphology snapshot")
    model = _build(args, trainable=False).eval()
    probe_dim = model.adapter.in_channels
    stats = {name: CropProbeAccumulator(probe_dim) for name in ("raw", "debiased")}
    def pairs(split, limit, seed):
        generator = torch.Generator().manual_seed(seed)
        for index, batch in enumerate(_loader(args, split, shuffle=False)):
            frame = batch["frames"][:, -1].to(args.device)
            valid = batch["valid"][:, -1].to(args.device)
            for _ in range(args.views_per_frame):
                va,vb,ma,mb,oa,ob = paired_translated_views(frame, valid, model.grid_side, generator=generator)
                fa,fb = model.encoder(va),model.encoder(vb)
                raw_a,raw_b,delta = corresponding_tokens(fa[:,:probe_dim],fb[:,:probe_dim],ma,mb,oa,ob)
                clean_a,clean_b,_ = corresponding_tokens(model.position(fa)[:,:probe_dim],model.position(fb)[:,:probe_dim],ma,mb,oa,ob)
                yield {"raw": (raw_a,raw_b), "debiased": (clean_a,clean_b)},delta
            if limit and index + 1 >= limit:
                break
    for views,target in pairs("train",args.max_train_batches,args.seed):
        for name,(za,zb) in views.items():
            stats[name].update(za-zb,target)
    probes = {name: stat.solve(args.ridge)[1] for name,stat in stats.items()}
    totals = {name:{"cosine_sum":0.,"shuffled_cosine_sum":0.,"sse":0.} for name in stats}
    count,sy,yy = 0,torch.zeros(2,dtype=torch.float64),torch.zeros(2,dtype=torch.float64)
    for views,target in pairs(args.split,args.max_eval_batches,args.seed+1):
        truth=target.double().cpu()
        count+=len(truth);sy+=truth.sum(0);yy+=(truth**2).sum(0)
        for name,(za,zb) in views.items():
            prediction=(za-zb).float().cpu() @ probes[name].T
            totals[name]["sse"]+=float(((prediction.double()-truth)**2).sum())
            totals[name]["cosine_sum"]+=float(F.cosine_similarity(za.float(),zb.float()).sum())
            totals[name]["shuffled_cosine_sum"]+=float(F.cosine_similarity(za.float(),zb.float().roll(1,0)).sum())
    if count == 0:
        raise ValueError("No valid held-out physical patch correspondences")
    sst=float((yy-sy**2/count).sum())
    report={"checkpoint":str(args.init),"probe_fit_split":"train","evaluation_split":args.split,
            "fresh_residual_probes":True,"ridge":args.ridge,"correspondences":count,
            "probe_fit_correspondences":stats["raw"].count,
            "max_train_batches":args.max_train_batches,"max_eval_batches":args.max_eval_batches,
            "views_per_frame":args.views_per_frame,
            "actual_removed_rank":int(model.position.rank),"feature_dimension":probe_dim,
            "raw_encoder_dimension":model.encoder.dim,
            "feature_prefix":model.config.feature_prefix,"franca_position":model.config.franca_position,
            "raw_definition":"encoder output before the task crop projection; includes any configured official position head",
            "seed":args.seed,"metrics":{}}
    for name,total in totals.items():
        report["metrics"][name]={"same_patch_cosine":total["cosine_sum"]/count,
            "shuffled_patch_cosine":total["shuffled_cosine_sum"]/count,
            "crop_delta_mse":total["sse"]/count,"crop_delta_r2":1-total["sse"]/sst if sst>0 else None}
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report),flush=True)


def run_smoke():

    torch.manual_seed(17)
    torch.set_num_threads(2)
    model = MorphologyBranch(MorphologyConfig(backend="smoke", image_size=56, output_size=32, hidden_dim=16, frozen=False))
    x = torch.rand(2, 4, 1, 56, 56)
    mask = torch.ones_like(x, dtype=torch.bool)
    result = model(x, mask)
    center = center_nll(result["logits"], torch.tensor([[12, 13], [-9, 40]]), torch.tensor([True, False]))
    va, vb, ma, mb, oa, ob = paired_translated_views(x[:, -1], mask[:, -1], 4)
    za, zb, delta = corresponding_tokens(model.encoder(va), model.encoder(vb), ma, mb, oa, ob)
    heads = NestedPrototypeHeads((8, 16, 32), (4, 8, 16))
    teacher = make_teacher(heads)
    nested = nested_consistency_loss(heads(zb), teacher(za.detach()))
    (center + nested).backward()
    if not torch.isfinite(model.encoder.patch.weight.grad).all():
        raise AssertionError("Nonfinite encoder gradient")
    ema_update(teacher, heads)

    q, _ = torch.linalg.qr(torch.randn(32, 2))
    y = torch.randn(200, 2)
    z = y @ q.T
    stats = CropProbeAccumulator(32)
    stats.update(z, y)
    basis, _, diagnostics = stats.solve(1e-6)
    model.position.set_basis(basis)
    before = z.T.reshape(1, 32, 10, 20)
    after = model.position(before)
    if after.abs().max() > 2e-5:
        raise AssertionError("Position projection did not remove known probe subspace")

    yy, xx = torch.meshgrid(torch.arange(4), torch.arange(4), indexing="ij")
    grid = torch.stack((xx, yy)).float()[None]
    a_origin, b_origin = torch.tensor([[0, 0], [1, 0]]), torch.tensor([[1, 1], [0, 1]])
    fa = grid + a_origin[:, :, None, None]
    fb = grid + b_origin[:, :, None, None]
    ones = torch.ones(2, 1, 4, 4, dtype=torch.bool)
    matched_a, matched_b, _ = corresponding_tokens(fa, fb, ones, ones, a_origin, b_origin)
    if not torch.equal(matched_a, matched_b):
        raise AssertionError("Crop matching did not preserve physical coordinates")
    model.freeze_encoder()
    model.train()
    if model.encoder.training or any(p.requires_grad for p in model.encoder.parameters()):
        raise AssertionError("Frozen encoder was unfrozen by train()")
    print(json.dumps({"backend": "smoke_only_not_scientific", "logits_shape": list(result["logits"].shape),
                      "center_nll": float(center.detach()), "nested_loss": float(nested.detach()),
                      "matched_tokens": len(za), "probe": diagnostics, "status": "passed"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description='Adapt the cloud morphology encoder and fit its position probe.')
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("smoke", help="Small explicit synthetic plumbing checks; no source data or downloads")
    fetch = sub.add_parser("fetch", help="Download/load the pinned official LAION_518 backbone; no training")
    fetch.add_argument("--repo", help="Optional local official Franca repository")
    fetch.add_argument("--checkpoint", help="Optional already-downloaded official checkpoint")
    for name in ("init", "fit", "nest", "probe", "diagnose"):
        p = sub.add_parser(name)
        p.add_argument("--data-root", required=name != "init")
        p.add_argument("--output", required=True)
        p.add_argument("--init", help="Full PCLF morphology checkpoint")
        p.add_argument("--backend", choices=("franca", "dinov2", "pe", "vssd", "smoke"), default="franca")
        p.add_argument("--repo")
        p.add_argument("--checkpoint", help="Official backbone initialization, not PCLF adaptation")
        p.add_argument("--image-size", type=int, default=None, help="Default 448; VSSD defaults to 256")
        p.add_argument("--output-size", type=int, default=256)
        p.add_argument("--frames", type=int, choices=(1,2,4,6,7), default=4)
        p.add_argument("--feature-prefix", type=int, default=None, help="0=all raw channels; otherwise use the first M for decoding")
        p.add_argument("--franca-position", choices=("raw", "official"), default="raw")
        p.add_argument("--rasa-checkpoint", help="Separate official Franca RASA checkpoint")
        p.add_argument("--interval-hours", type=int, choices=(1, 2, 3), default=1)
        p.add_argument("--radius-km", type=float, default=600.)
        p.add_argument("--batch-size", type=int, default=1)
        p.add_argument("--workers", type=int, default=0)
        p.add_argument("--seed", type=int, default=17)
        p.add_argument("--guess-seed", type=int, default=17)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if name in ("nest", "fit"):
            p.add_argument("--epochs", type=int, default=20)
            p.add_argument("--max-steps", type=int, default=0, help="0 means all batches; useful for bounded checks")
            p.add_argument("--encoder-lr", type=float, default=1e-5)
            p.add_argument("--lr", type=float, default=1e-4)
            p.add_argument("--prefixes", default="128,256,512,1024")
            p.add_argument("--prototypes", default="64,128,256,512")
            p.add_argument("--nested-mode", choices=("full", "single", "none"), default="full")
            p.add_argument("--freeze-encoder", action="store_true", help="Train only the shared temporal/heatmap head")
            p.add_argument("--ema", type=float, default=.996)
            p.add_argument("--student-temperature", type=float, default=.1)
            p.add_argument("--teacher-temperature", type=float, default=.04)
            p.add_argument("--nested-weight", type=float, default=1.)
            p.add_argument("--center-weight", type=float, default=1.)
            p.add_argument("--log-every", type=int, default=10)
            p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16" if torch.cuda.is_available() else "fp32")
        elif name == "probe":
            p.add_argument("--max-batches", type=int, default=0)
            p.add_argument("--views-per-frame", type=int, default=4)
            p.add_argument("--ridge", type=float, default=1e-3)
            p.add_argument("--rho-crop", type=float, default=1.)
            p.add_argument("--position-mode", choices=("difference", "absolute", "random", "none"), default="difference")
            p.add_argument("--position-rounds", type=int, default=1)
        elif name == "diagnose":
            p.add_argument("--split",choices=("val","calibration","test"),default="val")
            p.add_argument("--max-train-batches",type=int,default=0)
            p.add_argument("--max-eval-batches",type=int,default=0)
            p.add_argument("--views-per-frame",type=int,default=4)
            p.add_argument("--ridge",type=float,default=1e-3)
    args = parser.parse_args()
    if args.stage == "smoke":
        run_smoke()
    elif args.stage == "fetch":
        model = MorphologyBranch(MorphologyConfig(repo=args.repo, checkpoint=args.checkpoint))
        print(json.dumps({"repo": args.repo, "url": FRANCA_CHECKPOINT_URL, "dim": model.encoder.dim,
                          "patch_size": model.encoder.patch_size, "rasa": False}), flush=True)
    else:
        args.image_size = args.image_size or (256 if args.backend == "vssd" else 448)
        if (args.stage in ("nest", "fit") and args.epochs <= 0) or (args.stage == "probe" and args.views_per_frame <= 0):
            parser.error("Stage iteration counts must be positive")
        torch.manual_seed(args.seed)
        if args.stage == "init":
            model = _build(args, trainable=False)
            atomic_save(model.checkpoint_dict(stage="initialized", note="No TC adaptation performed"), args.output)
        elif args.stage in ("nest", "fit"):
            run_nested(args)
        elif args.stage == "diagnose":
            run_diagnostics(args)
        else:
            run_probe(args)


if __name__ == "__main__":
    main()

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from modules.dataset import CenterDataset
from modules.motion import (MotionFrontend, OfficialMotionFrontend, adaptation_loss,
                     load_motion_checkpoint)


def make_loader(data_root, split, interval_hours=1, size=256, radius_km=600.,
                guess="controlled", seed=17, batch_size=1, workers=0, guess_seed=17):
    dataset = CenterDataset(data_root, split=split, interval_hours=interval_hours,
                            size=size, radius_km=radius_km, guess=guess, seed=guess_seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=(split == "train"),
                      num_workers=workers, generator=torch.Generator().manual_seed(seed))


def _epoch(model, loader, device, optimizer, limit):
    model.train(optimizer is not None)
    totals, count = {}, 0
    with torch.set_grad_enabled(optimizer is not None):
        for index, batch in enumerate(loader):
            if limit is not None and index >= limit:
                break
            valid = batch["valid"].to(device)
            if not (valid[:, 1:] & valid[:, :-1]).any():
                continue
            frames = batch["frames"].to(device)
            terms = adaptation_loss(model, frames, valid)
            if not torch.isfinite(terms["loss"]):
                raise FloatingPointError("Nonfinite motion objective")
            if not terms["valid_fraction"].item():
                continue
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                terms["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            count += frames.shape[0]
            for key, value in terms.items():
                totals[key] = totals.get(key, 0.) + value.detach().item() * frames.shape[0]
    if not count:
        raise ValueError("No usable adjacent IR measurements in this epoch")
    return dict(samples=count, **{key: value/count for key, value in totals.items()})


def main():
    p = argparse.ArgumentParser(description='Adapt the infrared motion estimator.')
    p.add_argument("--data-root", required=True)
    p.add_argument("--output", required=True, type=Path, help="Best training-validation checkpoint")
    p.add_argument("--backend", choices=("official", "compact"), default="official")
    p.add_argument("--weights", default="sintel", help="sintel, kitti or local official .pth")
    p.add_argument("--upstream-repo", help="Optional path to local U2FLOW checkout")
    p.add_argument("--cache", help="Optional official asset cache")
    p.add_argument("--initialize-from", help="Continue adaptation from a previously adapted frontend")
    p.add_argument("--iterations", type=int)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--interval-hours", type=int, choices=(1,2,3), default=1)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--radius-km", type=float, default=600.)
    p.add_argument("--guess", choices=("controlled","history"), default="controlled")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--guess-seed", type=int, default=17)
    p.add_argument("--max-train-batches", type=int)
    p.add_argument("--max-val-batches", type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0:
        p.error("epochs, batch size and learning rate must be positive")
    torch.manual_seed(args.seed)
    if args.initialize_from:
        model = load_motion_checkpoint(args.initialize_from, args.device, args.upstream_repo, args.cache)
    elif args.backend == "official":
        model = OfficialMotionFrontend(args.weights, args.iterations or 12, args.upstream_repo, args.cache)
    else:
        model = MotionFrontend(iterations=args.iterations or 5)
    model.to(args.device)
    opts = dict(interval_hours=args.interval_hours, size=args.size, radius_km=args.radius_km,
                guess=args.guess, seed=args.seed, guess_seed=args.guess_seed,
                batch_size=args.batch_size, workers=args.workers)
    train = make_loader(args.data_root, "train", **opts)
    val = make_loader(args.data_root, "val", **opts)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        train_metrics = _epoch(model, train, args.device, optimizer, args.max_train_batches)

        dev = torch.device(args.device)
        devices = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(args.seed + 1)
            val_metrics = _epoch(model, val, args.device, None, args.max_val_batches)
        print(json.dumps(dict(epoch=epoch+1, train=train_metrics, val=val_metrics)), flush=True)
        if val_metrics["loss"] < best:
            best = val_metrics["loss"]
            payload = dict(motion_state=model.state_dict(), motion_config=model.config, epoch=epoch+1,
                           val=val_metrics, train=train_metrics, protocol=opts, pretrained=args.weights,
                           max_train_batches=args.max_train_batches, max_val_batches=args.max_val_batches)
            with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as f:
                name = f.name
            try:
                torch.save(payload, name)
                os.replace(name, args.output)
            finally:
                Path(name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()

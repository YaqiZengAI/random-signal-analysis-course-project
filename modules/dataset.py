import csv
import hashlib
import os
from collections import defaultdict
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from modules.geometry import geo_to_xy, physical_grid, xy_to_geo

WEST, EAST, SOUTH, NORTH = 109., 179., -15., 55.


def stable_seed(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def read_crop(path, guess_latlon, radius_km, image_size, num_frames=4):

    if not 1 <= num_frames <= 7:
        raise ValueError("Course sequences contain one to seven available observations")
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if a.shape != (7, 640, 640) or a.dtype != np.float32:
        raise ValueError(f"Unexpected course array in {path}: {a.shape}, {a.dtype}")
    xy = physical_grid(image_size, radius_km).numpy()
    lat, lon = xy_to_geo(xy[..., 0], xy[..., 1], *guess_latlon)
    uv = np.stack((2 * (lon - WEST) / (EAST - WEST) - 1,
                   2 * (NORTH - lat) / (NORTH - SOUTH) - 1), axis=-1)
    grid = torch.from_numpy(uv.astype(np.float32))[None].expand(num_frames, -1, -1, -1)
    src = torch.from_numpy(a[num_frames-1::-1].copy(order="C"))[:, None]
    valid = src.isfinite()
    values = F.grid_sample(torch.where(valid, src, 0.), grid, align_corners=False)
    mask = F.grid_sample(valid.float(), grid, align_corners=False) > .9999
    return values.masked_fill(~mask, 0.), mask


def parse_time(stamp):
    return datetime.strptime(stamp, "%Y%m%d%H")


@lru_cache(maxsize=4)
def read_tracks(root):
    histories = defaultdict(dict)
    with (root / "RSMC_Best_Track_Data" / "bst_all.txt").open(encoding="ascii") as f:
        for line in f:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "66666":
                code = fields[1]
            else:
                yy = int(fields[0][:2])
                century = 1900 if yy >= 50 else 2000
                t = parse_time(str(century + yy) + fields[0][2:])
                histories[code][t] = (int(fields[3]) / 10., int(fields[4]) / 10., int(fields[2]))
    return histories


def historical_guess(track, t):
    recent = sorted((time, point) for time, point in track.items()
                    if 0 < (t - time).total_seconds() <= 86400.)
    if not recent or (t - recent[-1][0]).total_seconds() > 12 * 3600:
        return None
    last_t, (lat, lon, _) = recent[-1]
    if len(recent) == 1:
        return lat, lon
    prev_t, (lat0, lon0, _) = recent[-2]
    scale = (t - last_t) / (last_t - prev_t)
    x, y = -geo_to_xy(lat0, lon0, lat, lon) * scale
    return xy_to_geo(x, y, lat, lon)


@lru_cache(maxsize=8)
def load_records(data_root, interval_hours):
    seq = data_root / f"Multiple_frames_{6 * interval_hours}h"
    manifest = next(seq.glob("*_two_class_labels/two_class_target_manifest.csv"))
    tracks = read_tracks(data_root)
    rows = []
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):

            split, name, ident = r["split"], r["image_name"], r["storm_id"]
            idx, t = int(r["target_index"]), parse_time(r["time"])
            path = seq / split / "images" / name
            label = seq / split / "labels" / "TD_center" / "yolo" / (path.stem + ".txt")
            x, y = map(float, label.read_text(encoding="utf-8").splitlines()[idx].split())
            lat, lon = NORTH - (NORTH-SOUTH) * y, WEST + (EAST-WEST) * x
            ref = tracks[ident][t]
            if abs(ref[0]-lat) > .015 or abs(ref[1]-lon) > .015:
                raise ValueError(f"Track/label mismatch: {name} target {idx}")
            if ref[2] == 2:
                rows.append((split, path, ident, t, lat, lon))


    owner = {}
    comps = []
    previous = None
    for split, _, storm, t, _, _ in sorted(rows, key=lambda row: row[3]):
        if storm in owner and owner[storm] != split:
            raise ValueError(f"Storm {storm} crosses official splits")
        owner[storm] = split
        if previous and t-previous[0] <= timedelta(hours=9) and split != previous[1]:
            raise ValueError("Overlapping observations cross official splits")
        if split == "val":
            if previous and previous[1] == split and (t-previous[0]).total_seconds() <= 9*3600:
                comps[-1].add(storm)
            else:
                comps.append({storm})
        previous = (t, split)
    groups = []
    for comp in comps:
        intersect = [g for g in groups if g & comp]
        for g in intersect:
            comp |= g
            groups.remove(g)
        groups.append(comp)
    groups.sort(key=lambda g: stable_seed("|".join(sorted(g))))
    if len(groups) < 2:
        raise ValueError("Cannot form independent validation and calibration folds")
    # Assign whole storm groups to calibration.
    calibration = set().union(*groups[::2])
    return [(("calibration" if split == "val" and s in calibration else split), p,s,t,a,b)
            for split,p,s,t,a,b in rows]


class CenterDataset(Dataset):
    def __init__(self, data_root, split="train", interval_hours=1, size=256, radius_km=600.,
                 guess="controlled", seed=17, image_size=None, offset_km=150., num_frames=4):
        if num_frames not in range(1,8):
            raise ValueError("Available frame counts are 1 through 7")
        self.num_frames = num_frames
        if interval_hours not in (1,2,3) or size < 2 or radius_km <= 0 or offset_km < 0:
            raise ValueError("Invalid interval, grid or crop scale")
        if split not in ("train","val","calibration","test") or guess not in ("controlled","history"):
            raise ValueError("Unknown split or initial-guess protocol")
        self.root = Path(data_root).resolve()
        records = load_records(self.root, interval_hours)
        self.rows = [r for r in records if r[0] == split]
        if (num_frames-1)*interval_hours > 9:


            order = ("train","val","calibration","test")
            lags = [timedelta(hours=j*interval_hours) for j in range(num_frames)]
            earlier = {r[3]-lag for r in records if order.index(r[0]) < order.index(split) for lag in lags}
            self.rows = [r for r in self.rows if all(r[3]-lag not in earlier for lag in lags)]
        self.size, self.image_size = size, image_size or size
        self.radius_km, self.interval_hours = radius_km, interval_hours
        self.guess, self.seed, self.offset_km = guess, seed, offset_km

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.sample(i)

    def sample(self, i, guess_latlon=None):
        _, path, storm, t, lat, lon = self.rows[i]
        key = storm + "_" + t.strftime("%Y%m%d%H")
        if guess_latlon is not None:
            q = guess_latlon
        elif self.guess == "controlled":
            rng = np.random.default_rng(stable_seed(f"{self.seed}/{key}"))
            x, y = rng.normal(0, self.offset_km, 2)
            q = xy_to_geo(x, y, lat, lon)
        else:
            q = historical_guess(read_tracks(self.root)[storm], t)
        n, r = self.size, self.radius_km
        if q is None:
            frames = torch.zeros(self.num_frames,1,self.image_size,self.image_size)
            valid = torch.zeros_like(frames, dtype=torch.bool)
            target, xy, inside = [-1,-1], [np.nan,np.nan], False
        else:
            crop_cache=os.environ.get("PCLF_CROP_CACHE") if guess_latlon is None else None
            if crop_cache:
                from modules.checkpoint import atomic_save
                crop_fingerprint=repr(("course-crop-v1",str(path.resolve()),path.stat().st_mtime_ns,
                          tuple(map(float,q)),r,self.image_size,self.num_frames))
                cached=Path(crop_cache)/(hashlib.sha256(crop_fingerprint.encode()).hexdigest()+".pt")
                if cached.is_file():
                    frames,valid=torch.load(cached,map_location="cpu",weights_only=True,mmap=True)
                else:
                    frames,valid=read_crop(path,q,r,self.image_size,self.num_frames)
                    atomic_save((frames,valid),cached)
            else:
                frames, valid = read_crop(path, q, r, self.image_size, self.num_frames)
            xy = geo_to_xy(lat,lon,*q)
            target = np.floor((np.array([xy[0],-xy[1]])/r+1)*n/2).astype('int64')
            inside = bool(np.all((target >= 0) & (target < n)))
        location_key = "no-guess" if q is None else ",".join(float(v).hex() for v in q)
        stat = path.stat()
        provenance = {}
        if os.environ.get("PCLF_FEATURE_CACHE"):
            from modules.feature_cache import tensor_digest
            provenance["source_frame_hash"] = tensor_digest(frames)
        return dict(**provenance,frames=frames,valid=valid,target=torch.tensor(target,dtype=torch.long),
                    inside=torch.tensor(inside),has_guess=q is not None,
                    guess_latlon=torch.tensor(q if q is not None else [np.nan,np.nan],dtype=torch.float64),
                    ref_latlon=torch.tensor([lat,lon],dtype=torch.float64),truth_km=torch.as_tensor(xy,dtype=torch.float32),
                    dt_minutes=float(60*self.interval_hours),storm=storm,key=key,
                    cache_key=f"{key}/{path}/{stat.st_mtime_ns}/{stat.st_size}/{location_key}")

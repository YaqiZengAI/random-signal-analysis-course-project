from collections import defaultdict
from fractions import Fraction
import math

import numpy as np
import torch

from modules.dataset import stable_seed
from modules.geometry import EARTH_KM, geo_to_xy, physical_grid, xy_to_geo

LEVELS = (.5, .8, .9, .95)


def observation(logits, sample, radius, thresholds=None, es_draws=256):

    key, storm = sample["key"], sample["storm"]
    has_guess, inside = bool(sample["has_guess"]), bool(sample["inside"])
    row = dict(key=key, storm=storm, has_guess=has_guess, inside=inside,
               error_km=None, prior_error_km=None, nll=None, energy_score_km=None)
    truth = sample["ref_latlon"].tolist()
    row.update(ref_lat=float(truth[0]),ref_lon=float(truth[1]))
    if not has_guess:
        return row
    q = sample["guess_latlon"].tolist()
    row.update(guess_lat=float(q[0]),guess_lon=float(q[1]))
    row["prior_error_km"] = float(np.linalg.norm(geo_to_xy(*truth,*q)))
    n = logits.shape[-1]
    xy = physical_grid(n,radius).numpy()
    logp = logits.detach().float().flatten().log_softmax(0).cpu().numpy()
    mode = np.unravel_index(logp.argmax(),(n,n))
    gx, gy = xy[mode]
    lat,lon = xy_to_geo(gx,gy,*q)
    row.update(pred_lat=float(lat),pred_lon=float(lon),
               error_km=float(np.linalg.norm(geo_to_xy(*truth,lat,lon))))
    if inside:
        ix,iy = sample["target"].tolist()
        row["nll"] = -float(logp[iy*n+ix])
        if es_draws:
            rng = np.random.default_rng(stable_seed(key))
            p = np.exp(logp.astype(np.float64))
            draw = rng.choice(n*n,size=2*es_draws,p=p/p.sum())
            a,b = np.split(xy.reshape(-1,2)[draw],2)
            ref = sample["truth_km"].numpy()
            row["energy_score_km"] = float(np.linalg.norm(a-ref,axis=1).mean()
                                           - .5*np.linalg.norm(a-b,axis=1).mean())
    if thresholds:

        cell_areas = np.sinc(np.linalg.norm(xy,axis=-1)/(np.pi*EARTH_KM))*(2*radius/n)**2
        for label,cutoff in thresholds.items():
            region = -logp.reshape(n,n) <= cutoff
            row["hit_"+label] = inside and row["nll"] <= cutoff
            row["area_km2_"+label] = float(cell_areas[region].sum())
    return row


def fit_thresholds(rows):

    groups = defaultdict(list)
    for r in rows:
        if r["nll"] is not None:
            groups[r["storm"]].append(r["nll"])
    if not groups:
        raise ValueError("Calibration requires at least one in-window reference")

    mass = defaultdict(Fraction)
    for scores in groups.values():
        weight = Fraction(1, len(scores) * len(groups))
        for value in scores:
            mass[value] += weight
    limits = {}
    cumulative = Fraction()
    for value in sorted(mass):
        cumulative += mass[value]
        for level in LEVELS:
            if str(level) not in limits and cumulative >= Fraction(str(level)):
                limits[str(level)] = value
    return dict(thresholds=limits,storms=len(groups),used_scores=sum(map(len, groups.values())),all_targets=len(rows),
                method="equal_storm_weighted_empirical_quantile",levels=list(LEVELS))


def summarize(rows, thresholds, failure_km=100.):
    if not rows:
        raise ValueError("Empty evaluation set")
    valid = [r for r in rows if r["error_km"] is not None]
    dist = np.array([r["error_km"] for r in valid])
    groups = defaultdict(list)
    for r in valid:
        groups[r["storm"]].append(r["error_km"])
    def mean(values):
        return float(np.mean(values)) if len(values) else None
    summary = dict(targets=len(rows),storms=len({r["storm"] for r in rows}),with_guess=len(valid),
                   missing_guess=len(rows)-len(valid),outside_window=sum(r["has_guess"] and not r["inside"] for r in rows),
                   mean_km=mean(dist), median_km=float(np.median(dist)) if len(dist) else None,
                   p90_km=float(np.quantile(dist,.9)) if len(dist) else None,
                   storm_macro_km=mean([np.mean(v) for v in groups.values()]),
                   prior_mean_km=mean([r["prior_error_km"] for r in valid]),
                   failure_threshold_km=failure_km,
                   failure_rate=(len(rows)-len(valid)+int((dist>failure_km).sum()))/len(rows),
                   conditional_nll=mean([r["nll"] for r in valid if r["nll"] is not None]),
                   conditional_energy_score_km=mean([r["energy_score_km"] for r in valid if r["energy_score_km"] is not None]))
    summary["regions"] = {k:dict(coverage_all=sum(bool(r.get("hit_"+k)) for r in rows)/len(rows),
                                mean_area_km2_given_guess=mean([r["area_km2_"+k] for r in valid]))
                          for k in thresholds}
    storms = sorted({r["storm"] for r in rows})
    for label in thresholds:
        areas=[r["area_km2_"+label] for r in valid]
        summary["regions"][label]["median_area_km2_given_guess"]=float(np.median(areas)) if areas else None
        coverages = [mean([bool(r.get("hit_"+label)) for r in rows if r["storm"] == s]) for s in storms]
        summary["regions"][label]["coverage_storm_macro_all"] = mean(coverages)
    if "0.9" in thresholds:
        ordered = sorted(valid,key=lambda r:r["area_km2_0.9"])
        summary["risk_retention_mean_km"] = {str(q):mean([r["error_km"] for r in ordered[:math.ceil(q*len(ordered))]])
                                             for q in (.25,.5,.75,1.)}
    return summary

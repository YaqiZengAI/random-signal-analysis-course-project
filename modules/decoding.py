import numpy as np
import torch

from modules.geometry import geo_to_xy, xy_to_geo


DECODERS = ("map", "spatial_median_t1", "spatial_median_t0.5")
TEMPERATURES = {"spatial_median_t1": 1., "spatial_median_t0.5": .5}


@torch.no_grad()
def decode_points(logits, grid_km, decoder):

    if logits.ndim != 3 or grid_km.shape != (*logits.shape[1:], 2):
        raise ValueError("Expected [B,H,W] logits and a shared [H,W,2] grid")
    mass_logits = logits.flatten(1)
    grid = grid_km.reshape(-1,2).to(logits.device)
    peaks = mass_logits.argmax(1)
    if decoder == "map":
        return grid[peaks]
    if decoder not in TEMPERATURES:
        raise ValueError(f"Unknown point decoder: {decoder}")
    probability = (mass_logits.double()/TEMPERATURES[decoder]).softmax(1)
    if not torch.isfinite(probability).all():
        raise ValueError("Invalid probability grid for spatial median")
    xy = grid.double()
    p = probability[...,None]


    center = (p*xy).sum(1)
    peak_xy = xy[peaks]
    delta = xy[None] - peak_xy[:,None]
    dist = delta.norm(dim=-1,keepdim=True)
    direction = torch.where(dist>0, delta/dist.clamp_min(1e-12), 0.)
    peak_balance = (p*direction).sum(1).norm(dim=-1)
    at_peak = peak_balance <= probability.gather(1,peaks[:,None])[:,0]
    center = torch.where(at_peak[:,None], peak_xy, center)
    done = at_peak
    for _ in range(128):
        if done.all():
            break
        delta = xy[None] - center[:,None]
        dist = delta.norm(dim=-1,keepdim=True)
        is_atom = dist <= 1e-10
        weights = torch.where(is_atom, 0., p/dist.clamp_min(1e-12))
        residual = (weights*delta).sum(1)
        coincident_mass = torch.where(is_atom, p, 0.).sum(1)
        norm = residual.norm(dim=-1,keepdim=True)
        fraction = (1.-coincident_mass/norm.clamp_min(1e-30)).clamp_min(0.)
        step = fraction*residual/weights.sum(1).clamp_min(1e-30)
        center = torch.where(done[:,None], center, center + step)
        done = done | (step.norm(dim=-1) <= .001)
    return center


def use_decoded_point(row, point, guess, reference):

    lat, lon = xy_to_geo(*point.tolist(), *guess.tolist())
    row.update(pred_lat=float(lat), pred_lon=float(lon),
               error_km=float(np.linalg.norm(geo_to_xy(*reference.tolist(), lat, lon))))

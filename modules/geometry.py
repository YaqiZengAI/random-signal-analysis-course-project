import numpy as np
import torch


EARTH_KM = 6371.0088


def geo_to_xy(lat, lon, qlat, qlon):
    a, b, d = np.deg2rad(lat), np.deg2rad(qlat), np.deg2rad(np.asarray(lon) - qlon)
    x = np.cos(a) * np.sin(d)
    y = np.cos(b) * np.sin(a) - np.sin(b) * np.cos(a) * np.cos(d)
    cos_c = np.sin(b) * np.sin(a) + np.cos(b) * np.cos(a) * np.cos(d)
    sin_c = np.hypot(x, y)
    k = np.where(sin_c > 1e-12, np.arctan2(sin_c, cos_c) / np.maximum(sin_c, 1e-15), 1.)
    return np.stack((EARTH_KM * k * x, EARTH_KM * k * y), axis=-1)


def xy_to_geo(x, y, qlat, qlon):
    q = np.deg2rad(qlat)
    r = np.hypot(x, y)
    c = r / EARTH_KM
    sinc = np.sinc(c / np.pi) / EARTH_KM
    lat = np.arcsin(np.clip(np.cos(c) * np.sin(q) + y * sinc * np.cos(q), -1., 1.))
    delta = np.arctan2(x * sinc, np.cos(q) * np.cos(c) - y * np.sin(q) * sinc)
    return np.rad2deg(lat), (qlon + np.rad2deg(delta) + 180.) % 360. - 180.


def physical_grid(size, radius_km, device=None):
    axis = ((torch.arange(size, device=device, dtype=torch.float32) + .5) / size * 2 - 1) * radius_km
    y, x = torch.meshgrid(-axis, axis, indexing="ij")
    return torch.stack((x, y), dim=-1)

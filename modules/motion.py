import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


def _grid(like):
    h, w = like.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=like.device, dtype=like.dtype),
                          torch.arange(w, device=like.device, dtype=like.dtype), indexing="ij")
    return torch.stack((x, y))[None]


def sample_at(image, xy):

    h, w = image.shape[-2:]
    sx, sy = xy.unbind(1)
    unit = torch.stack((2 * sx / max(1, w - 1) - 1, 2 * sy / max(1, h - 1) - 1), -1)
    return F.grid_sample(image, unit, mode="bilinear", padding_mode="zeros", align_corners=True)


def _valid_at(mask, xy):
    h, w = mask.shape[-2:]
    x, y = xy.split(1, dim=1)
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    return inside & (sample_at(mask.to(xy.dtype), xy) >= 1 - 1e-5)


class MotionFrontend(nn.Module):


    def __init__(self, channels=48, iterations=5, radius=2):
        super().__init__()
        if min(channels, iterations, radius) <= 0:
            raise ValueError("channels, iterations and radius must be positive")
        self.config = dict(backend="compact", channels=channels, iterations=iterations, radius=radius)
        self.iterations, self.radius = iterations, radius
        self.encoder = nn.Sequential(nn.Conv2d(1, channels, 5, 2, 2), nn.SiLU(),
                                     nn.Conv2d(channels, channels, 3, 2, 1), nn.SiLU(),
                                     nn.Conv2d(channels, channels, 3, padding=1))
        n_inputs = 2 * channels + (2 * radius + 1) ** 2 + 2
        self.gates = nn.Conv2d(n_inputs, 2 * channels, 3, padding=1)
        self.candidate = nn.Conv2d(n_inputs, channels, 3, padding=1)
        self.delta = nn.Sequential(nn.Conv2d(2 * channels + 1, channels, 3, padding=1),
                                   nn.SiLU(), nn.Conv2d(channels, 2, 3, padding=1))
        self.uncertainty_head = nn.Sequential(nn.Conv2d(channels, channels // 2 or 1, 3, padding=1),
                                              nn.SiLU(), nn.Conv2d(channels // 2 or 1, 1, 3, padding=1))
        nn.init.normal_(self.delta[-1].weight, std=0.001)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, current, previous):
        feat, earlier = self.encoder(torch.cat((current, previous))).chunk(2)
        normalized = F.normalize(feat, dim=1)
        earlier = F.normalize(earlier, dim=1)
        grid = _grid(feat)
        hidden = feat.tanh()
        flow = feat.new_zeros(feat.shape[0], 2, *feat.shape[-2:])

        for _ in range(self.iterations):
            xy = grid + flow
            costs = []
            for j in range(-self.radius, self.radius + 1):
                for i in range(-self.radius, self.radius + 1):
                    offset = feat.new_tensor((i, j)).view(1, 2, 1, 1)
                    costs.append((normalized * sample_at(earlier, xy + offset)).sum(1, keepdim=True))
            obs = torch.cat([feat, flow, *costs], dim=1)
            reset, update = self.gates(torch.cat((hidden, obs), 1)).sigmoid().chunk(2, dim=1)
            proposed = self.candidate(torch.cat((reset * hidden, obs), 1)).tanh()
            hidden = (1 - update) * hidden + update * proposed
            alpha = self.uncertainty_head(hidden.detach()).clamp(-12, 18)
            scale = alpha.detach()
            flow = flow + self.delta(torch.cat((hidden, hidden * torch.sigmoid(-scale), scale), 1))

        dense_xy = (_grid(current) / 4).expand(current.shape[0], -1, -1, -1)
        dense_xy = torch.stack((dense_xy[:, 0].clamp(max=flow.shape[-1]-1),
                                dense_xy[:, 1].clamp(max=flow.shape[-2]-1)), dim=1)
        return 4 * sample_at(flow, dense_xy), sample_at(alpha, dense_xy)


def _frames(frames, valid):
    if frames.ndim == 4:
        frames = frames.unsqueeze(2)
    if frames.ndim != 5 or frames.shape[1:3] != (4, 1) or not frames.is_floating_point():
        raise ValueError("expected four float grayscale frames in chronological order [B,4,1,H,W]")
    finite = torch.isfinite(frames)
    if valid is None:
        mask = finite
    else:
        if valid.ndim == 4:
            valid = valid.unsqueeze(2)
        if valid.shape != frames.shape:
            raise ValueError("valid mask shape must match frames")
        mask = valid.bool() & finite
    return torch.where(mask, frames, 0.), mask


def _transform_matrix(frames, pixel_to_km):
    b = frames.shape[0]
    s = torch.as_tensor(pixel_to_km, device=frames.device, dtype=frames.dtype)
    if s.numel() == 1 or s.shape == (b,):
        scale = s.reshape(-1).expand(b)
        if not (scale > 0).all():
            raise ValueError("pixel size must be positive")
        s = torch.diag_embed(torch.stack((scale, -scale), -1))
    if s.shape == (2, 2):
        s = s.expand(b, -1, -1)
    if s.shape != (b, 2, 2) or not torch.isfinite(s).all() or (torch.linalg.det(s) == 0).any():
        raise ValueError("pixel_to_km must be finite and invertible")
    return s


def motion_observations(model, frames, valid, dt_minutes, pixel_to_km, stride=1,
                        gamma_v=1., eps_w=.02, latest_only=False):


    frames, mask = _frames(frames, valid)
    b = frames.shape[0]
    if not isinstance(stride, int) or stride < 1 or gamma_v <= 0 or not 0 < eps_w <= 1:
        raise ValueError("invalid stride, gamma_v or eps_w")
    dt = torch.as_tensor(dt_minutes, device=frames.device, dtype=frames.dtype)
    if dt.ndim == 0:
        dt = dt.expand(b, 3)
    elif dt.shape == (b,):
        dt = dt[:, None].expand(-1, 3)
    elif dt.shape == (3,):
        dt = dt[None].expand(b, -1)
    if dt.shape != (b, 3) or not torch.isfinite(dt).all() or not (dt > 0).all():
        raise ValueError("dt_minutes must be a positive scalar, [B], or [B,3]")
    s = _transform_matrix(frames, pixel_to_km)
    base_cov = s @ s.transpose(-1, -2)
    xy = _grid(frames[:, -1]).expand(b, -1, -1, -1)[:, :, ::stride, ::stride]
    alive = mask[:, -1, :, ::stride, ::stride]
    series = []
    for t in (range(3, 2, -1) if latest_only else range(3, 0, -1)):
        flow, alpha = model(frames[:, t], frames[:, t-1])
        step = sample_at(flow, xy)

        variance = sample_at(alpha.clamp(-24, 24).exp(), xy).clamp_min(1e-12)[:, 0]
        alive = alive & _valid_at(mask[:, t], xy)
        xy = xy + step
        alive = alive & _valid_at(mask[:, t-1], xy)
        delta = dt[:, t-1, None, None]
        velocity = -torch.einsum("bij,bjhw->bhwi", s, step) / delta[..., None]
        cov = (gamma_v**2 * variance / delta.square())[..., None, None] * base_cov[:, None, None]
        a = variance.log()
        w = alive[:, 0] * (eps_w + (1 - eps_w) * torch.sigmoid(-a))
        series.append(dict(velocity=velocity, flow=step.permute(0, 2, 3, 1),
                           covariance=cov, weight=w, valid=alive[:, 0], log_variance=a))
    return {k: torch.stack([v[k] for v in reversed(series)], 1) for k in series[0]}


def _masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


def _edge_smooth(flow, image, valid):
    errors = []
    for d in (-1, -2):
        a, b = [slice(None)] * 4, [slice(None)] * 4
        a[d], b[d] = slice(1, None), slice(None, -1)
        a, b = tuple(a), tuple(b)
        edge = (-10 * (image[a] - image[b]).abs()).exp()
        errors.append(_masked_mean((flow[a] - flow[b]).abs().mean(1, keepdim=True) * edge,
                                   valid[a] & valid[b]))
    return sum(errors) / 2


def adaptation_loss(model, frames, valid=None, smooth_weight=.05, consistency_weight=.2,
                    uncertainty_weight=1., flip=None, appearance=True):


    frames, mask = _frames(frames, valid)
    b, _, _, h, w = frames.shape
    n = 3 * b
    curr, prev = (f.reshape(n, 1, h, w) for f in (frames[:, 1:], frames[:, :-1]))
    cm, pm = (f.reshape(n, 1, h, w) for f in (mask[:, 1:], mask[:, :-1]))
    flow, _ = model(curr, prev)
    xy = _grid(curr) + flow
    ok = cm & _valid_at(pm, xy)
    photo = _masked_mean(((curr - sample_at(prev, xy)).square() + 1e-6).sqrt(), ok)
    smooth = _edge_smooth(flow, curr, ok)
    if flip is None:
        flip = tuple(torch.rand(2).lt(.5).tolist())
    dims = [d for yes, d in zip(flip, (-1, -2)) if yes]
    def reflect(x):
        return x.flip(dims) if dims else x
    target = reflect(flow.detach()) * flow.new_tensor(
        [-1 if flip[0] else 1, -1 if flip[1] else 1]).view(1, 2, 1, 1)
    aug_c, aug_p = reflect(curr), reflect(prev)
    if appearance:
        gain = torch.empty_like(curr[:, :, :1, :1]).uniform_(.75, 1.25)
        offset = torch.empty_like(gain).uniform_(-.1, .1)
        aug_c, aug_p = ((x * gain + offset).clamp(0, 1) for x in (aug_c, aug_p))
    pred, alpha = model(aug_c, aug_p)
    support = reflect(ok) & _valid_at(reflect(pm), _grid(curr) + pred)
    distance = (pred - target).abs().sum(1, keepdim=True)
    consistency = _masked_mean(distance, support)
    alpha = alpha.clamp(-12, 18)
    nll = math.sqrt(2.) * torch.exp(-alpha / 2) * distance.detach() + alpha + math.log(2.)
    uncertainty = _masked_mean(nll, support)
    loss = photo + smooth_weight * smooth + consistency_weight * consistency + uncertainty_weight * uncertainty
    return dict(loss=loss, photo=photo, smooth=smooth, consistency=consistency,
                uncertainty=uncertainty, valid_fraction=support.float().mean())


U2FLOW_REVISION = "152bb38d90621c34902943763c00a77ecef8725f"
_UPSTREAM = {
    "src": ("https://codeload.github.com/sunzunyi/U2FLOW/zip/" + U2FLOW_REVISION,
            "501240139093eeda295446e2388eadeb60df10ce151b61ca77049db53372e7c0"),
    "sintel": ("1IvkXlUfI4AzIp2_iteZBRRokhNQouAah",
               "b3dd6d382fdcfb079716fd89a4033a16540a5f59dcd4e3550ff6bc4b7a68f752"),
    "kitti": ("1P1LRHwP232hqkHqB29wNwtAeVl0iWvFy",
              "f767ecbfcedfcb03e346546598749d98058be178829cc5662342b2bbb21838ad"),
}


def _official_file(cache, name):
    import hashlib
    import os
    import shutil
    import tempfile
    from urllib.request import Request, urlopen
    url, digest = _UPSTREAM[name]
    if name == "src":
        target = cache / ("U2FLOW-" + U2FLOW_REVISION + ".zip")
    else:
        target = cache / (name + ".pth")
        url = "https://drive.usercontent.google.com/download?export=download&confirm=t&id=" + url
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
        return target
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with urlopen(Request(url, headers={"User-Agent": "pclf-motion/1.0"}), timeout=90) as resp:
            with tmp_path.open("wb") as handle:
                shutil.copyfileobj(resp, handle)
        if hashlib.sha256(tmp_path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected content for official {name} asset. Check the URL: {url}")
        os.replace(tmp_path, target)
    finally:
        tmp_path.unlink(missing_ok=True)
    return target


def _official_source(cache):
    import os
    import tempfile
    import zipfile
    root = cache / ("U2FLOW-" + U2FLOW_REVISION)
    if root.is_dir():
        return root
    archive = _official_file(cache, "src")
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        with zipfile.ZipFile(archive) as zf:

            for entry in zf.infolist():
                if entry.filename.startswith(root.name + "/core/"):
                    zf.extract(entry, temp)
        try:
            os.rename(Path(temp) / root.name, root)
        except OSError:
            if not root.is_dir():
                raise
    return root


class _RaftArgs(SimpleNamespace):
    def __contains__(self, key):
        return hasattr(self, key)


class OfficialMotionFrontend(nn.Module):


    def __init__(self, weights="sintel", iterations=12, repo=None, cache=None, initialize=True):
        super().__init__()
        import importlib
        import sys
        if iterations < 1:
            raise ValueError("iterations must be positive")
        cache = Path(cache or (Path(torch.hub.get_dir()) / "pclf-u2flow"))
        root = Path(repo).resolve() if repo else _official_source(cache).resolve()
        if not (root / "core/Networks/raft_2f_u.py").is_file():
            raise ValueError(f"Missing upstream U2FLOW source in {root}")
        for name in ("core", "utils"):
            loaded = sys.modules.get(name)
            if loaded and not any(str(root) in str(p) for p in getattr(loaded, "__path__", [])):
                raise ImportError(f"Upstream U2FLOW requires its own '{name}' package; start a fresh process")

        for directory in (str(root / "core"), str(root)):
            if directory not in sys.path:
                sys.path.insert(0, directory)
        upstream = importlib.import_module("core.Networks.raft_2f_u")
        self.net = upstream.RAFT(_RaftArgs(iters=iterations, mixed_precision=False))
        self._corr_type = upstream.CorrBlock
        self.iterations = iterations
        self.config = dict(backend="official", weights=str(weights), iterations=iterations)
        if initialize:
            path = _official_file(cache, weights) if weights in ("sintel", "kitti") else Path(weights)
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)

    def forward(self, current, previous):
        h, w = current.shape[-2:]

        ph, pw = max(128, math.ceil(h/8)*8) - h, max(128, math.ceil(w/8)*8) - w
        padding = (pw//2, pw-pw//2, ph//2, ph-ph//2)
        pair = [F.pad(a.expand(-1, 3, -1, -1), padding, mode="replicate").contiguous()
                for a in (current, previous)]
        f0, f1 = self.net.fnet(pair, frames=2)
        corr = self._corr_type(f0.float(), f1.float(), radius=self.net.args.corr_radius)
        hidden, context = self.net.cnet(pair[0]).split([128, 128], dim=1)
        hidden, context = hidden.tanh(), context.relu()
        grid = _grid(f0.float()).expand(f0.shape[0], -1, -1, -1)
        coords = grid
        for _ in range(self.iterations):
            coords = coords.detach()
            hidden, mask, delta, _ = self.net.update_block(hidden, context, corr(coords), coords - grid)
            coords = coords + delta
        flow = self.net.upsample_flow(coords-grid, mask)
        alpha = self.net.update_block.uncertainty_head(hidden.detach())
        alpha = self.net.upsample_flow(alpha, mask.detach(), scale_factor=1)
        crop = (..., slice(ph//2, ph//2+h), slice(pw//2, pw//2+w))
        return flow[crop], alpha[crop]


def load_motion_checkpoint(path, device="cpu", repo=None, cache=None):

    payload = torch.load(path, map_location="cpu", weights_only=True)
    cfg = dict(payload["motion_config"])
    backend = cfg.pop("backend")
    if backend == "official":
        model = OfficialMotionFrontend(**cfg, repo=repo, cache=cache, initialize=False)
    elif backend == "compact":
        model = MotionFrontend(**cfg)
    else:
        raise ValueError(f"Unknown motion backend: {backend}")
    model.load_state_dict(payload["motion_state"], strict=True)
    model.bounded_upstream=bool(payload.get("max_train_batches") or payload.get("max_val_batches") or
                                backend=="compact")
    return model.to(device).eval()

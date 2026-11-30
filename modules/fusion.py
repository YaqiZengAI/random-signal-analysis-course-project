from __future__ import annotations

from typing import Any, Mapping

import numpy as np

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError:
    torch = nn = F = None


def directional_precision_numpy(cache: Mapping[str, Any], gamma_v: float = 1.,
                                sigma0_km: float = 5., tau_g: float = 0.1,
                                gate: Any = 1.) -> np.ndarray:

    if gamma_v <= 0 or sigma0_km <= 0 or tau_g <= 0:
        raise ValueError("gamma_v, sigma0_km and tau_g must be positive")
    u = np.asarray(cache["eigenvectors"])
    lam = np.maximum(np.asarray(cache["eigenvalues"]), 0.)
    cov = np.asarray(cache["covariance"])
    active = np.asarray(cache["active"], dtype=bool)
    valid = np.asarray(cache["propagation_valid"], dtype=bool).copy()
    if "mode_valid" in cache:
        valid &= np.asarray(cache["mode_valid"], dtype=bool)
    variance = np.maximum(np.einsum("...aj,...ab,...bj->...j", u, cov, u), 0.)
    quality = np.broadcast_to(np.asarray(gate), lam.shape[:-1])
    if not np.isfinite(quality).all() or ((quality < 0) | (quality > 1)).any():
        raise ValueError("gate must lie in [0,1]")
    precision = np.where(active & valid[..., None],
        quality[..., None]*lam/(lam+tau_g)/(gamma_v**2*variance+sigma0_km**2), 0.)
    return np.einsum("...aj,...j,...bj->...ab", u, precision, u)


def fuse_numpy(app_logits: Any, xy_grid_km: Any, cache: Mapping[str, Any], *,
               gamma_v: float = 1., sigma0_km: float = 5., tau_g: float = 0.1,
               kappa: float = 1., gate: Any = 1., epsilon: float = 1e-12):

    if kappa < 0 or epsilon <= 0:
        raise ValueError("kappa>=0 and epsilon>0 required")
    logits, xy = np.asarray(app_logits), np.asarray(xy_grid_km)
    if xy.shape != logits.shape+(2,):
        raise ValueError("xy grid must match logits")
    q = directional_precision_numpy(cache, gamma_v, sigma0_km, tau_g, gate)
    centers = np.asarray(cache["centers"])
    pi = np.asarray(cache["mixture_weights"])
    if centers.ndim != 2 or q.ndim != 3:
        raise ValueError("fuse_numpy expects an unbatched inversion cache")
    if not np.isfinite(pi).all() or (pi < 0).any() or pi.sum() <= 0:
        raise ValueError("invalid candidate mixture weights")
    pi = pi/pi.sum()
    delta = xy.reshape(-1, 1, 2)-centers[None]
    local = -0.5*np.einsum("nka,kab,nkb->nk", delta, q, delta)
    logpi = np.full_like(pi, -np.inf, dtype=float)
    np.log(pi, out=logpi, where=pi > 0)
    terms = local+logpi
    mx = terms.max(-1)
    logmot = np.logaddexp(np.log(epsilon), mx+np.log(np.exp(terms-mx[:, None]).sum(-1)))

    fused = logits.copy() if not np.any(q) else logits+kappa*logmot.reshape(logits.shape)
    peak = np.max(fused)
    logprob = fused-peak-np.log(np.exp(fused-peak).sum())
    index = int(np.argmax(logprob))
    return dict(logits=fused, log_prob=logprob, prob=np.exp(logprob),
                center_km=xy.reshape(-1, 2)[index], precision=q, Q=q,
                motion_log_potential=logmot.reshape(logits.shape))


if nn is not None:
    class DirectionalFusion(nn.Module):


        def __init__(self, gamma_v: float = 1., sigma0_km: float = 5.,
                     tau_g: float = 0.1, kappa: float = 1., gate_hidden: int = 8,
                     fit_velocity_scale: float = 0.1, epsilon: float = 1e-12,
                     scale_estimator: str = "implicit", information_threshold: float = 1e-4):
            super().__init__()
            if min(gamma_v, sigma0_km, tau_g, kappa, fit_velocity_scale, epsilon) <= 0:
                raise ValueError("initial positive scales and kappa required")
            inverse_softplus = lambda x: float(x+np.log(-np.expm1(-x)))
            self.raw_gamma_v = nn.Parameter(torch.tensor(inverse_softplus(gamma_v)))
            self.raw_sigma0_km = nn.Parameter(torch.tensor(inverse_softplus(sigma0_km)))
            self.raw_tau_g = nn.Parameter(torch.tensor(inverse_softplus(tau_g)))
            self.raw_kappa = nn.Parameter(torch.tensor(inverse_softplus(kappa)))
            self.gate_network = nn.Sequential(nn.Linear(4, gate_hidden), nn.Tanh(),
                                               nn.Linear(gate_hidden, 1))
            nn.init.normal_(self.gate_network[-1].weight, std=0.05)
            nn.init.zeros_(self.gate_network[-1].bias)
            self.fit_velocity_scale = fit_velocity_scale
            self.epsilon = epsilon
            self.scale_estimator = scale_estimator
            self.information_threshold = information_threshold
            if scale_estimator == "learned":
                self.covariance_head = nn.Sequential(nn.Linear(4,gate_hidden),nn.Tanh(),nn.Linear(gate_hidden,3))
            elif scale_estimator not in ("implicit","curvature","unit","none"):
                raise ValueError("unknown scale estimator")

        @property
        def gamma_v(self):
            return F.softplus(self.raw_gamma_v)+1e-8

        @property
        def sigma0_km(self):
            return F.softplus(self.raw_sigma0_km)+1e-8

        @property
        def tau_g(self):
            return F.softplus(self.raw_tau_g)+1e-8

        @property
        def kappa(self):
            return F.softplus(self.raw_kappa)

        def forward(self, app_logits, xy_grid_km, cache: Mapping[str, Any], isotropic=False,
                    strategy="directional"):


            with torch.autocast(device_type=app_logits.device.type, enabled=False):
                return self._forward_stable(app_logits, xy_grid_km, cache, isotropic, strategy)

        def _forward_stable(self, app_logits, xy_grid_km, cache: Mapping[str, Any], isotropic, strategy):
            if app_logits.ndim < 2:
                raise ValueError("morphology logits need a batch and spatial axis")
            work_dtype = torch.float64 if app_logits.dtype == torch.float64 else torch.float32
            app_logits = app_logits.to(dtype=work_dtype)
            def tensor(key, dtype=None):
                return torch.as_tensor(cache[key], device=app_logits.device,
                                       dtype=dtype or work_dtype).detach()
            batch, spatial = app_logits.shape[0], app_logits.shape[1:]
            xy = torch.as_tensor(xy_grid_km, device=app_logits.device, dtype=app_logits.dtype)
            if xy.shape == spatial+(2,):
                xy = xy.unsqueeze(0).expand((batch,)+spatial+(2,))
            if xy.shape != app_logits.shape+(2,):
                raise ValueError("xy grid does not match morphology logits")
            centers, u = tensor("centers"), tensor("eigenvectors")
            lam, cov = tensor("eigenvalues").clamp_min(0), tensor("covariance")
            active = tensor("active", torch.bool)
            valid = tensor("propagation_valid", torch.bool)
            if "mode_valid" in cache:
                valid = valid & tensor("mode_valid", torch.bool)
            mode_valid = tensor("mode_valid",torch.bool) if "mode_valid" in cache else torch.ones_like(valid)
            local_valid = mode_valid.clone()
            if "on_boundary" in cache:
                local_valid = local_valid & ~tensor("on_boundary",torch.bool)
            if "stationary" in cache:
                local_valid = local_valid & tensor("stationary",torch.bool)
            diagnostics = tensor("fit_diagnostics")
            features = torch.stack((torch.log1p(diagnostics[..., 0].clamp_min(0)/self.fit_velocity_scale),
                                    diagnostics[..., 1], diagnostics[..., 2], diagnostics[..., 3]), -1)
            gate_dtype = next(self.gate_network.parameters()).dtype
            if strategy == "reliability_scalar":
                features=features.clone(); features[...,2]=0.
            gate = torch.sigmoid(self.gate_network(features.to(gate_dtype)).squeeze(-1)).to(work_dtype)
            if strategy == "raw_curvature":
                u,lam=tensor("raw_eigenvectors"),tensor("raw_eigenvalues").clamp_min(0)
                active=lam>self.information_threshold
                valid=local_valid
            if self.scale_estimator == "curvature":
                cov=tensor("curvature_covariance"); valid=local_valid
            elif self.scale_estimator == "unit":
                cov=torch.eye(2,device=cov.device,dtype=cov.dtype).expand_as(cov)*100.
                valid=local_valid
            elif self.scale_estimator == "learned":
                head=self.covariance_head(features.to(next(self.covariance_head.parameters()).dtype)).to(work_dtype)
                l=torch.zeros_like(cov)
                l[...,0,0]=10*(F.softplus(head[...,0])+1e-4)
                l[...,1,0]=10*head[...,1]
                l[...,1,1]=10*(F.softplus(head[...,2])+1e-4)
                cov=l@l.transpose(-1,-2); valid=local_valid
            elif self.scale_estimator == "none":
                cov=torch.zeros_like(cov); valid=local_valid
            var = torch.einsum("nkae,nkab,nkbe->nke", u, cov, u).clamp_min(0)

            nu = gate[..., None]*lam/(lam+self.tau_g)/(self.gamma_v.square()*var+self.sigma0_km.square())
            nu = torch.where(active & valid[..., None], nu, torch.zeros_like(nu))
            if strategy == "raw_curvature":
                nu=gate[...,None]*lam/(lam+self.tau_g)/self.sigma0_km.square()
                nu=torch.where(active & local_valid[...,None],nu,torch.zeros_like(nu))
            elif strategy in ("uniform_fixed","reliability_scalar","information_scalar"):
                if strategy == "uniform_fixed":
                    scalar=torch.ones_like(gate)/25.**2
                elif strategy == "reliability_scalar":
                    scalar=gate/self.sigma0_km.square()
                else:
                    strength=lam.sum(-1)
                    scalar=gate*strength/(strength+self.tau_g)/self.sigma0_km.square()
                scalar=torch.where(mode_valid,scalar,torch.zeros_like(scalar))
                nu=scalar[...,None].expand_as(nu)
            elif strategy != "directional":
                raise ValueError("unknown directional fusion strategy")
            if isotropic:

                nu = nu.mean(dim=-1, keepdim=True).expand_as(nu)
            q = torch.einsum("nkae,nke,nkbe->nkab", u, nu, u)
            flat = xy.reshape(batch, -1, 2)
            delta = flat[:, :, None, :]-centers[:, None, :, :]
            local = -0.5*torch.einsum("tnka,tkab,tnkb->tnk", delta, q, delta)
            pi = tensor("mixture_weights")
            if centers.shape[:2] != pi.shape or centers.shape[0] != batch:
                raise ValueError("cache batch/candidate dimensions disagree")
            if (pi < 0).any() or not torch.isfinite(pi).all() or (pi.sum(-1) <= 0).any():
                raise ValueError("invalid candidate mixture weights")
            pi = pi/pi.sum(-1, keepdim=True)
            logpi = torch.where(pi > 0, torch.log(pi.clamp_min(torch.finfo(pi.dtype).tiny)),
                                torch.full_like(pi, -torch.inf))
            mix = torch.logsumexp(local+logpi[:, None, :], -1)
            logmot = torch.logaddexp(mix, mix.new_tensor(np.log(self.epsilon)))
            fused = app_logits+self.kappa*logmot.reshape_as(app_logits)
            informed = torch.any(nu > 0, dim=(-2, -1))
            expand = (batch,)+(1,)*len(spatial)
            fused = torch.where(informed.reshape(expand), fused, app_logits)
            logprob = F.log_softmax(fused.flatten(1), dim=-1).reshape_as(fused)
            index = torch.argmax(logprob.flatten(1), dim=-1)
            point = flat[torch.arange(batch, device=flat.device), index]
            return dict(logits=fused, log_prob=logprob, prob=logprob.exp(), center_km=point,
                        precision=q, Q=q, directional_precision=nu, gate=gate,
                        motion_log_potential=logmot.reshape_as(app_logits),
                        gamma_v=self.gamma_v, sigma0_km=self.sigma0_km,
                        tau_g=self.tau_g, kappa=self.kappa)
else:
    class DirectionalFusion:
        def __init__(self, *args, **kwargs):
            raise ImportError("DirectionalFusion requires PyTorch; fuse_numpy is available")

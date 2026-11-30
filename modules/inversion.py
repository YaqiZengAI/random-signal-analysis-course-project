from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np


def _numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


@dataclass(frozen=True)
class InversionConfig:
    radius_km: float = 600.0
    coarse_size: int = 17
    n_candidates: int = 4
    rbf_fractions: tuple[float, ...] = (0.15, 0.30, 0.60)
    irls_iterations: int = 5
    final_irls_iterations: int = 60
    refine_iterations: int = 30
    robust_epsilon: float = 0.02
    ridge: float = 1e-4
    energy_temperature: float = 0.05
    information_threshold: float = 1e-4
    svd_rcond: float = 1e-10
    irls_tolerance: float = 1e-10
    stationarity_tolerance: float = 2e-7
    max_hessian_condition: float = 1e12
    min_observations: int = 12
    mode_separation_km: float | None = None
    origin_km: tuple[float, float] = (0.0, 0.0)
    search_center_km: tuple[float, float] = (0.0, 0.0)
    boundary_tolerance_km: float = 1e-3
    representation: str = "radial"
    background: str = "affine"
    polynomial_degree: int = 2
    residual_rank: int = 4
    residual_strength: float = 1.0

    def __post_init__(self):
        if self.radius_km <= 0 or self.coarse_size < 3 or self.n_candidates < 1:
            raise ValueError("radius>0, coarse_size>=3 and n_candidates>=1 required")
        if not self.rbf_fractions or any(x <= 0 for x in self.rbf_fractions):
            raise ValueError("RBF scales must be positive")
        if any(a >= b for a, b in zip(self.rbf_fractions, self.rbf_fractions[1:])):
            raise ValueError("RBF scales must be strictly increasing")
        if self.robust_epsilon <= 0 or self.ridge <= 0 or self.energy_temperature <= 0:
            raise ValueError("epsilon, ridge and energy temperature must be positive")
        if min(self.irls_iterations, self.final_irls_iterations) < 1:
            raise ValueError("IRLS iteration counts must be positive")
        if self.refine_iterations < 0 or self.min_observations < 1:
            raise ValueError("invalid refinement/observation count")
        if self.representation not in ("radial", "linear", "linear_radial", "polynomial", "limited_residual", "free_residual"):
            raise ValueError("unknown motion representation")
        if self.background not in ("affine", "translation", "fixed"):
            raise ValueError("background must be affine, translation or fixed (zero/subtracted)")
        if self.polynomial_degree < 1 or self.residual_rank < 0 or self.residual_strength <= 0:
            raise ValueError("invalid representation capacity")


@dataclass
class MotionInversionResult:
    centers: np.ndarray
    mixture_weights: np.ndarray
    eta: np.ndarray
    energies: np.ndarray
    eigenvectors: np.ndarray
    eigenvalues: np.ndarray
    active: np.ndarray
    covariance: np.ndarray
    information: np.ndarray
    raw_eigenvectors: np.ndarray
    raw_eigenvalues: np.ndarray
    curvature_covariance: np.ndarray
    free_residual_velocity: np.ndarray
    fit_diagnostics: np.ndarray
    propagation_valid: np.ndarray
    mode_valid: np.ndarray
    stationary: np.ndarray
    on_boundary: np.ndarray
    gradient_norm: np.ndarray
    hessian_condition: np.ndarray
    implicit_jacobian: np.ndarray
    retained_indices: np.ndarray
    status: str
    mode_status: tuple[str, ...]
    config: InversionConfig

    def to_dict(self, include_jacobian: bool = False) -> dict[str, Any]:
        result = {key: value for key, value in vars(self).items()
                  if key not in ("config", "implicit_jacobian")}
        if include_jacobian:
            result["implicit_jacobian"] = self.implicit_jacobian
        result["config"] = asdict(self.config)
        return result


class MotionInverter:


    def __init__(self, config: InversionConfig | None = None):
        self.config = config or InversionConfig()
        self.scales = np.asarray(self.config.rbf_fractions) * self.config.radius_km
        if self.config.representation == "linear":
            self.scales = np.array([np.inf])
        elif self.config.representation == "linear_radial":
            self.scales = np.r_[np.inf, self.scales]
        self.polynomial_terms = [(a, degree-a) for degree in range(2, self.config.polynomial_degree+1)
                                  for a in range(degree+1)]
        if self.config.representation == "polynomial":
            self.p = 6+2*len(self.polynomial_terms)
        else:
            self.p = 6 + 2 * len(self.scales)
        self.base_p = self.p
        if self.config.representation == "limited_residual":
            self.p += 2*self.config.residual_rank
        self.column_scale = np.r_[np.ones(2),
                                  np.full(self.p - 2, self.config.radius_km)]
        if self.config.representation == "polynomial":
            self.column_scale[6:] = 1.
        if self.config.representation == "limited_residual":
            self.column_scale[self.base_p:] = 1.
        self.lambda_diagonal = self.config.ridge * self.column_scale**2
        if self.config.representation == "limited_residual":
            self.lambda_diagonal[self.base_p:] /= self.config.residual_strength**2

    def design(self, xy_km: Any, center_km: Any, derivatives: bool = False):


        x, c = _numpy(xy_km), _numpy(center_km)
        if x.ndim != 2 or x.shape[1] != 2 or c.shape != (2,):
            raise ValueError("xy[N,2] and center[2] required")
        n = len(x)
        r = x - c
        dx = x - np.asarray(self.config.origin_km)
        m = np.zeros((n, 2, self.p))
        m[:, 0, 0] = m[:, 1, 1] = 1.0
        m[:, 0, 2:4] = dx
        m[:, 1, 4:6] = dx
        if self.config.background != "affine":
            m[:, :, 2:6] = 0.
        if self.config.background == "fixed":
            m[:, :, :2] = 0.
        if derivatives:
            dm = np.zeros((n, 2, self.p, 2))
            ddm = np.zeros((n, 2, self.p, 2, 2))
        jmat = np.array([[0., -1.], [1., 0.]])
        if self.config.representation == "polynomial":


            rr = r/self.config.radius_km
            for j, (px, py) in enumerate(self.polynomial_terms):
                powers = (px, py)
                def term(order):
                    coefficient = 1.
                    exponents = list(powers)
                    for a in order:
                        coefficient *= -exponents[a]/self.config.radius_km
                        exponents[a] = max(0, exponents[a]-1)
                    return coefficient * rr[:, 0]**exponents[0] * rr[:, 1]**exponents[1]
                for component in range(2):
                    col = 6+2*j+component
                    m[:, component, col] = term(())
                    if derivatives:
                        for a in range(2):
                            dm[:, component, col, a] = term((a,))
                            for b in range(2):
                                ddm[:, component, col, a, b] = term((a, b))
            return (m, dm, ddm) if derivatives else m
        for j, ell in enumerate(self.scales):
            phi = np.exp(-np.sum(r*r, axis=1) / (2 * ell*ell))
            for off, amat in enumerate((jmat, np.eye(2))):
                col = 6 + 2*j + off
                v = r @ amat.T
                m[:, :, col] = phi[:, None] * v
                if derivatives:
                    for a in range(2):
                        dm[:, :, col, a] = phi[:, None] * (
                            r[:, a, None]/ell**2 * v - amat[:, a])
                        for b in range(2):
                            ddm[:, :, col, a, b] = phi[:, None] * (
                                (r[:, a]*r[:, b]/ell**4 - float(a == b)/ell**2)[:, None]*v
                                - r[:, a, None]/ell**2 * amat[:, b]
                                - r[:, b, None]/ell**2 * amat[:, a])
        if self.config.representation == "limited_residual":


            rank = self.config.residual_rank
            for j in range(rank):
                theta = j*np.pi*(3-np.sqrt(5.))
                anchor = np.asarray(self.config.origin_km)+self.config.radius_km*np.sqrt((j+.5)/max(rank, 1))*np.array([np.cos(theta), np.sin(theta)])
                width = self.config.radius_km/max(np.sqrt(rank), 1.)
                phi = np.exp(-np.sum((x-anchor)**2, axis=1)/(2*width**2))
                m[:, 0, self.base_p+2*j] = phi
                m[:, 1, self.base_p+2*j+1] = phi
        return (m, dm, ddm) if derivatives else m

    def objective_derivatives(self, xy_km: Any, velocity_km_min: Any, weight: Any,
                              center_km: Any, eta: Any, background_only: bool = False):


        y, w, eta = _numpy(velocity_km_min), _numpy(weight), _numpy(eta)
        m, dm, ddm = self.design(xy_km, center_km, True)
        if background_only:
            m, dm, ddm = m[:, :, :6], dm[:, :, :6], ddm[:, :, :6]
        lam = self.lambda_diagonal[:len(eta)]
        pred = np.einsum("nip,p->ni", m, eta)
        e = y - pred
        s = np.sqrt(np.sum(e*e, axis=1) + self.config.robust_epsilon**2)
        a = w[:, None] * e / s[:, None]
        d = w[:, None, None] * (np.eye(2)[None]/s[:, None, None]
              - e[:, :, None]*e[:, None, :]/s[:, None, None]**3)
        jc = np.einsum("nipa,p->nia", dm, eta)
        jac = np.concatenate((jc, m), axis=2)
        grad = -np.einsum("nid,ni->d", jac, a)
        grad[2:] += lam*eta
        h = np.einsum("nid,nij,nje->de", jac, d, jac)
        h[:2, :2] -= np.einsum("ni,nipab,p->ab", a, ddm, eta)
        cross = -np.einsum("ni,nipa->ap", a, dm)
        h[:2, 2:] += cross
        h[2:, :2] += cross.T
        h[2:, 2:] += np.diag(lam)
        k = -np.einsum("nid,nij->dnj", jac, d).reshape((2+len(eta), -1))
        energy = np.dot(w, s) + 0.5*np.dot(lam*eta, eta)
        return energy, grad, (h+h.T)/2, k, jc, m, w/s

    def fit_coefficients(self, xy_km: Any, velocity_km_min: Any, weight: Any,
                         center_km: Any, iterations: int | None = None,
                         initial: np.ndarray | None = None, background_only: bool = False):

        x, y, w = _numpy(xy_km), _numpy(velocity_km_min), _numpy(weight)
        matrix = self.design(x, center_km)
        if background_only:
            matrix = matrix[:, :, :6]
        p = matrix.shape[-1]
        scale = self.column_scale[:p]
        a = matrix.reshape(-1, p) / scale
        target = y.reshape(-1)
        beta = np.zeros(p) if initial is None else _numpy(initial)*scale
        penalty = np.sqrt(self.lambda_diagonal[:p])/scale
        budget = iterations if iterations is not None else self.config.irls_iterations
        for _ in range(budget):
            err = (target - a@beta).reshape(-1, 2)
            s = np.sqrt(np.sum(err*err, axis=1) + self.config.robust_epsilon**2)
            root = np.repeat(np.sqrt(w/s), 2)
            lhs = np.vstack((a*root[:, None], np.diag(penalty)))
            rhs = np.r_[target*root, np.zeros(p)]
            new = np.linalg.lstsq(lhs, rhs, rcond=self.config.svd_rcond)[0]
            change = np.linalg.norm(new-beta)
            beta = new
            if change <= self.config.irls_tolerance*(1+np.linalg.norm(beta)):
                break
        eta = beta/scale
        error = y - np.einsum("nip,p->ni", matrix, eta)
        robust = np.sqrt(np.sum(error*error, axis=1) + self.config.robust_epsilon**2)
        energy = np.dot(w, robust) + 0.5*np.dot(self.lambda_diagonal[:p]*eta, eta)
        return eta, float(energy)

    def _refine(self, x, y, w, initial):
        cfg = self.config
        radius = cfg.radius_km
        lo = np.asarray(cfg.search_center_km)-radius
        hi = np.asarray(cfg.search_center_km)+radius
        c = np.clip(np.asarray(initial, dtype=float), lo, hi)
        eta, energy = self.fit_coefficients(x, y, w, c, cfg.final_irls_iterations)


        for _ in range(cfg.refine_iterations):
            _, grad, h, _, _, _, _ = self.objective_derivatives(x, y, w, c, eta)
            if np.linalg.norm(radius*grad[:2])/max(w.sum(), 1.) < cfg.stationarity_tolerance:
                break
            invscale = 1/self.column_scale
            hn = h[2:, 2:]*invscale[:, None]*invscale[None, :]
            hc = h[:2, 2:]*invscale[None, :]
            try:
                schur = h[:2, :2] - hc@np.linalg.solve(hn, hc.T)
                ev, u = np.linalg.eigh(schur*radius**2)
                floor = max(1e-8, 0.01*np.max(np.abs(ev)))
                step = -radius * (u@((u.T@(radius*grad[:2]))/np.maximum(ev, floor)))
            except np.linalg.LinAlgError:
                step = -radius*grad[:2]/max(np.linalg.norm(grad[:2]), 1e-12)
            max_step = 2*radius/(cfg.coarse_size-1)
            step *= min(1., max_step/max(np.linalg.norm(step), 1e-30))
            accepted = False
            for power in range(16):
                new_c = np.clip(c + step*0.5**power, lo, hi)
                new_eta, new_energy = self.fit_coefficients(
                    x, y, w, new_c, cfg.final_irls_iterations, initial=eta)
                if new_energy <= energy + 1e-4*np.dot(grad[:2], new_c-c):
                    c, eta, energy = new_c, new_eta, new_energy
                    accepted = True
                    break
            if not accepted:
                break
        return c, eta, energy

    def _propagate(self, x, y, w, c, eta, cov):
        cfg = self.config
        energy, grad, h, k, jc, m, irlsw = self.objective_derivatives(x, y, w, c, eta)
        a = (jc*np.sqrt(irlsw)[:, None, None]).reshape(-1, 2)
        b = (m*np.sqrt(irlsw)[:, None, None]).reshape(-1, self.p)

        ub, sb, _ = np.linalg.svd(b/self.column_scale, full_matrices=False)
        rank = int(np.sum(sb > cfg.svd_rcond*(sb[0] if len(sb) else 1.)))
        residual = a-ub[:, :rank]@(ub[:, :rank].T@a)
        info = residual.T@residual
        normalized_info = info*cfg.radius_km**2/max(w.sum(), 1e-30)
        eig, u = np.linalg.eigh((normalized_info+normalized_info.T)/2)
        eig = np.maximum(eig, 0.)
        active = eig > cfg.information_threshold
        raw = (a.T@a)*cfg.radius_km**2/max(w.sum(), 1e-30)
        raw_eig, raw_u = np.linalg.eigh((raw+raw.T)/2)


        curvature_cov = cfg.robust_epsilon*np.linalg.pinv(info, rcond=cfg.svd_rcond)
        scale_z = np.r_[np.full(2, cfg.radius_km), 1/self.column_scale]
        grad_norm = np.linalg.norm(grad*scale_z)/max(w.sum(), 1.)
        stationary = bool(grad_norm <= cfg.stationarity_tolerance)
        edge = np.max(np.abs(c-np.asarray(cfg.search_center_km)))
        boundary = bool(edge >= cfg.radius_km-cfg.boundary_tolerance_km)
        result = dict(information=info, eigenvectors=u, eigenvalues=eig, active=active,
                      raw_eigenvectors=raw_u, raw_eigenvalues=np.maximum(raw_eig, 0.),
                      curvature_covariance=curvature_cov,
                      covariance=np.zeros((2, 2)), implicit_jacobian=np.zeros((2, 2*len(x))),
                      propagation_valid=False, stationary=stationary, on_boundary=boundary,
                      gradient_norm=grad_norm, hessian_condition=np.inf)
        if not active.any():
            result["mode_status"] = "unobservable"
            return result
        if boundary or not stationary:
            result["mode_status"] = "boundary" if boundary else "not_stationary"
            return result
        selected = u[:, active]
        nr = selected.shape[1]
        t = np.zeros((2+self.p, nr+self.p))
        t[:2, :nr] = selected
        t[2:, nr:] = np.eye(self.p)

        td = t*np.r_[np.full(nr, cfg.radius_km), 1/self.column_scale][None, :]
        reduced = td.T@h@td
        try:
            spectrum = np.linalg.eigvalsh(reduced)
            condition = spectrum[-1]/spectrum[0] if spectrum[0] > 0 else np.inf
            result["hessian_condition"] = float(condition)
            if not np.isfinite(condition) or condition > cfg.max_hessian_condition:
                result["mode_status"] = "singular_or_nonminimum_hessian"
                return result
            sensitivity = -td[:2]@np.linalg.solve(reduced, td.T@k)
            gg = sensitivity.reshape(2, len(x), 2)
            sigma = np.einsum("ani,nij,bnj->ab", gg, cov, gg)
            sigma = (sigma+sigma.T)/2
            if not np.isfinite(sigma).all():
                result["mode_status"] = "nonfinite_propagation"
                return result
            result.update(covariance=sigma, implicit_jacobian=sensitivity,
                          propagation_valid=True, mode_status="ok")
        except np.linalg.LinAlgError:
            result["mode_status"] = "singular_or_nonminimum_hessian"
        return result

    def invert(self, xy_km: Any, velocity_km_min: Any, weight: Any, covariance: Any,
               valid: Any | None = None) -> MotionInversionResult:
        x, y, w, cov = map(_numpy, (xy_km, velocity_km_min, weight, covariance))
        x, y = x.reshape(-1, 2), y.reshape(-1, 2)
        w, cov = w.reshape(-1), cov.reshape(-1, 2, 2)
        if not (len(x) == len(y) == len(w) == len(cov)):
            raise ValueError("observation lengths disagree")
        mask = (np.isfinite(x).all(1) & np.isfinite(y).all(1) & np.isfinite(w)
                & (w > 0) & np.isfinite(cov).all((1, 2)))
        if valid is not None:
            mask &= _numpy(valid).reshape(-1).astype(bool)
        symmetric = np.max(np.abs(cov-np.swapaxes(cov, 1, 2)), axis=(1, 2))
        finite_cov = np.where(np.isfinite(cov), cov, 0.)
        psd = np.linalg.eigvalsh((finite_cov+finite_cov.swapaxes(1, 2))/2)[:, 0] >= -1e-12
        mask &= (symmetric <= 1e-8) & psd
        idx = np.flatnonzero(mask)
        total = len(x)
        x, y, w, cov = x[mask], y[mask], w[mask], cov[mask]
        cfg, count = self.config, self.config.n_candidates
        center0 = np.asarray(cfg.search_center_km)
        fields: dict[str, Any] = dict(
            centers=np.tile(center0, (count, 1)), mixture_weights=np.r_[1., np.zeros(count-1)],
            eta=np.zeros((count, self.p)), energies=np.full(count, np.inf),
            eigenvectors=np.tile(np.eye(2), (count, 1, 1)), eigenvalues=np.zeros((count, 2)),
            active=np.zeros((count, 2), dtype=bool), covariance=np.zeros((count, 2, 2)),
            information=np.zeros((count, 2, 2)), fit_diagnostics=np.zeros((count, 4)),
            raw_eigenvectors=np.tile(np.eye(2), (count, 1, 1)), raw_eigenvalues=np.zeros((count, 2)),
            curvature_covariance=np.zeros((count, 2, 2)),
            free_residual_velocity=np.zeros((count,total,2)),
            propagation_valid=np.zeros(count, dtype=bool), mode_valid=np.zeros(count, dtype=bool),
            stationary=np.zeros(count, dtype=bool), on_boundary=np.zeros(count, dtype=bool),
            gradient_norm=np.full(count, np.inf), hessian_condition=np.full(count, np.inf),
            implicit_jacobian=np.zeros((count, 2, 2*len(x))), retained_indices=idx,
            status="insufficient_observations", mode_status=tuple(["unused"]*count), config=cfg)
        if len(x) < cfg.min_observations or w.sum() <= 1e-12:
            return MotionInversionResult(**fields)
        if cfg.representation == "free_residual":


            fields["energies"][0] = cfg.robust_epsilon
            fields["mode_valid"][0] = True
            fields["stationary"][0] = True
            fields["gradient_norm"][0] = 0.
            fields["free_residual_velocity"][0,idx] = y
            fields["fit_diagnostics"][0] = [cfg.robust_epsilon, len(x)/max(total, 1), 1., np.mean(w)]
            fields["mode_status"] = tuple(["unrestricted_residual_unobservable"]+["unused"]*(count-1))
            fields["status"] = "morphology_fallback"
            return MotionInversionResult(**fields)
        axis = np.linspace(-cfg.radius_km, cfg.radius_km, cfg.coarse_size)
        grid = np.stack(np.meshgrid(axis, axis, indexing="xy"), -1)+center0
        energy_grid = np.empty((cfg.coarse_size, cfg.coarse_size))
        for row in range(cfg.coarse_size):
            for col in range(cfg.coarse_size):
                _, e = self.fit_coefficients(x, y, w, grid[row, col])
                energy_grid[row, col] = e
        # Seed local refinement at the minima of the coarse search.
        seeds = []
        for row in range(cfg.coarse_size):
            for col in range(cfg.coarse_size):
                neighbors = energy_grid[max(0, row-1):row+2, max(0, col-1):col+2]
                if energy_grid[row, col] <= np.min(neighbors):
                    seeds.append((energy_grid[row, col], grid[row, col]))
        seeds.sort(key=lambda v: v[0])

        if not seeds:
            pos = np.unravel_index(np.argmin(energy_grid), energy_grid.shape)
            seeds = [(energy_grid[pos], grid[pos])]
        modes = []
        separation = cfg.mode_separation_km
        if separation is None:
            separation = cfg.radius_km/(cfg.coarse_size-1)
        for _, seed in seeds[:max(3*count, count)]:
            c, eta, energy = self._refine(x, y, w, seed)
            if any(np.linalg.norm(c-existing[0]) < separation for existing in modes):
                continue
            modes.append((c, eta, energy))
        modes.sort(key=lambda v: v[2])
        modes = modes[:count]
        if not modes:
            fields["status"] = "no_finite_mode"
            return MotionInversionResult(**fields)
        bg_eta, _ = self.fit_coefficients(x, y, w, center0, cfg.final_irls_iterations,
                                           background_only=True)
        bg_pred = np.einsum("nip,p->ni", self.design(x, center0)[:, :, :6], bg_eta)
        bg_loss = np.dot(w, np.sqrt(np.sum((y-bg_pred)**2, axis=1)+cfg.robust_epsilon**2))/w.sum()
        statuses = ["unused"]*count
        for i, (c, eta, energy) in enumerate(modes):
            fields["centers"][i], fields["eta"][i] = c, eta
            fields["energies"][i] = energy/w.sum()
            fields["mode_valid"][i] = True
            propagated = self._propagate(x, y, w, c, eta, cov)
            statuses[i] = propagated.pop("mode_status")
            for key, value in propagated.items():
                fields[key][i] = value
            residual = y-np.einsum("nip,p->ni", self.design(x, c), eta)
            fit = np.dot(w, np.sqrt(np.sum(residual**2, axis=1)+cfg.robust_epsilon**2))/w.sum()
            fields["fit_diagnostics"][i] = [fit, len(x)/max(total, 1),
                 (bg_loss-fit)/max(bg_loss, cfg.robust_epsilon), np.mean(w)]
        e = fields["energies"][:len(modes)]
        prob = np.exp(-(e-e.min())/cfg.energy_temperature)
        fields["mixture_weights"][:] = 0
        fields["mixture_weights"][:len(modes)] = prob/prob.sum()
        fields["mode_status"] = tuple(statuses)
        fields["status"] = "ok" if fields["propagation_valid"].any() else "morphology_fallback"
        return MotionInversionResult(**fields)


def invert_motion(xy_km: Any, velocity_km_min: Any, weight: Any, covariance: Any,
                  valid: Any | None = None, config: InversionConfig | None = None):
    return MotionInverter(config).invert(xy_km, velocity_km_min, weight, covariance, valid)


def invert_motion_batch(xy_km: Any, velocity_km_min: Any, weight: Any, covariance: Any,
                        valid: Any | None = None, config: InversionConfig | None = None,
                        include_jacobian: bool = False) -> dict[str, Any]:


    x, y, w, cov = map(_numpy, (xy_km, velocity_km_min, weight, covariance))
    if y.ndim < 3 or y.shape[-1] != 2:
        raise ValueError("batched velocity [B,...,2] required")
    if x.shape == y.shape[1:]:
        x = np.broadcast_to(x, y.shape)
    if x.shape != y.shape or w.shape != y.shape[:-1] or cov.shape != y.shape[:-1]+(2, 2):
        raise ValueError("batched observation shapes disagree")
    mask = None if valid is None else _numpy(valid)
    inverter = MotionInverter(config)
    result = [inverter.invert(x[b], y[b], w[b], cov[b], None if mask is None else mask[b])
              for b in range(y.shape[0])]
    packed: dict[str, Any] = {}
    for key in vars(result[0]):
        if key in ("config", "implicit_jacobian", "retained_indices"):
            continue
        value = [getattr(r, key) for r in result]
        packed[key] = np.stack(value) if isinstance(value[0], np.ndarray) else value
    packed["config"] = asdict(inverter.config)
    packed["retained_indices"] = [r.retained_indices for r in result]
    if include_jacobian:
        packed["implicit_jacobian"] = [r.implicit_jacobian for r in result]
    return packed

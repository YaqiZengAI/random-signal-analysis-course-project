from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from modules.geometry import physical_grid
from modules.motion import motion_observations
from modules.inversion import InversionConfig, invert_motion_batch
from modules.fusion import DirectionalFusion
from modules.checkpoint import atomic_save, file_hash
from modules.motion_backends import (canonical_mode,compatible_motion_frames,ClassicalMotionFrontend,
                                 FeatureMotionFusion,ParameterMatchedScalarFusion,heuristic_logits,perturb_refit)


@dataclass
class Protocol:
    size: int = 256
    motion_size: int = 256
    radius_km: float = 600.
    interval_hours: int = 1
    guess: str = "controlled"
    offset_km: float = 150.
    guess_seed: int = 17
    stride: int = 16
    coarse_size: int = 17
    n_candidates: int = 4
    information_threshold: float = 1e-4
    mode: str = "directional"
    num_frames: int = 4
    motion_estimator: str = "learned"
    representation: str = "radial"
    background: str = "affine"
    polynomial_degree: int = 2
    residual_rank: int = 4
    residual_strength: float = 1.
    scale_estimator: str = "implicit"
    variant_seed: int = 17

    def dataset_kwargs(self):
        return dict(interval_hours=self.interval_hours, size=self.size, radius_km=self.radius_km,
                    guess=self.guess, seed=self.guess_seed, offset_km=self.offset_km,num_frames=self.num_frames)


class PCLF(nn.Module):
    def __init__(self, morph, motion, protocol, cache_dir=None, motion_digest=None):
        super().__init__()
        self.morph = morph
        self.motion = motion.eval().requires_grad_(False)
        mode=canonical_mode(protocol.mode)
        if mode in ("direct_motion","capacity_scalar"):
            self.fusion=FeatureMotionFusion(morph.config.hidden_dim)
        elif mode=="parameter_scalar":
            self.fusion=ParameterMatchedScalarFusion()
            with torch.random.fork_rng(devices=[]):
                reference=DirectionalFusion()
            if sum(p.numel() for p in self.fusion.parameters() if p.requires_grad)!=sum(p.numel() for p in reference.parameters() if p.requires_grad):
                raise ValueError("generic scalar and full directional gate parameter counts disagree")
        else:
            estimator="implicit" if protocol.scale_estimator.startswith("perturb") else protocol.scale_estimator
            if mode=="no_propagation": estimator="none"
            self.fusion = DirectionalFusion(scale_estimator=estimator,information_threshold=protocol.information_threshold)
            if mode in ("uniform_fixed","appearance","heuristic"):
                self.fusion.requires_grad_(False)
        self.classical=(ClassicalMotionFrontend(protocol.motion_estimator)
                        if protocol.motion_estimator in ("cross_correlation","farneback") else None)
        if protocol.motion_estimator not in ("learned","cross_correlation","farneback"):
            raise ValueError("unknown motion estimator")
        self.protocol = protocol
        self.morph.freeze_encoder()
        self.inv_config = InversionConfig(radius_km=protocol.radius_km, coarse_size=protocol.coarse_size,
                n_candidates=protocol.n_candidates, information_threshold=protocol.information_threshold,
                representation=protocol.representation,background=protocol.background,
                polynomial_degree=protocol.polynomial_degree,residual_rank=protocol.residual_rank,
                residual_strength=protocol.residual_strength)
        self.cache_dir = None
        if cache_dir is not None:
            if not motion_digest:
                raise ValueError("A versioned motion checkpoint is required to cache results")
            observation_protocol = asdict(protocol)
            del observation_protocol["mode"]
            observation_protocol["uniform_observation_weights"]=(mode=="uniform_fixed")
            observation_protocol["requires_inversion"]=mode not in ("direct_motion","heuristic")
            if not protocol.scale_estimator.startswith("perturb"):
                del observation_protocol["scale_estimator"]
            software=dict(torch=str(torch.__version__),numpy=np.__version__)
            if self.classical is not None:
                import cv2
                software["opencv"]=cv2.__version__
            sources = (
                "modules/dataset.py", "modules/geometry.py", "model.py",
                "modules/motion.py", "modules/inversion.py", "modules/motion_backends.py",
            )
            project_dir = Path(__file__).resolve().parent
            signature = [
                observation_protocol, asdict(self.inv_config), motion_digest,
                morph.config.image_size, software,
                *(file_hash(project_dir / source) for source in sources),
            ]
            key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
            self.cache_dir = Path(cache_dir) / key
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def train(self, mode=True):
        super().train(mode)
        self.motion.eval()
        return self

    @torch.no_grad()
    def _measure(self, frames, valid):
        p = self.protocol
        frames,valid=compatible_motion_frames(frames,valid)
        b,t = frames.shape[:2]
        shape = (p.motion_size, p.motion_size)
        x = F.interpolate(frames.flatten(0,1), size=shape, mode="bilinear", align_corners=False,
                          antialias=True).reshape(b,t,1,*shape)
        mask = (F.interpolate(valid.flatten(0,1).float(), size=shape, mode="area") > .999).reshape_as(x)
        if frames.is_cuda: torch.cuda.synchronize(frames.device)
        start=perf_counter()
        # Estimate cloud motion from the latest frame pair.
        obs = motion_observations(self.classical or self.motion,x,mask,60.*p.interval_hours,2*p.radius_km/p.motion_size,
                                  stride=p.stride,latest_only=True)
        if frames.is_cuda: torch.cuda.synchronize(frames.device)
        frontend_seconds=perf_counter()-start
        xy = physical_grid(p.motion_size,p.radius_km)[::p.stride,::p.stride]
        raw=dict(observation_velocity=obs["velocity"][:,-1].detach().cpu(),
                 observation_weight=obs["weight"][:,-1].detach().cpu(),
                 observation_covariance=obs["covariance"][:,-1].detach().cpu(),
                 observation_valid=obs["valid"][:,-1].detach().cpu(),
                 observation_xy=xy[None].expand(b,-1,-1,-1).clone(),
                 frontend_seconds=torch.full((b,),frontend_seconds/b,dtype=torch.float64))
        if canonical_mode(p.mode) in ("direct_motion","heuristic"):
            return raw
        weights=obs["valid"][:,-1].float() if canonical_mode(p.mode)=="uniform_fixed" else obs["weight"][:,-1]
        start=perf_counter()
        with threadpool_limits(limits=1, user_api="blas"):
            packed = invert_motion_batch(xy,obs["velocity"][:,-1],weights,
                         obs["covariance"][:,-1],obs["valid"][:,-1],config=self.inv_config)
            if p.scale_estimator.startswith("perturb"):
                from modules.inversion import MotionInverter
                repetitions=int(p.scale_estimator.removeprefix("perturb"))
                if repetitions not in (16,64,256): raise ValueError("perturb refits must be 16/64/256")
                solver=MotionInverter(self.inv_config)
                seconds=[]; counts=[]
                for i in range(b):
                    values=[a[i].detach().cpu().numpy() for a in (obs["velocity"][:,-1],weights,obs["covariance"][:,-1],obs["valid"][:,-1])]
                    fit=solver.invert(xy.numpy(),*values[:3],values[3])
                    covariance,ok,report=perturb_refit(solver,xy.numpy(),*values[:3],fit,
                                                      repetitions=repetitions,seed=p.variant_seed)
                    packed["covariance"][i]=covariance;packed["propagation_valid"][i]=ok
                    seconds.append(report["seconds"]);counts.append([v["valid_refits"] for v in report["candidates"]])
                packed["refit_seconds"]=np.asarray(seconds);packed["refit_valid_counts"]=np.asarray(counts)
        raw["inversion_seconds"]=torch.full((b,),(perf_counter()-start)/b,dtype=torch.float64)
        raw.update({k:torch.from_numpy(v.copy()) for k,v in packed.items() if isinstance(v,np.ndarray)})
        return raw

    def measurements(self, frames, valid, keys=None):
        if keys is None or self.cache_dir is None:
            entry=self._measure(frames, valid)
            entry["cache_hit"]=torch.zeros(len(frames),dtype=torch.bool)
            return entry
        entries = []
        for i,key in enumerate(keys):

            path = self.cache_dir / (hashlib.sha256(key.encode()).hexdigest()+".pt")
            hit=path.exists()
            if hit:
                entry = torch.load(path,map_location="cpu",weights_only=True)
            else:
                entry = self._measure(frames[i:i+1],valid[i:i+1])
                atomic_save(entry,path)
            entry["cache_hit"]=torch.tensor([hit])
            entries.append(entry)
        return {k:torch.cat([e[k] for e in entries]) for k in entries[0]}

    def forward(self, frames, valid, keys=None, *, source_hashes=None):
        from modules.feature_cache import feature_batch
        with feature_batch(frames,keys,source_hashes):
            appearance=self.morph(frames,valid)
        app=appearance["logits"]
        mode=canonical_mode(self.protocol.mode)
        if mode == "appearance":
            return {"logits":app,"app_logits":app}
        cache = self.measurements(frames,valid,keys)
        grid = physical_grid(self.protocol.size,self.protocol.radius_km,app.device)
        if mode=="heuristic":
            result=heuristic_logits(cache,grid,app)
        elif mode in ("direct_motion","capacity_scalar"):
            result=self.fusion(app,appearance["features"],grid,cache,scalar=mode=="capacity_scalar")
        elif mode=="parameter_scalar":
            result=self.fusion(app,appearance["features"],grid,cache)
        else:
            strategy="directional" if mode in ("scalar","directional","no_propagation") else mode
            # Combine the appearance logits with motion-based center evidence.
            result = self.fusion(app,grid.expand(len(app),-1,-1,-1),cache,
                                 isotropic=mode == "scalar",strategy=strategy)
        result["app_logits"] = app
        if "active" in cache:
            pick=cache["mixture_weights"].argmax(1)
            item=torch.arange(len(pick))
            result["information_rank"]=cache["active"][item,pick].sum(-1)
            result["information_axes"]=cache["eigenvectors"][item,pick]
            result["information_values"]=cache["eigenvalues"][item,pick]
        result["backend_cost"]={"cache_hit":cache["cache_hit"]}
        for name in ("frontend_seconds","inversion_seconds","refit_seconds","refit_valid_counts"):
            if name in cache: result["backend_cost"]["source_"+name]=cache[name]
        return result

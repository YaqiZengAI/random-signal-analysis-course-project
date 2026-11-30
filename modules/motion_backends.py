from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F



MODE_ALIASES = {"A": "appearance", "B": "direct_motion", "C": "uniform_fixed",
                "D": "reliability_scalar", "E": "information_scalar", "F": "raw_curvature",
                "G": "directional", "B4": "heuristic", "B5": "direct_motion",
                "B6": "capacity_scalar"}


def canonical_mode(mode):
    return MODE_ALIASES.get(mode, mode)


def compatible_motion_frames(frames, valid):

    if frames.shape[1] < 2:
        raise ValueError("motion controls require at least two real observations")
    if frames.shape[1] >= 4:
        return frames[:, -4:], valid[:, -4:]
    pad = 4-frames.shape[1]
    return (torch.cat((frames[:, :1].expand(-1, pad, -1, -1, -1), frames), 1),
            torch.cat((valid[:, :1].expand(-1, pad, -1, -1, -1), valid), 1))


class ClassicalMotionFrontend(nn.Module):


    def __init__(self, method="farneback", window=15, search=8, step=12):
        super().__init__()
        if method not in ("cross_correlation", "farneback"):
            raise ValueError("unknown classical frontend")
        self.method, self.window, self.search, self.step = method, window, search, step
        self.config = dict(backend=method, window=window, search=search, step=step)

    def forward(self, current, previous):
        try:
            import cv2
        except ImportError as exc:
            raise ImportError("Classical frontends require opencv-python-headless") from exc
        flows, logvars = [], []
        for new, old in zip(current[:, 0].detach().cpu().numpy(), previous[:, 0].detach().cpu().numpy()):
            h, w = new.shape
            new, old = np.ascontiguousarray(new*255., dtype=np.float32), np.ascontiguousarray(old*255., dtype=np.float32)
            if self.method == "farneback":
                args = (None, .5, 4, 21, 5, 7, 1.5, 0)
                flow = cv2.calcOpticalFlowFarneback(new, old, *args)
                reverse = cv2.calcOpticalFlowFarneback(old, new, *args)
                yy, xx = np.mgrid[:h, :w].astype(np.float32)
                back = cv2.remap(reverse, xx+flow[..., 0], yy+flow[..., 1], cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT)
                variance = 1.+np.sum((flow+back)**2, -1)
            else:
                half = self.window//2
                ys = np.arange(half+self.search, h-half-self.search, self.step)
                xs = np.arange(half+self.search, w-half-self.search, self.step)
                if min(len(ys), len(xs)) < 2:
                    raise ValueError("cross-correlation image is too small for its search/template")
                coarse = np.zeros((len(ys), len(xs), 2), np.float32)
                variance0 = np.empty((len(ys), len(xs)), np.float32)
                for j, row in enumerate(ys):
                    for i, col in enumerate(xs):
                        template = new[row-half:row+half+1, col-half:col+half+1]
                        area = old[row-half-self.search:row+half+self.search+1,
                                   col-half-self.search:col+half+self.search+1]
                        scores = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
                        best = np.unravel_index(np.argmax(scores), scores.shape)
                        coarse[j, i] = (best[1]-self.search, best[0]-self.search)
                        peak = float(scores[best]); rest = scores.copy()
                        rest[max(0,best[0]-1):best[0]+2,max(0,best[1]-1):best[1]+2] = -1
                        variance0[j, i] = min(1e4, 1./max(peak-float(rest.max()), .01))
                        if template.std() < 1e-3:
                            coarse[j, i] = 0.; variance0[j, i] = 1e4
                yy, xx = np.mgrid[:h,:w].astype(np.float32)
                mx=((xx-float(xs[0]))/self.step).astype(np.float32,copy=False)
                my=((yy-float(ys[0]))/self.step).astype(np.float32,copy=False)
                flow = cv2.remap(coarse,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                variance = cv2.remap(variance0,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            flows.append(flow.transpose(2, 0, 1)); logvars.append(np.log(variance)[None])
        return (torch.as_tensor(np.stack(flows),device=current.device,dtype=current.dtype),
                torch.as_tensor(np.stack(logvars),device=current.device,dtype=current.dtype))


def raw_motion_features(cache, device, dtype):
    requested_dtype=dtype
    if dtype in (torch.float16,torch.bfloat16): dtype=torch.float32
    velocity = cache["observation_velocity"].to(device=device,dtype=dtype).permute(0,3,1,2)
    weight = cache["observation_weight"].to(device=device,dtype=dtype)[:,None]
    valid = cache["observation_valid"].to(device=device,dtype=torch.bool)[:,None]
    covariance = cache["observation_covariance"].to(device=device,dtype=dtype)
    valid=valid & velocity.isfinite().all(1,keepdim=True) & weight.isfinite() & covariance.isfinite().all((-1,-2))[:,None]
    velocity=torch.where(valid,velocity,0.);weight=torch.where(valid,weight,0.)
    trace=torch.nan_to_num(covariance.diagonal(dim1=-2,dim2=-1).sum(-1),nan=1.,posinf=1.,neginf=1.)
    logvar=trace.clamp_min(1e-12).log()[:,None]
    return torch.cat((velocity,weight,valid.to(dtype),logvar),1).to(requested_dtype)


class FeatureMotionFusion(nn.Module):


    def __init__(self, morphology_channels=128, hidden=16):
        super().__init__()
        self.head=nn.Sequential(nn.Conv2d(morphology_channels+5,hidden,3,padding=1),nn.SiLU(),
                                nn.Conv2d(hidden,hidden,3,padding=1),nn.SiLU(),nn.Conv2d(hidden,1,1))
        self.raw_strength=nn.Parameter(torch.tensor(0.))
        self.raw_width=nn.Parameter(torch.tensor(3.))

    def forward(self,app,features,grid,cache,scalar=False):
        motion=raw_motion_features(cache,features.device,features.dtype)
        observed=motion[:,3].flatten(1).any(1)
        motion=F.interpolate(motion,size=features.shape[-2:],mode="bilinear",align_corners=False)
        response=self.head(torch.cat((features,motion),1))[:,0]
        strength=F.softplus(self.raw_strength)
        width=F.softplus(self.raw_width)+1e-3
        if not scalar:
            correction=F.interpolate(response[:,None],size=app.shape[-2:],mode="bilinear",align_corners=False)[:,0]
            fused=app+strength*correction/width
            return dict(logits=torch.where(observed[:,None,None],fused,app), direct_correction=correction)
        gate=torch.sigmoid(response.mean((-1,-2)))
        centers=cache["centers"].to(app.device,dtype=torch.float32)
        pi=cache["mixture_weights"].to(app.device,dtype=torch.float32)
        delta=grid[None,:,:,None,:]-centers[:,None,None,:,:]

        local=-delta.square().sum(-1)/(2*(100*width).square())
        potential=torch.logsumexp(local+pi.clamp_min(1e-30).log()[:,None,None,:],-1)
        informed=observed & cache["mode_valid"].to(app.device).any(-1)
        fused=app+strength*gate[:,None,None]*potential
        return dict(logits=torch.where(informed[:,None,None],fused,app),gate=gate)


class ParameterMatchedScalarFusion(nn.Module):


    def __init__(self,hidden=8):
        super().__init__()
        self.gate_network=nn.Sequential(nn.Linear(4,hidden),nn.Tanh(),nn.Linear(hidden,1))
        nn.init.normal_(self.gate_network[-1].weight,std=.05)
        nn.init.zeros_(self.gate_network[-1].bias)
        inverse=lambda x:float(x+np.log(-np.expm1(-x)))
        self.raw_strength=nn.Parameter(torch.tensor(inverse(1.)))
        self.raw_width_km=nn.Parameter(torch.tensor(inverse(25.)))
        self.raw_speed_scale=nn.Parameter(torch.tensor(inverse(.1)))
        self.raw_mixture_temperature=nn.Parameter(torch.tensor(inverse(1.)))

    def forward(self,app,features,grid,cache):
        with torch.autocast(device_type=app.device.type,enabled=False):
            dtype=torch.float64 if app.dtype==torch.float64 else torch.float32
            app=app.to(dtype);features=features.to(dtype)
            motion=raw_motion_features(cache,app.device,dtype)
            valid=motion[:,3];count=valid.sum((-1,-2)).clamp_min(1)
            speed=(motion[:,:2].square().sum(1).sqrt()*valid).sum((-1,-2))/count
            reliability=(motion[:,2]*valid).sum((-1,-2))/count
            speed_scale=F.softplus(self.raw_speed_scale)+1e-8
            summary=torch.stack((torch.log1p(speed/speed_scale),reliability,valid.mean((-1,-2)),
                                  torch.log1p(features.square().mean((1,2,3)).sqrt())),1)
            gate=torch.sigmoid(self.gate_network(summary).squeeze(-1))
            width=F.softplus(self.raw_width_km)+1e-6
            strength=F.softplus(self.raw_strength)
            temperature=F.softplus(self.raw_mixture_temperature)+1e-6
            centers=cache["centers"].to(device=app.device,dtype=dtype)
            pi=cache["mixture_weights"].to(device=app.device,dtype=dtype)
            eligible=cache["mode_valid"].to(app.device).bool() & (pi>0)
            logits=torch.where(eligible,pi.clamp_min(1e-30).log()/temperature,torch.full_like(pi,-torch.inf))
            has_mode=eligible.any(-1)

            dummy=torch.full_like(logits,-torch.inf);dummy[:,0]=0.
            logpi=torch.log_softmax(torch.where(has_mode[:,None],logits,dummy),-1)
            grid=grid.to(device=app.device,dtype=dtype)
            delta=grid[None,:,:,None,:]-centers[:,None,None,:,:]
            local=-.5*delta.square().sum(-1)*gate[:,None,None,None]/width.square()
            potential=torch.logsumexp(local+logpi[:,None,None,:],-1)
            fused=app+strength*potential
            informed=has_mode & (count>0) & valid.flatten(1).any(1)
            return dict(logits=torch.where(informed[:,None,None],fused,app),gate=gate,
                        scalar_width_km=width,scalar_speed_scale=speed_scale,
                        scalar_mixture_temperature=temperature)


def heuristic_logits(cache, grid, app):

    v=cache["observation_velocity"].to(app.device,dtype=torch.float32)
    measured=cache["observation_valid"].to(app.device).bool() & v.isfinite().all(-1)
    v=torch.where(measured[...,None],v,0.)
    xy=cache["observation_xy"].to(app.device,dtype=torch.float32)
    x,y=xy[0,0,:,0],xy[0,:,0,1]
    if min(v.shape[1:3]) < 3:
        return dict(logits=app,heuristic_valid=torch.zeros(len(app),dtype=torch.bool,device=app.device))
    vx,vy=v[...,0],v[...,1]
    dxvx=torch.gradient(vx,spacing=(x,),dim=(-1,))[0]
    dyvx=torch.gradient(vx,spacing=(y,),dim=(-2,))[0]
    dxvy=torch.gradient(vy,spacing=(x,),dim=(-1,))[0]
    dyvy=torch.gradient(vy,spacing=(y,),dim=(-2,))[0]
    support=(F.avg_pool2d(measured[:,None].float(),3,1,1)[:,0]>.999)
    weight=torch.nan_to_num(cache["observation_weight"].to(app.device,dtype=torch.float32),nan=0.,posinf=0.,neginf=0.).clamp(0,1)*support
    score=weight*((dxvy-dyvx).abs()+.5*(dxvx+dyvy).abs())
    support=(weight>0).float()
    mean=score.sum((-1,-2))/support.sum((-1,-2)).clamp_min(1)
    sd=(((score-mean[:,None,None]).square()*support).sum((-1,-2))/support.sum((-1,-2)).clamp_min(1)).sqrt()

    nonempty=(mean>1e-8) & (sd>1e-3*mean.clamp_min(1e-8))
    score=(F.avg_pool2d(score[:,None],3,1,1)/F.avg_pool2d(support[:,None],3,1,1).clamp_min(1e-6))[:,0]
    score=score/score.mean((-1,-2),keepdim=True).clamp_min(1e-8)
    out=F.interpolate(score[:,None],size=app.shape[-2:],mode="bilinear",align_corners=False)[:,0]
    return dict(logits=torch.where(nonempty[:,None,None],out,app),heuristic_valid=nonempty)


def restricted_refit(solver,x,y,w,center,eta,directions,max_iterations=40,return_state=False):

    nr=directions.shape[1]; p=len(eta)
    td=np.zeros((2+p,nr+p)); td[:2,:nr]=directions*solver.config.radius_km
    td[2:,nr:]=np.diag(1/solver.column_scale)
    state=np.r_[center,eta].copy()
    for _ in range(max_iterations):
        energy,g,h,*_=solver.objective_derivatives(x,y,w,state[:2],state[2:])
        gradient=td.T@g
        if np.linalg.norm(gradient)/max(w.sum(),1.) < solver.config.stationarity_tolerance:
            return (state if return_state else state[:2]),True
        reduced=td.T@h@td
        ev,u=np.linalg.eigh(reduced)
        if ev[0]>0:
            step=-np.linalg.solve(reduced,gradient)
        else:
            step=-(u@((u.T@gradient)/np.maximum(ev,max(1e-10,1e-5*abs(ev).max()))))
        accepted=False
        for power in range(16):
            proposal=state+td@step*.5**power
            if np.max(np.abs(proposal[:2]-solver.config.search_center_km))>=solver.config.radius_km:
                continue
            e1,*_=solver.objective_derivatives(x,y,w,proposal[:2],proposal[2:])
            if e1<=energy+1e-4*np.dot(g,proposal-state):
                state=proposal;accepted=True;break
        if not accepted: break
    return (state if return_state else state[:2]),False


def local_sensitivity(solver,x,y,w,state,directions):

    nr=directions.shape[1];p=solver.p
    td=np.zeros((2+p,nr+p));td[:2,:nr]=directions*solver.config.radius_km
    td[2:,nr:]=np.diag(1/solver.column_scale)
    _,_,h,k,*_=solver.objective_derivatives(x,y,w,state[:2],state[2:])
    return -td[:2]@np.linalg.solve(td.T@h@td,td.T@k)


def perturb_refit(solver,x,y,w,cov,result,repetitions=16,seed=17):


    if repetitions<2: raise ValueError("at least two refits required")
    x,y,w,cov=map(np.asarray,(x,y,w,cov)); keep=result.retained_indices
    x,y,w,cov=x.reshape(-1,2)[keep],y.reshape(-1,2)[keep],w.reshape(-1)[keep],cov.reshape(-1,2,2)[keep]
    eig,u=np.linalg.eigh(cov); root=u*np.sqrt(np.maximum(eig,0))[:,None,:]
    normal=np.random.default_rng(seed).standard_normal((repetitions,len(x),2))
    perturb=np.einsum("nij,rnj->rni",root,normal)
    output=np.zeros_like(result.covariance);ok=np.zeros(len(output),bool);records=[]
    start=perf_counter()
    for k in range(len(output)):
        if not result.propagation_valid[k]:
            records.append(dict(candidate=k,valid_refits=0));continue
        basis=result.eigenvectors[k][:,result.active[k]]; points=[]
        for delta in perturb:
            point,good=restricted_refit(solver,x,y+delta,w,result.centers[k],result.eta[k],basis)
            if good: points.append(point)
        if len(points)>=2:
            output[k]=np.cov(np.asarray(points).T,ddof=1);ok[k]=True
        records.append(dict(candidate=k,valid_refits=len(points),requested_refits=repetitions,
                            mean_shift_km=(np.mean(points,axis=0)-result.centers[k]).tolist() if points else None))
    return output,ok,dict(seconds=perf_counter()-start,repetitions=repetitions,seed=seed,candidates=records)

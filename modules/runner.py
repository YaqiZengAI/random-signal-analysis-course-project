import argparse
import csv
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import re

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from modules.dataset import CenterDataset, read_crop
from modules.geometry import geo_to_xy, physical_grid, xy_to_geo
from modules.metrics import fit_thresholds, observation, summarize
from modules.morphology import MorphologyBranch, center_nll
from modules.motion import load_motion_checkpoint
from model import PCLF, Protocol
from modules.checkpoint import atomic_save, file_hash


def json_out(data,path):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def source_paths(args, saved=None):
    paths, digests = {}, {}
    for role in ("morph","motion"):
        supplied = getattr(args,role+"_checkpoint",None)
        default = (args.checkpoint.parent / saved["inputs"][role]["path"]) if saved else None
        path = Path(supplied or default).resolve()
        digest = file_hash(path)
        if saved and saved["inputs"][role]["sha256"] != digest:
            raise ValueError(f"Wrong {role} checkpoint for this trained fusion head")
        paths[role],digests[role] = path,digest
    return paths,digests


def create(args,protocol,paths,digests):
    morph = MorphologyBranch.from_checkpoint(paths["morph"],repo=args.franca_repo)
    if protocol.num_frames==1 and protocol.mode in ("appearance","A"):
        morph.config.frames=1
    if morph.config.output_size != protocol.size:
        raise ValueError("Morphology checkpoint output size must match the fusion grid")
    motion = load_motion_checkpoint(paths["motion"],repo=args.flow_repo)
    return PCLF(morph,motion,protocol,cache_dir=args.cache_dir,
                motion_digest=digests["motion"]).to(args.device)


def restore(args):
    saved = torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    if saved.get("format")!="pclf-center-v1":
        raise ValueError("Expected a trained stage-four checkpoint")
    paths,digests = source_paths(args,saved)
    model = create(args,Protocol(**saved["protocol"]),paths,digests)
    params = dict(model.named_parameters())
    expected = {k for k,v in params.items() if v.requires_grad}
    if set(saved["trained"])!=expected:
        raise ValueError("Unexpected trainable parameter set in center checkpoint")
    with torch.no_grad():
        for name,value in saved["trained"].items():
            params[name].copy_(value)
    return model.eval()


def loader(args,model,split,shuffle=False):
    ds = CenterDataset(args.data_root,split=split,image_size=model.morph.config.image_size,
                       **model.protocol.dataset_kwargs())
    if args.limit:

        groups = {}
        for i,r in enumerate(ds.rows):
            groups.setdefault(r[2],[]).append(i)
        ix = sorted(range(len(ds)),key=lambda i:(ds.rows[i][3],ds.rows[i][2]))
        if split == "calibration":
            ix = [g[j] for j in range(max(map(len,groups.values())))
                  for g in groups.values() if j<len(g)]
        ds = Subset(ds,ix[:args.limit])
    return DataLoader(ds,batch_size=args.batch_size,shuffle=shuffle,num_workers=args.workers,
                      pin_memory=str(args.device).startswith("cuda"))


def compute(model,b,args):
    return model(b["frames"].to(args.device),b["valid"].to(args.device),b["cache_key"],
                 source_hashes=b.get("source_frame_hash"))


def epoch(model,stream,args,opt=None):
    model.train(opt is not None)
    count,total=0,0.
    with torch.set_grad_enabled(opt is not None):
        for b in stream:
            use = (b["inside"] & b["valid"].flatten(1).any(1)).to(args.device)
            n = int(use.sum())
            if not n:
                continue
            pred = compute(model,b,args)
            target = b["target"].to(args.device)
            loss = center_nll(pred["logits"],target,use)
            if opt is not None:
                loss = loss + args.lambda_app*center_nll(pred["app_logits"],target,use)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite center loss")
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_((v for v in model.parameters() if v.requires_grad),5.,error_if_nonfinite=True)
                opt.step()
            count += n
            total += float(loss.detach())*n
    if not count:
        raise ValueError("No labeled in-window observations in split")
    return total/count


def train(args):
    if args.epochs<1 or args.batch_size<1 or args.lr<=0 or args.lambda_app<0 or args.patience<1:
        raise ValueError("Invalid training configuration")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    paths,digests=source_paths(args)
    p = Protocol(size=args.size,motion_size=args.motion_size,radius_km=args.radius_km,
                 interval_hours=args.interval_hours,guess=args.guess,offset_km=args.offset_km,
                 guess_seed=args.guess_seed,stride=args.stride,coarse_size=args.coarse,
                 n_candidates=args.candidates,information_threshold=args.info_threshold,mode=args.mode,
                 num_frames=args.num_frames,motion_estimator=args.motion_estimator,
                 representation=args.representation,background=args.background,
                 polynomial_degree=args.polynomial_degree,residual_rank=args.residual_rank,
                 residual_strength=args.residual_strength,scale_estimator=args.scale_estimator,
                 variant_seed=args.variant_seed)
    if min(p.size,p.motion_size,p.stride,p.n_candidates)<1 or p.coarse_size<3:
        raise ValueError("Invalid spatial configuration")
    model = create(args,p,paths,digests)
    bounded=bool(getattr(model.morph,"bounded_upstream",False) or getattr(model.motion,"bounded_upstream",False))
    if args.mode in ("B4","heuristic"):
        atomic_save(dict(format="pclf-center-v1",protocol=asdict(p),validation_nll=None,epoch=0,
                         seed=args.seed,limit=args.limit,experiment_name=args.experiment_name,bounded_upstream=bounded,
                         inputs={r:dict(path=os.path.relpath(path,args.output.parent),sha256=digests[r])
                                 for r,path in paths.items()},
                         trained={k:v.detach().cpu() for k,v in model.named_parameters() if v.requires_grad}),args.output)
        return
    tr,va = loader(args,model,"train",True),loader(args,model,"val")
    opt = torch.optim.AdamW((v for v in model.parameters() if v.requires_grad),lr=args.lr)
    best,stale=math.inf,0
    for i in range(args.epochs):
        train_loss = epoch(model,tr,args,opt)
        validation = epoch(model,va,args)
        print(f"epoch={i+1} train_loss={train_loss:.5f} validation_nll={validation:.5f}",flush=True)
        if validation < best:
            best,stale = validation,0
            payload = dict(format="pclf-center-v1",protocol=asdict(p),validation_nll=best,
                           epoch=i+1,seed=args.seed,limit=args.limit,experiment_name=args.experiment_name,bounded_upstream=bounded,
                           inputs={r:dict(path=os.path.relpath(path,args.output.parent),sha256=digests[r])
                                   for r,path in paths.items()},
                           trained={k:v.detach().cpu() for k,v in model.named_parameters() if v.requires_grad})
            atomic_save(payload,args.output)
        else:
            stale+=1
            if stale>=args.patience:
                break


def calibration(args):
    obj=json.loads(args.calibration.read_text(encoding="utf-8"))
    if obj.get("checkpoint_sha256")!=file_hash(args.checkpoint):
        raise ValueError("Calibration belongs to another model")
    return obj["thresholds"]


@torch.no_grad()
def score(args):
    from modules.decoding import decode_points,use_decoded_point
    model=restore(args)
    saved=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    decoder=saved.get("point_decoder","map")
    do_cal=args.action=="calibrate"
    thresholds={} if do_cal else calibration(args)
    split="calibration" if do_cal else "test"
    rows=[]
    for b in loader(args,model,split):
        result=compute(model,b,args)
        if decoder!="map":
            xy=physical_grid(model.protocol.size,model.protocol.radius_km,args.device)
            points=decode_points(result["logits"],xy,decoder).cpu()
        for i,logits in enumerate(result["logits"]):
            sample={k:b[k][i] for k in ("key","storm","ref_latlon","guess_latlon","inside","has_guess","truth_km","target")}
            has_pixels=bool(b["valid"][i].any())
            record=observation(logits,sample,model.protocol.radius_km,thresholds,0 if do_cal else 256)
            if decoder!="map" and has_pixels and record["has_guess"]:
                use_decoded_point(record,points[i],sample["guess_latlon"],sample["ref_latlon"])
            record["has_pixels"]=has_pixels
            record["valid_fraction"]=float(b["valid"][i,-1].float().mean())
            if "information_rank" in result:
                rank=int(result["information_rank"][i])
                record["information_rank"]=rank
                if rank and has_pixels and record["has_guess"]:
                    axes=result["information_axes"][i].cpu().numpy()
                    indices=result["information_values"][i].argsort(descending=True).cpu().numpy()
                    q=sample["guess_latlon"].tolist()
                    delta=geo_to_xy(record["pred_lat"],record["pred_lon"],*q)-sample["truth_km"].numpy()
                    strong,weak=np.abs(delta @ axes[:,indices])
                    record.update(strong_error_km=float(strong),weak_error_km=float(weak))
            if not has_pixels and record["has_guess"]:

                record.update(error_km=record["prior_error_km"],pred_lat=float(sample["guess_latlon"][0]),
                              pred_lon=float(sample["guess_latlon"][1]),nll=None,energy_score_km=None)
                for k in thresholds:
                    record["hit_"+k]=False
                    record["area_km2_"+k]=0.
            if "Q" in result:
                record["motion_active"]=bool(result["Q"][i].abs().max().item()>0)
            rows.append(record)
    args.output.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (args.output/"per_sample.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    summary=fit_thresholds(rows) if do_cal else summarize(rows,thresholds)
    summary.update(checkpoint_sha256=file_hash(args.checkpoint),split=split,limit=args.limit,
                   no_image_evidence=sum(not r["has_pixels"] for r in rows))
    summary["point_decoder"]=decoder
    p=model.protocol
    summary.update(method=saved.get("experiment_name") or "pclf-"+p.mode,seeds=[saved["seed"]],training_limit=saved.get("limit"),
                   bounded_upstream=bool(saved.get("bounded_upstream") or getattr(model.motion,"bounded_upstream",False)
                                         or getattr(model.morph,"bounded_upstream",False)),
                   evaluation_protocol=dict(size=p.size,image_size=model.morph.config.image_size,
                   radius_km=p.radius_km,interval_hours=p.interval_hours,guess=p.guess,
                   guess_seed=p.guess_seed,num_frames=p.num_frames,offset_km=p.offset_km))
    path=args.output/("calibration.json" if do_cal else "metrics.json")
    json_out(summary,path)
    print(path,flush=True)


def input_cadence(path, declared=None):
    directory_cadences = {int(match.group(1)) // 6 for parent in path.parents
                          if (match := re.fullmatch(r"Multiple_frames_(6|12|18)h",parent.name))}
    if declared is not None:
        directory_cadences.add(declared)
    if not directory_cadences:
        raise ValueError("For a standalone NPY, specify --input-interval-hours 1, 2 or 3")
    if len(directory_cadences) != 1:
        raise ValueError(f"Conflicting input intervals: {sorted(directory_cadences)}")
    return directory_cadences.pop()


@torch.no_grad()
def predict(args):
    from modules.decoding import decode_points
    cadence = input_cadence(args.input,args.input_interval_hours)
    model=restore(args)
    p=model.protocol
    if cadence != p.interval_hours:
        raise ValueError(f"Input cadence ({cadence} h) conflicts with checkpoint ({p.interval_hours} h)")
    q=(args.lat,args.lon)
    if not (-90<q[0]<90 and -180<=q[1]<=180):
        raise ValueError("Provide approximate latitude and longitude in degrees")
    frames,valid=read_crop(args.input,q,p.radius_km,model.morph.config.image_size,p.num_frames)
    if not valid.any():
        raise ValueError("No observed IR pixels in the supplied geographic neighborhood")
    result=model(frames[None].to(args.device),valid[None].to(args.device))
    logp=result["logits"][0].flatten().log_softmax(0).reshape(p.size,p.size).cpu().numpy()
    xy=physical_grid(p.size,p.radius_km).numpy()
    lat,lon=xy_to_geo(xy[...,0],xy[...,1],*q)
    i=np.unravel_index(np.argmax(logp),logp.shape)
    args.output.mkdir(parents=True,exist_ok=True)
    bounds=calibration(args) if args.calibration else {}
    layers={"region_"+level:-logp<=cut for level,cut in bounds.items()}
    np.savez_compressed(args.output/"distribution.npz",probability=np.exp(logp),
                        latitude=lat,longitude=lon,**layers)
    center=dict(latitude=float(lat[i]),longitude=float(lon[i]),initial_latitude=q[0],initial_longitude=q[1],
                interval_hours=p.interval_hours)
    decoder=torch.load(args.checkpoint,map_location="cpu",weights_only=True).get("point_decoder","map")
    if decoder!="map":
        point=decode_points(result["logits"],torch.from_numpy(xy),decoder)[0].cpu()
        chosen_lat,chosen_lon=xy_to_geo(*point.tolist(),*q)
        center.update(latitude=float(chosen_lat),longitude=float(chosen_lon))
    center["point_decoder"]=decoder
    json_out(center,args.output/"center.json")
    print(json.dumps(center))


def main(argv=None, action=None):
    actions = {"train": train, "calibrate": score, "evaluate": score, "predict": predict}
    description = "Predict a tropical depression center from infrared data." if action == "predict" else "Run the center-localization model."
    parser = argparse.ArgumentParser(description=description)
    sub = parser.add_subparsers(dest="action", required=True) if action is None else None
    for name in actions if action is None else (action,):
        p = sub.add_parser(name) if sub is not None else parser
        p.add_argument("--output",type=Path,required=True)
        p.add_argument("--morph-checkpoint",type=Path,required=name=="train")
        p.add_argument("--motion-checkpoint",type=Path,required=name=="train")
        p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--franca-repo")
        p.add_argument("--flow-repo")
        p.add_argument("--cache-dir",type=Path)
        if name!="train":
            p.add_argument("--checkpoint",type=Path,required=True)
        if name!="predict":
            p.add_argument("--data-root",type=Path,required=True)
            p.add_argument("--batch-size",type=int,default=1)
            p.add_argument("--workers",type=int,default=0)
            p.add_argument("--limit",type=int,default=0,help="Bounded verification only. Default uses every target.")
        if name in ("predict","evaluate"):
            p.add_argument("--calibration",type=Path,required=name=="evaluate")
        if name=="predict":
            p.add_argument("--input",type=Path,required=True,help="Course-format NPY, using the trained observation window")
            p.add_argument("--input-interval-hours",type=int,choices=(1,2,3),
                           help="Required for standalone files outside a course sequence directory")
            p.add_argument("--lat",type=float,required=True)
            p.add_argument("--lon",type=float,required=True)
        if name=="train":
            p.add_argument("--experiment-name",help="Stable label for result tables")
            p.add_argument("--size",type=int,default=256)
            p.add_argument("--motion-size",type=int,default=256)
            p.add_argument("--interval-hours",type=int,choices=(1,2,3),default=1)
            p.add_argument("--guess",choices=("history","controlled"),default="controlled")
            p.add_argument("--radius-km",type=float,default=600.)
            p.add_argument("--offset-km",type=float,default=150.)
            p.add_argument("--guess-seed",type=int,default=17)
            p.add_argument("--mode",choices=("directional","scalar","appearance","no_propagation","direct_motion",
                           "capacity_scalar","parameter_scalar","uniform_fixed","reliability_scalar","information_scalar",
                           "raw_curvature","heuristic","A","B","C","D","E","F","G","B4","B5","B6"),default="directional")
            p.add_argument("--num-frames",type=int,choices=(1,2,4,6,7),default=4)
            p.add_argument("--motion-estimator",choices=("learned","farneback","cross_correlation"),default="learned")
            p.add_argument("--representation",choices=("linear","linear_radial","radial","polynomial",
                           "limited_residual","free_residual"),default="radial")
            p.add_argument("--background",choices=("affine","translation","fixed"),default="affine")
            p.add_argument("--polynomial-degree",type=int,default=2)
            p.add_argument("--residual-rank",type=int,default=4)
            p.add_argument("--residual-strength",type=float,default=1.)
            p.add_argument("--scale-estimator",choices=("implicit","curvature","unit","learned","perturb16",
                           "perturb64","perturb256"),default="implicit")
            p.add_argument("--variant-seed",type=int,default=17)
            p.add_argument("--stride",type=int,default=16)
            p.add_argument("--coarse",type=int,default=17)
            p.add_argument("--candidates",type=int,default=4)
            p.add_argument("--info-threshold",type=float,default=1e-4)
            p.add_argument("--epochs",type=int,default=30)
            p.add_argument("--patience",type=int,default=5)
            p.add_argument("--seed",type=int,default=17)
            p.add_argument("--lr",type=float,default=3e-4)
            p.add_argument("--lambda-app",type=float,default=.25)
    args=parser.parse_args(argv)
    if getattr(args,"limit",0)<0:
        parser.error("--limit must be >= 0")
    actions[action or args.action](args)


if __name__ == "__main__":
    main()

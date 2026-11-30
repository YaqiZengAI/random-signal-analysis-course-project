from __future__ import annotations

import importlib
import importlib.util
import hashlib
from pathlib import Path
import sys
import types
import subprocess

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

PE_REVISION = "3e352cca660658d4b5c90f42a7808b11469e4c66"
VSSD_REVISION = "c10de2f8b717a04459b09cbd651de2e768f302c8"
DINO_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
VSSD_WEIGHT_URL = "https://huggingface.co/YuhengSSS/VSSD_ICCV_weights/resolve/main/vssd_base_e300_with_mesa.pth"

BACKBONE_SOURCES = {
    "pe": {"repo": "https://github.com/facebookresearch/perception_models", "revision": PE_REVISION,
           "model": "PE-Spatial-L14-448", "weights": "https://huggingface.co/facebook/PE-Spatial-L14-448",
           "install": "pip install timm einops huggingface_hub; git clone https://github.com/facebookresearch/perception_models"},
    "vssd": {"repo": "https://github.com/YuHengsss/VSSD", "revision": VSSD_REVISION,
             "model": "classification/configs/vssd_iccv_version/vssd_base.yaml", "weights": VSSD_WEIGHT_URL,
             "install": "pip install timm einops fvcore yacs pyyaml; git clone https://github.com/YuHengsss/VSSD",
             "note": "Official requirements pin timm==0.4.12; use an isolated environment if other backbones require newer timm."},
    "dinov2": {"repo": "https://github.com/facebookresearch/dinov2", "revision": DINO_REPO.split(":")[-1],
               "model": "dinov2_vitl14", "weights": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth"},
}


def _namespace(root: Path, name: str):
    module = types.ModuleType(name)
    module.__path__ = [str(root)]
    sys.modules.setdefault(name, module)


def _local_source(repo, backend):
    if not repo or not Path(repo).is_dir():
        raise ImportError(f"{backend} needs its official local repository via --repo. "
                          f"Setup: {BACKBONE_SOURCES[backend]['install']}")
    return Path(repo).resolve()


def _revision(root):
    try:
        return subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],stderr=subprocess.DEVNULL,text=True,timeout=3).strip()
    except (OSError,subprocess.SubprocessError):
        return None


def _strict_weights(model, path, *, keys=("state_dict", "weights", "model"), prefix=""):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in keys:
        if isinstance(state, dict) and key in state:
            state = state[key]
            break
    state = {k.removeprefix("module."): v for k, v in state.items()}
    if prefix and any(k.startswith(prefix) for k in state):
        state = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
    model.load_state_dict(state, strict=True)


class PEEncoder(nn.Module):
    def __init__(self, config, *, pretrained=True):
        super().__init__()
        root = _local_source(config.repo, "pe")
        self.source_revision = _revision(root)
        tag = "pclf_pe_" + hashlib.sha256(str(root).encode()).hexdigest()[:10]
        _namespace(root / "core", tag)
        _namespace(root / "core/vision_encoder", tag + ".vision_encoder")
        name = tag + ".vision_encoder.pe"
        try:
            if name not in sys.modules:


                path = root / "core/vision_encoder/pe.py"
                module = types.ModuleType(name)
                module.__file__ = str(path)
                module.__package__ = tag + ".vision_encoder"
                sys.modules[name] = module
                source = path.read_text(encoding="utf-8").replace("from core.vision_encoder.", f"from {tag}.vision_encoder.")
                exec(compile(source, str(path), "exec"), module.__dict__)
            pe = sys.modules[name]
            self.model = pe.VisionTransformer.from_config("PE-Spatial-L14-448", pretrained=False)
            if pretrained:
                checkpoint = config.checkpoint or pe.fetch_pe_checkpoint("PE-Spatial-L14-448")
                _strict_weights(self.model, checkpoint, prefix="visual.")
        except ImportError as e:
            raise ImportError(f"PE optional dependency missing: {e}. {BACKBONE_SOURCES['pe']['install']}") from e
        self.dim, self.patch_size = 1024, 14
        self.image_size, self.grid_size = config.image_size, config.image_size // 14
        self.gradient_checkpointing = config.gradient_checkpointing

    def forward(self, x):
        x = F.interpolate(x, (self.image_size, self.image_size), mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
        x = (x - .5) / .5
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            m = self.model
            tokens = m.conv1(x).flatten(2).transpose(1, 2)
            if m.use_cls_token:
                tokens = torch.cat((m.class_embedding[None, None].expand(len(x), 1, -1), tokens), 1)
            if m.use_abs_posemb:
                tokens = tokens + m._sample_abs_posemb(self.grid_size, self.grid_size)
            if m.use_rope2d:
                m.rope.update_grid(tokens.device, self.grid_size, self.grid_size)
            tokens = m.ln_pre(tokens)
            for block in m.transformer.resblocks:
                tokens = activation_checkpoint(block, tokens, use_reentrant=False)
            tokens = m.ln_post(tokens)[:, int(m.use_cls_token):]
        else:
            tokens = self.model.forward_features(x, norm=True, strip_cls_token=True)
        return tokens.transpose(1, 2).reshape(len(x), self.dim, self.grid_size, self.grid_size)


class DINOv2Encoder(nn.Module):
    def __init__(self, config, *, pretrained=True):
        super().__init__()
        kwargs = dict(pretrained=False if config.checkpoint else pretrained,
                      source="local" if config.repo else "github")
        if not config.repo:
            kwargs["trust_repo"] = True
        self.model = torch.hub.load(config.repo or DINO_REPO, "dinov2_vitl14", **kwargs)
        self.source_revision = _revision(Path(config.repo)) if config.repo else DINO_REPO.split(":")[-1]
        if pretrained and config.checkpoint:
            _strict_weights(self.model, config.checkpoint, keys=())
        self.dim, self.patch_size = 1024, 14
        self.image_size, self.grid_size = config.image_size, config.image_size // 14
        self.gradient_checkpointing = config.gradient_checkpointing
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, (self.image_size, self.image_size), mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            tokens = self.model.prepare_tokens_with_masks(x)
            for block in self.model.blocks:
                tokens = activation_checkpoint(block, tokens, use_reentrant=False)
            tokens = self.model.norm(tokens)[:, 1 + self.model.num_register_tokens:]
        else:
            tokens = self.model.forward_features(x)["x_norm_patchtokens"]
        return tokens.transpose(1, 2).reshape(len(x), self.dim, self.grid_size, self.grid_size)


class VSSDEncoder(nn.Module):


    def __init__(self, config, *, pretrained=True):
        super().__init__()
        root = _local_source(config.repo, "vssd")
        self.source_revision = _revision(root)
        tag = "pclf_vssd_" + hashlib.sha256(str(root).encode()).hexdigest()[:10]
        _namespace(root / "classification", tag)
        try:
            cfg_module = importlib.import_module(tag + ".config")
            models = importlib.import_module(tag + ".models")
            cfg = cfg_module._C.clone()
            cfg_module._update_config_from_file(cfg, str(root / "classification/configs/vssd_iccv_version/vssd_base.yaml"))
            cfg.defrost()
            cfg.DATA.IMG_SIZE = config.image_size
            cfg.freeze()
            self.model = models.build_vssd_model(cfg)
            if pretrained:
                if not config.checkpoint:
                    raise ValueError("VSSD requires --checkpoint with the official ICCV2025 Base weights: " + VSSD_WEIGHT_URL)
                from yacs.config import CfgNode


                with torch.serialization.safe_globals([CfgNode, set]):
                    saved = torch.load(config.checkpoint, map_location="cpu", weights_only=True)
                if "model_ema" not in saved:
                    raise ValueError("Expected official VSSD MESA checkpoint with model_ema")
                ema_state = {k.removeprefix("module."): v for k,v in saved["model_ema"].items()}
                self.model.load_state_dict(ema_state, strict=True)
        except ImportError as e:
            raise ImportError(f"VSSD optional dependency missing: {e}. {BACKBONE_SOURCES['vssd']['install']}") from e
        self.stage_dims = (96, 192, 384, 768)
        self.dim, self.patch_size, self.grid_size = sum(self.stage_dims), 8, 32
        self.image_size = config.image_size
        self.gradient_checkpointing = config.gradient_checkpointing
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, (self.image_size, self.image_size), mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        m = self.model
        tokens = m.patch_embed(x)
        height = width = self.image_size // 4
        if m.ape:
            tokens = tokens + m.absolute_pos_embed
        tokens = m.pos_drop(tokens)
        maps = []
        for stage, layer in enumerate(m.layers):
            for block in layer.blocks:
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                    tokens, _ = activation_checkpoint(block, tokens, height, width, use_reentrant=False)
                else:
                    tokens, _ = block(tokens, height, width)
            normalized = F.layer_norm(tokens, (self.stage_dims[stage],))
            spatial = normalized.transpose(1, 2).reshape(len(x), self.stage_dims[stage], height, width)
            maps.append(F.interpolate(spatial, (32, 32), mode="bilinear", align_corners=False))
            if layer.downsample is not None:
                tokens = layer.downsample(tokens, height, width)
                height, width = height // 2, width // 2


        return torch.cat(maps, 1).as_subclass(torch.Tensor)


def build_transfer_encoder(config, *, pretrained=True):
    return {"pe": PEEncoder, "vssd": VSSDEncoder, "dinov2": DINOv2Encoder}[config.backend](config, pretrained=pretrained)

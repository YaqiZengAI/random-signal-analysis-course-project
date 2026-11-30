from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint


FRANCA_REPO = "valeoai/Franca:v1.1.0"
FRANCA_CHECKPOINT_URL = (
    "https://github.com/valeoai/Franca/releases/download/v1.1.0/"
    "franca_vitl14_Laion_518.pth"
)


@dataclass
class MorphologyConfig:
    backend: str = "franca"
    image_size: int = 448
    output_size: int = 256
    hidden_dim: int = 128
    frames: int = 4
    checkpoint: str | None = None
    repo: str | None = None
    frozen: bool = True
    rho_crop: float = 1.0
    frame_chunk: int = 1
    smoke_dim: int = 32
    gradient_checkpointing: bool = True
    franca_position: str = "raw"
    rasa_checkpoint: str | None = None
    feature_prefix: int = 0
    position_rounds: int = 1
    rasa_layers: int = 9


class FrancaRawEncoder(nn.Module):


    def __init__(self, config: MorphologyConfig, *, pretrained: bool = True):
        super().__init__()
        source = "local" if config.repo else "github"
        kwargs: dict[str, Any] = dict(
            source=source, pretrained=pretrained, weights="LAION_518",
            use_rasa_head=config.franca_position == "official",
        )
        if source == "github":
            kwargs["trust_repo"] = True
        if pretrained and config.checkpoint:
            if not Path(config.checkpoint).is_file():
                raise FileNotFoundError(config.checkpoint)
            kwargs["local_state_dict"] = str(config.checkpoint)
        if config.franca_position == "official" and config.rasa_checkpoint:
            kwargs["RASA_local_state_dict"] = config.rasa_checkpoint
        if not pretrained and config.franca_position == "official":


            kwargs["use_rasa_head"] = False
        self.model = torch.hub.load(config.repo or FRANCA_REPO, "franca_vitl14", **kwargs)
        if self.model.embed_dim != 1024 or self.model.patch_size != 14:
            raise ValueError("Expected official Franca ViT-L/14 with 1024-dimensional tokens")
        if config.franca_position == "raw" and hasattr(self.model, "rasa_head"):
            raise RuntimeError("Official RASA must be disabled: use_rasa_head=False")
        if not pretrained and config.franca_position == "official":
            import importlib
            rasa = importlib.import_module("rasa.src.rasa_head")
            self.model.rasa_head = rasa.RASAHead(input_dim=1024, n_pos_layers=config.rasa_layers, pos_out_dim=2)
        if pretrained and config.franca_position == "official":
            config.rasa_layers = len(self.model.rasa_head.pre_pos_layers)
        self.official_position = config.franca_position == "official"
        self.dim = 1024
        self.patch_size = 14
        self.image_size = config.image_size
        self.gradient_checkpointing = config.gradient_checkpointing
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError("Franca IR input must be [B,1,H,W]")
        x = F.interpolate(x, (self.image_size, self.image_size), mode="bilinear", align_corners=False)
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():


            tokens = self.model.prepare_tokens_with_masks(x, masks=None)
            for block in self.model.blocks:
                tokens = activation_checkpoint(block, tokens, use_reentrant=False)
            tokens = self.model.norm(tokens)[:, self.model.num_register_tokens + 1:]
            if self.official_position:
                tokens = self.model.rasa_head(tokens, use_pos_pred=True, return_pos_info=False)
        else:
            result = self.model.forward_features(x, use_rasa_head=self.official_position)
            tokens = result["patch_token_rasa" if self.official_position else "x_norm_patchtokens"]
        side = self.image_size // self.patch_size
        if tokens.shape[1:] != (side * side, self.dim):
            raise RuntimeError(f"Unexpected official patch-token shape {tuple(tokens.shape)}")
        return tokens.transpose(1, 2).reshape(x.shape[0], self.dim, side, side)


class SmokePatchEncoder(nn.Module):


    def __init__(self, config: MorphologyConfig):
        super().__init__()
        self.dim, self.patch_size, self.image_size = config.smoke_dim, 14, config.image_size
        self.patch = nn.Conv2d(1, self.dim, 14, stride=14)
        side = config.image_size // 14
        self.position = nn.Parameter(torch.randn(1, self.dim, side, side) * .01)
        self.norm = nn.LayerNorm(self.dim)

    def forward(self, x: Tensor) -> Tensor:
        x = F.interpolate(x, (self.image_size, self.image_size), mode="bilinear", align_corners=False)
        x = self.patch(x) + self.position
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class CropPositionProjection(nn.Module):


    def __init__(self, dim: int, rho: float = 1., rounds: int = 1):
        super().__init__()
        if not 0 <= rho <= 1:
            raise ValueError("rho_crop must be in [0,1]")
        if rounds < 1 or 2 * rounds > dim:
            raise ValueError("Invalid number of position-removal rounds")
        self.register_buffer("basis", torch.zeros(dim, 2 * rounds))
        self.register_buffer("rank", torch.tensor(0, dtype=torch.long))
        self.register_buffer("rho", torch.tensor(float(rho)))

    @torch.no_grad()
    def set_basis(self, basis: Tensor, rho: float | None = None) -> None:
        if basis.ndim != 2 or basis.shape[0] != self.basis.shape[0] or basis.shape[1] > self.basis.shape[1]:
            raise ValueError("Position basis exceeds the configured rank capacity")
        if basis.shape[1] and not torch.allclose(
            basis.T @ basis, torch.eye(basis.shape[1], device=basis.device, dtype=basis.dtype),
            atol=1e-4, rtol=1e-4,
        ):
            raise ValueError("Position basis must be orthonormal")
        self.basis.zero_()
        self.basis[:, :basis.shape[1]].copy_(basis)
        self.rank.fill_(basis.shape[1])
        if rho is not None:
            if not 0 <= rho <= 1:
                raise ValueError("rho_crop must be in [0,1]")
            self.rho.fill_(rho)

    def forward(self, x: Tensor) -> Tensor:

        u = self.basis.to(dtype=x.dtype)
        return self._project(x, u)

    def _project(self, x: Tensor, u: Tensor) -> Tensor:
        coordinates = torch.einsum("dr,bdhw->brhw", u, x)
        return x - self.rho * torch.einsum("dr,brhw->bdhw", u, coordinates)

    @torch.no_grad()
    def fold_into(self, adapter: nn.Conv2d) -> None:

        if adapter.kernel_size != (1, 1) or adapter.in_channels > self.basis.shape[0]:
            raise ValueError("Expected a matching linear 1x1 channel adapter")
        if adapter.in_channels < self.basis.shape[0] and self.basis[adapter.in_channels:].abs().max().item() > 1e-8:
            raise ValueError("A prefix adapter requires a prefix-fitted position subspace")
        w = adapter.weight[:, :, 0, 0]
        basis = self.basis[:adapter.in_channels]
        w.sub_(self.rho * (w @ basis) @ basis.T)
        self.basis.zero_()
        self.rank.zero_()


class ConvGRUCell(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gates = nn.Conv2d(2 * dim, 2 * dim, 3, padding=1)
        self.candidate = nn.Conv2d(2 * dim, dim, 3, padding=1)

    def forward(self, x: Tensor, h: Tensor) -> Tensor:
        z, r = self.gates(torch.cat((x, h), 1)).sigmoid().chunk(2, 1)
        candidate = self.candidate(torch.cat((x, r * h), 1)).tanh()
        return (1 - z) * h + z * candidate


class HeatmapDecoder(nn.Module):


    def __init__(self, dim: int, output_size: int):
        super().__init__()
        channels = (dim, 64, 32, 16)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU())
            for a, b in zip(channels, channels[1:])
        ])
        self.classifier = nn.Conv2d(16, 1, 1)
        self.output_size = output_size

    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        logits = self.classifier(x)
        if logits.shape[-2:] != (self.output_size, self.output_size):
            logits = F.interpolate(logits, (self.output_size, self.output_size), mode="bilinear", align_corners=False)
        return logits


class MorphologyBranch(nn.Module):


    def __init__(self, config: MorphologyConfig | None = None, *, _load_pretrained: bool = True, **kwargs):
        super().__init__()
        if config is not None and kwargs:
            raise ValueError("Pass MorphologyConfig or keyword arguments, not both")
        self.config = config or MorphologyConfig(**kwargs)
        cfg = self.config
        if cfg.frames not in (1, 2, 4, 6, 7) or cfg.frame_chunk < 1:
            raise ValueError("Use 1/2/4/6/7 causal frames and positive frame_chunk")
        if cfg.backend != "vssd" and cfg.image_size % 14:
            raise ValueError("Patch-14 encoders require a multiple-of-14 input")
        if cfg.franca_position not in ("raw", "official"):
            raise ValueError("franca_position must be raw or official")
        if cfg.backend == "franca":
            self.encoder = FrancaRawEncoder(cfg, pretrained=_load_pretrained)
        elif cfg.backend == "smoke":
            self.encoder = SmokePatchEncoder(cfg)
        elif cfg.backend in ("pe", "vssd", "dinov2"):
            from modules.encoders import build_transfer_encoder
            self.encoder = build_transfer_encoder(cfg, pretrained=_load_pretrained)
        else:
            raise ValueError("Unknown morphology backend")
        self.grid_side = getattr(self.encoder, "grid_size", cfg.image_size // 14)
        prefix = cfg.feature_prefix or self.encoder.dim
        if not 0 < prefix <= self.encoder.dim:
            raise ValueError("feature_prefix must lie within the raw feature dimension")
        self.position = CropPositionProjection(self.encoder.dim, cfg.rho_crop, cfg.position_rounds)
        self.adapter = nn.Conv2d(prefix, cfg.hidden_dim, 1)
        self.temporal = ConvGRUCell(cfg.hidden_dim)
        self.heatmap = HeatmapDecoder(cfg.hidden_dim, cfg.output_size)
        self.set_encoder_trainable(not cfg.frozen)

    def set_encoder_trainable(self, trainable: bool) -> None:
        self.config.frozen = not trainable
        self.encoder.requires_grad_(trainable)
        self.encoder.train(self.training and trainable)

    def freeze_encoder(self) -> None:
        self.set_encoder_trainable(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.config.frozen:
            self.encoder.eval()
        return self

    def encode_frames(self, frames: Tensor) -> Tensor:
        if frames.ndim != 5 or frames.shape[2] != 1 or frames.shape[1] < self.config.frames:
            raise ValueError("Expected enough chronological [B,T,1,H,W] frames")
        frames = frames[:, -self.config.frames:]
        batch, times = frames.shape[:2]
        flat = frames.reshape(batch * times, *frames.shape[2:])

        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.config.frozen):
            chunks = [self.encoder(x) for x in flat.split(self.config.frame_chunk)]
        return torch.cat(chunks).reshape(batch, times, self.encoder.dim, *chunks[0].shape[-2:])

    def decode_features(self, features: Tensor, valid: Tensor | None = None) -> dict[str, Tensor]:
        batch, times, dim, height, width = features.shape
        corrected = self.position(features.reshape(batch * times, dim, height, width))
        corrected = corrected[:, :self.adapter.in_channels]
        adapted = self.adapter(corrected).reshape(batch, times, self.config.hidden_dim, height, width)
        mask = None
        if valid is not None:
            valid = valid[:, -times:]
            mask = F.adaptive_avg_pool2d(valid.reshape(batch * times, 1, *valid.shape[-2:]).float(), (height, width))
            mask = (mask > .999).reshape(batch, times, 1, height, width)
        h = adapted.new_zeros(batch, self.config.hidden_dim, height, width)
        for time in range(times):
            update = self.temporal(adapted[:, time], h)
            h = update if mask is None else torch.where(mask[:, time], update, h)
        logits = self.heatmap(h)[:, 0]
        return {"logits": logits, "features": h}

    def forward(self, frames: Tensor, valid: Tensor | None = None) -> dict[str, Tensor]:
        from modules.feature_cache import encode_with_cache
        return self.decode_features(encode_with_cache(self, frames), valid)

    def checkpoint_dict(self, **metadata) -> dict[str, Any]:
        research = self.config.backend != "smoke"
        if self.config.backend in ("pe", "vssd", "dinov2"):
            from modules.encoders import BACKBONE_SOURCES
            provenance = {**BACKBONE_SOURCES[self.config.backend], "research_backend": True,
                          "loaded_source_revision": getattr(self.encoder,"source_revision",None)}
        else:
            provenance = {"repo": FRANCA_REPO if research else None,
                          "weights": "LAION_518" if research else "random_smoke_only",
                          "url": FRANCA_CHECKPOINT_URL if research else None,
                          "official_rasa": self.config.franca_position == "official",
                          "raw_feature_key": "patch_token_rasa" if self.config.franca_position == "official" else "x_norm_patchtokens",
                          "research_backend": research}
        return {"format": "pclf-morphology-v1", "config": asdict(self.config), "model": self.state_dict(),
                "provenance": provenance, **metadata}

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, frozen: bool = True, map_location="cpu", repo: str | None = None):
        saved = torch.load(path, map_location=map_location, weights_only=True)
        if saved.get("format") != "pclf-morphology-v1":
            raise ValueError("Expected a full PCLF morphology checkpoint, not the official backbone checkpoint")
        cfg = MorphologyConfig(**saved["config"])
        if repo is not None:
            cfg.repo = repo
        elif cfg.repo and not Path(cfg.repo).is_dir():
            cfg.repo = None

        model = cls(cfg, _load_pretrained=False)
        model.load_state_dict(saved["model"], strict=True)
        model.bounded_upstream=bool(saved.get("bounded_upstream") or cfg.backend=="smoke")
        model.set_encoder_trainable(not frozen)
        return model


class NestedPrototypeHeads(nn.Module):


    def __init__(self, prefix_dims=(128, 256, 512, 1024), prototypes=(64, 128, 256, 512)):
        super().__init__()
        self.prefix_dims = tuple(prefix_dims)
        if len(prefix_dims) != len(prototypes) or any(b <= a for a, b in zip(prefix_dims, prefix_dims[1:])):
            raise ValueError("Nested dimensions must strictly increase and match prototype counts")
        if any(b <= a for a, b in zip(prototypes, prototypes[1:])):
            raise ValueError("Prototype counts must strictly increase")
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, count, bias=False))
            for dim, count in zip(prefix_dims, prototypes)
        ])

    def forward(self, tokens: Tensor) -> list[Tensor]:
        if tokens.shape[-1] != self.prefix_dims[-1]:
            raise ValueError("The largest prefix must cover the complete encoder feature dimension")
        return [head(tokens[..., :dim]) for dim, head in zip(self.prefix_dims, self.heads)]


@torch.no_grad()
def sinkhorn_targets(logits: Tensor, temperature=.04, iterations=10) -> Tensor:

    if logits.ndim != 2 or logits.shape[0] < 2:
        raise ValueError("Sinkhorn requires at least two valid patch tokens")
    scores = logits.float() / temperature

    log_q = scores.T - torch.logsumexp(scores.flatten(), 0)
    prototypes, count = log_q.shape
    for _ in range(iterations):
        log_q = log_q - torch.logsumexp(log_q, 1, keepdim=True) - torch.tensor(float(prototypes), device=log_q.device).log()
        log_q = log_q - torch.logsumexp(log_q, 0, keepdim=True) - torch.tensor(float(count), device=log_q.device).log()
    q = (log_q + torch.tensor(float(count), device=log_q.device).log()).exp().T
    return q / q.sum(-1, keepdim=True)


def nested_consistency_loss(student: list[Tensor], teacher: list[Tensor], *, student_temperature=.1, teacher_temperature=.04,
                            teacher_index: Tensor | None = None) -> Tensor:
    if len(student) != len(teacher) or not student:
        raise ValueError("Student and teacher must expose the same nested levels")
    losses = []
    for s, t in zip(student, teacher):
        targets = sinkhorn_targets(t.detach(), teacher_temperature)
        if teacher_index is not None:


            targets = targets[teacher_index]
        losses.append(-(targets * F.log_softmax(s.float() / student_temperature, -1)).sum(-1).mean())
    return torch.stack(losses).mean()


@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, momentum: float = .996) -> None:
    if not 0 <= momentum <= 1:
        raise ValueError("EMA momentum must be in [0,1]")
    source = dict(student.named_parameters())
    for name, parameter in teacher.named_parameters():
        parameter.mul_(momentum).add_(source[name], alpha=1 - momentum)
    source_buffers = dict(student.named_buffers())
    for name, buffer in teacher.named_buffers():
        buffer.copy_(source_buffers[name])


def make_teacher(module: nn.Module) -> nn.Module:
    return deepcopy(module).eval().requires_grad_(False)


def center_nll(logits: Tensor, target: Tensor, inside: Tensor) -> Tensor:

    height, width = logits.shape[-2:]
    mask = inside.bool() & (target[:, 0] >= 0) & (target[:, 0] < width) & (target[:, 1] >= 0) & (target[:, 1] < height)
    if not mask.any():
        return logits.sum() * 0
    index = target[mask, 1].long() * width + target[mask, 0].long()
    return F.cross_entropy(logits[mask].flatten(1), index)

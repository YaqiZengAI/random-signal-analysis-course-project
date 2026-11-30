from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import os
from pathlib import Path

import torch

from modules.checkpoint import atomic_save


_batch = ContextVar("pclf_unaugmented_batch", default=None)


def tensor_digest(tensor):

    cpu = tensor.detach().contiguous().reshape(-1).cpu().view(torch.uint8)
    return hashlib.sha256(memoryview(cpu.numpy())).hexdigest()


@contextmanager
def feature_batch(frames, keys, source_hashes):

    binding = (frames, keys, source_hashes) if keys is not None and source_hashes is not None else None
    token = _batch.set(binding)
    try:
        yield
    finally:
        _batch.reset(token)


@lru_cache(maxsize=1)
def _implementation_digest():
    h = hashlib.sha256()
    for name in ("feature_cache.py", "morphology.py", "encoders.py"):
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


def _encoder_digest(branch):


    tensors = (*branch.encoder.named_parameters(), *branch.encoder.named_buffers())
    versions = tuple((id(t), t._version, t.dtype, t.device) for _, t in tensors)
    known = getattr(branch, "_frozen_feature_digest", None)
    if known is not None and known[0] == versions:
        return known[1]
    h = hashlib.sha256()
    for name, t in tensors:
        h.update(repr((name, tuple(t.shape), t.dtype, tensor_digest(t))).encode())
    digest = h.hexdigest()
    branch._frozen_feature_digest = (versions, digest)
    return digest


def encode_with_cache(branch, frames):
    root = os.environ.get("PCLF_FEATURE_CACHE")
    batch = _batch.get()
    cfg = branch.config
    if (not root or batch is None or frames is not batch[0] or not cfg.frozen
            or branch.encoder.training or frames.requires_grad or frames.dtype != torch.float32
            or torch.is_autocast_enabled(frames.device.type) or frames.ndim != 5
            or frames.shape[1] < cfg.frames or (len(frames) > 1 and cfg.frames % cfg.frame_chunk)):
        return branch.encode_frames(frames)
    if any(p.requires_grad or torch.is_inference(p) for p in branch.encoder.parameters()):
        return branch.encode_frames(frames)
    if any(torch.is_inference(b) for b in branch.encoder.buffers()):
        return branch.encode_frames(frames)
    _, keys, original = batch
    if len(frames) != len(keys) or len(keys) != len(original):
        raise ValueError("Mismatched batch and source keys")
    if not all(isinstance(k,str) and k for k in keys):
        return branch.encode_frames(frames)


    digests = [tensor_digest(sample) for sample in frames]
    if digests != list(original):
        return branch.encode_frames(frames)
    if frames.device.type == "cuda":
        hardware = (torch.cuda.get_device_name(frames.device), torch.version.cuda,
                    torch.backends.cudnn.version(), torch.backends.cudnn.allow_tf32,
                    torch.backends.cuda.matmul.allow_tf32)
    else:
        hardware = (frames.device.type, torch.get_num_threads(), torch.backends.mkldnn.enabled)
    signature = (_implementation_digest(), _encoder_digest(branch), torch.__version__, hardware,
                 torch.get_float32_matmul_precision(), cfg.backend, cfg.franca_position,
                 getattr(branch.encoder, "source_revision", None), cfg.image_size, cfg.frames,
                 cfg.frame_chunk, tuple(frames.shape[1:]), torch.backends.cudnn.deterministic,
                 torch.backends.cudnn.benchmark, torch.are_deterministic_algorithms_enabled())
    folder = Path(root) / hashlib.sha256(repr(signature).encode()).hexdigest()
    out = []
    for i, key in enumerate(keys):
        path = folder / (hashlib.sha256(repr((key, digests[i])).encode()).hexdigest() + ".pt")
        if path.is_file():
            features = torch.load(path, map_location="cpu", weights_only=True)
            if features.dtype != torch.float32 or features.shape[:3] != (1,cfg.frames,branch.encoder.dim):
                raise ValueError(f"Incompatible frozen encoder entry {path}")
            features = features.to(frames.device)
        else:
            features = branch.encode_frames(frames[i:i+1])
            if features.dtype != torch.float32:
                return branch.encode_frames(frames)
            atomic_save(features.detach().cpu().contiguous(), path)
        out.append(features)
    return torch.cat(out)

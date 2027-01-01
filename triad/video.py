"""Frame sampling and resizing with the arithmetic of qwen-vl-utils 0.0.14.

Frames are resized here, so the processor must be called with do_resize=False.
"""
import math


def _round_by(n, f):
    return round(n / f) * f


def _ceil_by(n, f):
    return math.ceil(n / f) * f


def _floor_by(n, f):
    return math.floor(n / f) * f


def smart_resize(h, w, factor, min_pixels, max_pixels):
    if max(h, w) / min(h, w) > 200:
        raise ValueError("aspect ratio > 200")
    hb, wb = max(factor, _round_by(h, factor)), max(factor, _round_by(w, factor))
    if hb * wb > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        hb, wb = _floor_by(h / beta, factor), _floor_by(w / beta, factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = _ceil_by(h * beta, factor), _ceil_by(w * beta, factor)
    return hb, wb


def smart_nframes(total, vfps, fps, max_frames=None, min_frames=4):
    lo = _ceil_by(min_frames, 2)
    hi = _floor_by(max_frames if max_frames is not None else min(768, total), 2)
    n = min(min(max(total / vfps * fps, lo), hi), total)
    n = _floor_by(n, 2)
    if not (2 <= n <= total):
        raise ValueError(f"nframes should be in [2, {total}], got {n}")
    return int(n)


def load_video_qvu(path, fps, factor, min_tokens, total_tokens, max_frames=None, max_pixels=None):
    """Video -> (float frames [T, 3, H, W] in 0..255, metadata for the processor)."""
    import decord
    import torch
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF
    vr = decord.VideoReader(path)
    total, vfps = len(vr), float(vr.get_avg_fps())
    n = smart_nframes(total, vfps, fps, max_frames)
    idx = torch.linspace(0, total - 1, n).round().long().tolist()
    video = torch.from_numpy(vr.get_batch(idx).asnumpy()).permute(0, 3, 1, 2)
    t, _, h, w = video.shape
    min_pixels, total_pixels = min_tokens * factor * factor, total_tokens * factor * factor
    mp = max(min(768 * factor * factor, total_pixels / t * 2), int(min_pixels * 1.05))
    if max_pixels is not None:
        mp = min(max_pixels, mp)
    rh, rw = smart_resize(h, w, factor, min_pixels, mp)
    video = TF.resize(video, [rh, rw], interpolation=InterpolationMode.BICUBIC, antialias=True).float()
    return video, dict(fps=vfps, frames_indices=list(idx), total_num_frames=total, video_backend="decord")


def vision_factor(processor):
    vp = getattr(processor, "video_processor", None)
    if vp is not None and getattr(vp, "patch_size", None) and getattr(vp, "merge_size", None):
        return int(vp.patch_size) * int(vp.merge_size)
    ip = processor.image_processor
    return int(ip.patch_size) * int(ip.merge_size)

"""Fine-tune only the original SAM ViT-H mask decoder, without downloads.

Examples (run in the environment containing the original segment_anything):
  python train_sam.py precompute --manifest /data/manifest.json \
      --checkpoint /weights/sam_vit_h.pth --output /runs/sam --device cuda:1
  python train_sam.py train --manifest /data/manifest.json \
      --checkpoint /weights/sam_vit_h.pth --output /runs/sam --device cuda:1
  python train_sam.py train ... --resume /runs/sam/checkpoint.pth

GT-derived prompts are supervised-training/offline-dev inputs, not an inference
grounder. Dev metrics are reported separately for exact and fixed-jitter boxes.
Pure manifest, sampling and prompt contracts do not require torch or SAM.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import socket
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image


CACHE_VERSION = "original-sam-vit-h-rgb256-resize1024-preprocess-fp16-v1"
IMAGE_SIZE = 256


def file_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode("utf-8")).hexdigest()


def checkpoint_fingerprint(checkpoint: Path, manifest: dict, encoder_amp: bool = False) -> str:
    """Hash checkpoint contents, not its filename, timestamp, or file size."""
    return stable_hash({"version": CACHE_VERSION,
                        "checkpoint_sha256": file_fingerprint(checkpoint),
                        "manifest": manifest, "encoder_amp": encoder_amp})


def load_manifest(path: Path) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("episodes"), list):
        raise ValueError("Manifest must contain an episodes list")
    seen = set()
    normalized = []
    for episode in manifest["episodes"]:
        if not isinstance(episode, dict):
            raise ValueError("Each episode must be an object")
        for key in ("id", "item", "frames_dir", "masks_dir"):
            if not isinstance(episode.get(key), str) or not episode[key].strip():
                raise ValueError(f"Episode {key} must be a nonempty string")
        if episode["id"] in seen:
            raise ValueError(f"Duplicate episode id: {episode['id']}")
        seen.add(episode["id"])
        if episode.get("split") not in ("train", "dev"):
            raise ValueError("Episode split must be train or dev")
        count = episode.get("frame_count")
        if type(count) is not int or count < 1:
            raise ValueError("frame_count must be a positive integer")
        entry = {key: episode[key] for key in
                 ("id", "split", "item", "frames_dir", "masks_dir", "frame_count")}
        for key in ("frames_dir", "masks_dir"):
            folder = Path(entry[key])
            if not folder.is_absolute():
                raise ValueError(f"{key} must be absolute: {folder}")
            if not folder.is_dir():
                raise ValueError(f"Missing directory: {folder}")
            entry[key] = str(folder.resolve())
        normalized.append(entry)
    # Two ids may not disguise the same episode, including across splits.
    for key in ("frames_dir", "masks_dir"):
        paths = [os.path.normcase(e[key]) for e in normalized]
        if len(paths) != len(set(paths)):
            raise ValueError(f"Episodes must not share {key} (possible split leakage)")
    return {"episodes": sorted(normalized, key=lambda e: e["id"])}


def filter_split(manifest: dict, split: str) -> list[dict]:
    if split not in ("train", "dev"):
        raise ValueError("Only train and dev splits are supported")
    return [episode for episode in manifest["episodes"] if episode["split"] == split]


def read_mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        mask = np.asarray(image)
    if mask.shape != (IMAGE_SIZE, IMAGE_SIZE) or not np.isin(mask, [0, 255]).all():
        raise ValueError(f"Expected 256x256 single-channel 0/255 mask: {path}")
    return mask == 255


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"Expected 256x256 RGB PNG: {path}")
        return np.array(image)


def mask_bbox(mask: np.ndarray) -> np.ndarray:
    """Return half-open XYXY bounds; the last foreground pixel is included."""
    if mask.ndim != 2:
        raise ValueError("Mask must be two-dimensional")
    ys, xs = np.nonzero(mask)
    if not xs.size:
        raise ValueError("Cannot prompt an empty mask")
    return np.asarray([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1],
                      dtype=np.float32)


def jitter_box(box: np.ndarray, shape: tuple[int, int], rng: np.random.Generator,
               fraction: float = 0.1) -> np.ndarray:
    if not 0 <= fraction <= 0.1:
        raise ValueError("Box jitter must be between 0 and 0.1")
    height, width = shape
    box = np.asarray(box, dtype=np.float32)
    if (box.shape != (4,) or not np.isfinite(box).all() or
            not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)):
        raise ValueError("Invalid half-open box")
    extent = box[2:] - box[:2]
    result = box + rng.uniform(-fraction, fraction, 4) * np.tile(extent, 2)
    result[[0, 2]] = np.clip(result[[0, 2]], 0, width)
    result[[1, 3]] = np.clip(result[[1, 3]], 0, height)
    return result.astype(np.float32)


def mask_prompts(mask: np.ndarray, rng: np.random.Generator, jitter: float = 0.1,
                 negative: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target_box = mask_bbox(mask)
    box = jitter_box(target_box, mask.shape, rng, jitter)
    ys, xs = np.nonzero(mask)
    index = int(rng.integers(len(xs)))
    points = [[float(xs[index]), float(ys[index])]]
    labels = [1]
    if negative:
        # Search only a narrow neighborhood of the real target, never the GT.
        margin = np.maximum(2, np.ceil((target_box[2:] - target_box[:2]) * 0.1)).astype(int)
        left, top = np.maximum(0, target_box[:2].astype(int) - margin)
        right, bottom = np.minimum(mask.shape[::-1], target_box[2:].astype(int) + margin)
        ny, nx = np.nonzero(~mask[top:bottom, left:right].astype(bool))
        if len(nx):
            index = int(rng.integers(len(nx)))
            points.append([float(nx[index] + left), float(ny[index] + top)])
            labels.append(0)
    return box, np.asarray(points, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def phase_sample(visible: list[int], frame_count: int, maximum: int,
                 rng: np.random.Generator) -> list[int]:
    """Balance early/middle/late chronological thirds among visible frames."""
    if maximum < 1 or frame_count < 1:
        raise ValueError("Frame counts and limits must be positive")
    if len(set(visible)) != len(visible) or any(i < 0 or i >= frame_count for i in visible):
        raise ValueError("Visible frame indices must be unique and in range")
    bins = [[i for i in visible if min(2, i * 3 // frame_count) == phase]
            for phase in range(3)]
    bins = [list(rng.permutation(values)) for values in bins]
    selected = []
    while len(selected) < min(maximum, len(visible)):
        for values in bins:
            if values and len(selected) < maximum:
                selected.append(int(values.pop()))
    return sorted(selected)


@dataclass(frozen=True)
class Frame:
    episode: str
    item: str
    split: str
    index: int
    rgb: Path
    mask: Path
    rgb_sha256: str
    mask_sha256: str

    def identity(self) -> dict:
        return {"episode": self.episode, "index": self.index,
                "rgb_sha256": self.rgb_sha256}


def select_frames(manifest: dict, split: str, maximum: int, seed: int) -> list[Frame]:
    frames = []
    for episode in filter_split(manifest, split):
        visible = []
        for index in range(episode["frame_count"]):
            name = f"{index:06d}.png"
            rgb, mask = Path(episode["frames_dir"]) / name, Path(episode["masks_dir"]) / name
            if not rgb.is_file():
                raise ValueError(f"Missing RGB frame: {rgb}")
            if read_mask(mask).any():
                visible.append(index)
        rng = np.random.default_rng(int(stable_hash([seed, episode["id"], split])[:16], 16))
        for index in phase_sample(visible, episode["frame_count"], maximum, rng):
            name = f"{index:06d}.png"
            rgb, mask = Path(episode["frames_dir"]) / name, Path(episode["masks_dir"]) / name
            frames.append(Frame(episode["id"], episode["item"], split, index, rgb, mask,
                                file_fingerprint(rgb), file_fingerprint(mask)))
        if not visible:
            print(f"Skipping {split} episode {episode['id']}: no visible target", flush=True)
    return frames


class BalancedSampler:
    """Uniform item, then episode, then selected frame, with replacement."""

    def __init__(self, frames: list[Frame]):
        self.groups: dict[str, dict[str, list[Frame]]] = {}
        for frame in frames:
            if frame.split != "train":
                raise ValueError("Training sampler accepts train frames only")
            self.groups.setdefault(frame.item, {}).setdefault(frame.episode, []).append(frame)
        if not self.groups:
            raise ValueError("No visible training frames")
        self.items = sorted(self.groups)

    def sample(self, rng: np.random.Generator) -> Frame:
        item = self.items[int(rng.integers(len(self.items)))]
        episodes = sorted(self.groups[item])
        frames = self.groups[item][episodes[int(rng.integers(len(episodes)))]]
        return frames[int(rng.integers(len(frames)))]


def episode_macro(scores: dict[str, list[float]]) -> tuple[float, dict[str, float]]:
    if not scores or any(not values for values in scores.values()):
        raise ValueError("Validation requires visible dev frames")
    per_episode = {key: float(np.mean(values)) for key, values in sorted(scores.items())}
    return float(np.mean(list(per_episode.values()))), per_episode


@contextmanager
def exclusive_lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ".train_sam.lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(f"Run/cache locked: {path}. Check the owner before removing a stale lock.") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "host": socket.gethostname()}, stream)
        yield
    finally:
        path.unlink(missing_ok=True)


def atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def save_json(path: Path, value: Any) -> None:
    data = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode("utf-8")
    atomic_write(path, lambda stream: stream.write(data))


def save_status(output: Path, stage: str, **fields) -> None:
    save_json(output / "status.json", {"stage": stage, "updated_unix": time.time(), **fields})


def validate_output_paths(output: Path, cache: Path, checkpoint: Path,
                          manifest_path: Path, manifest: dict) -> None:
    sources = [Path(e[key]).resolve() for e in manifest["episodes"]
               for key in ("frames_dir", "masks_dir")]
    for destination in (output, cache):
        if destination == checkpoint.parent or checkpoint.is_relative_to(destination):
            raise ValueError("Output/cache must be separate from original weights")
        if manifest_path.is_relative_to(destination):
            raise ValueError("Output/cache must be separate from the input manifest")
        for source in sources:
            if destination.is_relative_to(source) or source.is_relative_to(destination):
                raise ValueError("Output/cache must be separate from RGB/mask directories")
    if cache == output:
        raise ValueError("Cache must be a distinct directory (default: output/embeddings)")


class InterruptedRun(Exception):
    pass


class StopRequest:
    def __init__(self):
        self.requested = False
        self.previous = {}

    def handle(self, signum, frame):
        self.requested = True

    def check(self):
        if self.requested:
            raise InterruptedRun()

    def __enter__(self):
        for sig in (signal.SIGTERM, signal.SIGINT):
            self.previous[sig] = signal.signal(sig, self.handle)
        return self

    def __exit__(self, *args):
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)


class EmbeddingCache:
    def __init__(self, root: Path, fingerprint: str, torch):
        self.root = root / fingerprint
        self.fingerprint = fingerprint
        self.torch = torch

    def metadata(self, frame: Frame) -> dict:
        return {"fingerprint": self.fingerprint, "frame": frame.identity(),
                "input_size": [1024, 1024], "original_size": [256, 256]}

    def path(self, frame: Frame) -> Path:
        return self.root / (stable_hash(frame.identity()) + ".pt")

    def load(self, frame: Frame):
        path = self.path(frame)
        if not path.exists():
            return None
        try:
            record = self.torch.load(path, map_location="cpu", weights_only=True)
            embedding = record["embedding"]
            if (record["metadata"] == self.metadata(frame) and
                    isinstance(embedding, self.torch.Tensor) and
                    embedding.shape == (1, 256, 64, 64) and
                    embedding.dtype == self.torch.float16 and
                    self.torch.isfinite(embedding).all().item()):
                return embedding
        except (OSError, RuntimeError, ValueError, EOFError, KeyError, TypeError):
            pass
        raise ValueError(f"Invalid cache entry, remove and precompute again: {path}")

    def precompute(self, frames, sam, transform, device, amp, stop, progress=None):
        torch = self.torch
        with exclusive_lock(self.root):
            for index, frame in enumerate(frames):
                stop.check()
                if self.load(frame) is not None:
                    if progress:
                        progress(index + 1, len(frames))
                    continue
                if file_fingerprint(frame.rgb) != frame.rgb_sha256:
                    raise ValueError(f"RGB changed during run: {frame.rgb}")
                # Encode 1024px, not the tempting but incompatible 256px input.
                image = transform.apply_image(read_rgb(frame.rgb))
                tensor = torch.as_tensor(image, device=device).permute(2, 0, 1).contiguous()[None]
                with torch.no_grad(), torch.autocast(device_type=device.type, enabled=amp):
                    embedding = sam.image_encoder(sam.preprocess(tensor))
                record = {"metadata": self.metadata(frame),
                          "embedding": embedding.detach().to(device="cpu", dtype=torch.float16)}
                atomic_write(self.path(frame), lambda stream: torch.save(record, stream))
                print(f"cache {index + 1}/{len(frames)} {frame.episode}/{frame.index:06d}", flush=True)
                if progress:
                    progress(index + 1, len(frames))
            stop.check()


def decode(sam, cache, frame, mask, rng, jitter, negative, transform, device, amp, torch):
    embedding = cache.load(frame)
    if embedding is None:
        raise ValueError(f"Missing embedding: {cache.path(frame)}; run precompute")
    box, coords, labels = mask_prompts(mask, rng, jitter, negative)
    boxes = torch.as_tensor(transform.apply_boxes(box[None], mask.shape),
                            dtype=torch.float32, device=device)
    points = (torch.as_tensor(transform.apply_coords(coords, mask.shape),
                              dtype=torch.float32, device=device)[None],
              torch.as_tensor(labels, dtype=torch.int64, device=device)[None])
    with torch.autocast(device_type=device.type, enabled=amp):
        with torch.no_grad():
            sparse, dense = sam.prompt_encoder(points=points, boxes=boxes, masks=None)
            positional = sam.prompt_encoder.get_dense_pe()
        low_res, quality = sam.mask_decoder(
            image_embeddings=embedding.to(device=device, dtype=sparse.dtype),
            image_pe=positional, sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense, multimask_output=False)
    # Losses and the threshold are defined on original-size logits, never masks.
    logits = sam.postprocess_masks(low_res.float(), (1024, 1024), mask.shape)
    return logits, quality.float()


def segmentation_loss(logits, quality, target, iou_weight, torch):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    probability = logits.sigmoid()
    axes = (1, 2, 3)
    dice = 1 - ((2 * (probability * target).sum(axes) + 1) /
                (probability.sum(axes) + target.sum(axes) + 1)).mean()
    with torch.no_grad():
        predicted, truth = logits > 0, target > 0
        intersection = (predicted & truth).sum(axes).float()
        union = (predicted | truth).sum(axes).float()
        actual_iou = torch.where(union > 0, intersection / union.clamp_min(1),
                                 torch.ones_like(union))
    iou_mse = torch.nn.functional.mse_loss(quality.reshape(-1), actual_iou.detach())
    return bce + dice + iou_weight * iou_mse, (bce, dice, iou_mse)


def validate(sam, frames, cache, transform, device, amp, negative, seed, stop, torch):
    if not frames or any(frame.split != "dev" for frame in frames):
        raise ValueError("Validation accepts visible dev frames only")
    sam.mask_decoder.eval()
    panels = {}
    try:
        with torch.no_grad():
            for panel, jitter in (("exact", 0.0), ("fixed_jitter", 0.1)):
                scores: dict[str, list[float]] = {}
                for frame in frames:
                    stop.check()
                    # Reset per frame/panel, independent of training RNG and step.
                    frame_seed = int(stable_hash([seed, frame.episode, frame.index])[:16], 16)
                    mask = read_mask(frame.mask)
                    logits, _ = decode(sam, cache, frame, mask,
                                       np.random.default_rng(frame_seed), jitter, negative,
                                       transform, device, amp, torch)
                    prediction = logits[0, 0].cpu().numpy() > 0
                    intersection = np.logical_and(prediction, mask).sum()
                    union = np.logical_or(prediction, mask).sum()
                    scores.setdefault(frame.episode, []).append(float(intersection / max(1, union)))
                macro, episodes = episode_macro(scores)
                panels[panel] = {"episode_macro_iou": macro, "per_episode_iou": episodes}
    finally:
        sam.mask_decoder.train()
    return panels


def capture_rng(rng, device, torch):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "sampler": rng.bit_generator.state, "torch_cpu": torch.get_rng_state(),
            "torch_device": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, rng, device, torch):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    rng.bit_generator.state = state["sampler"]
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda" and state["torch_device"] is not None:
        torch.cuda.set_rng_state(state["torch_device"], device)


def save_training(output, sam, optimizer, scaler, rng, device, step, best,
                  validated_step, contract, torch):
    # CPU copies keep serialized checkpoints independent of a physical GPU index.
    weights = {key: value.detach().cpu() for key, value in sam.state_dict().items()}
    state = {"format_version": 1, "model": weights, "optimizer": optimizer.state_dict(),
             "scaler": scaler.state_dict(), "rng": capture_rng(rng, device, torch),
             "step": step, "best": best, "validated_step": validated_step,
             "contract": contract}
    atomic_write(output / "last.pth", lambda stream: torch.save(weights, stream))
    atomic_write(output / "checkpoint.pth", lambda stream: torch.save(state, stream))
    print(f"saved step={step} last.pth and checkpoint.pth", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("precompute", "train"), nargs="?", default="train")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", "--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--validate-every", type=int, default=100)
    parser.add_argument("--max-frames-per-episode", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--box-jitter", type=float, default=0.1)
    parser.add_argument("--iou-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--negative-point", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", type=Path, help="Trusted local full training checkpoint, not last.pth")
    parser.add_argument("--smoke2steps", action="store_true",
                        help="Two decoder steps; at most two frames per episode (still full ViT-H)")
    args = parser.parse_args(argv)
    if args.smoke2steps:
        args.max_steps, args.validate_every = 2, 2
        args.max_frames_per_episode = min(2, args.max_frames_per_episode)
    if min(args.max_steps, args.validate_every, args.max_frames_per_episode) < 1:
        parser.error("Steps, validation interval and frame limit must be positive")
    if (not np.isfinite(args.lr) or args.lr <= 0 or not np.isfinite(args.iou_weight)
            or args.iou_weight < 0 or not 0 <= args.box_jitter <= 0.1 or args.seed < 0):
        parser.error("Require lr>0, iou-weight>=0, 0<=box-jitter<=0.1 and seed>=0")
    if args.command == "precompute" and args.resume:
        parser.error("--resume is only valid for train")
    return args


def run(args) -> int:
    import torch
    from segment_anything import sam_model_registry
    from segment_anything.utils.transforms import ResizeLongestSide

    output = args.output.resolve()
    checkpoint = args.checkpoint.resolve(strict=True)
    manifest_path = args.manifest.resolve(strict=True)
    cache_dir = (args.cache_dir or output / "embeddings").resolve()
    manifest = load_manifest(manifest_path)
    validate_output_paths(output, cache_dir, checkpoint, manifest_path, manifest)
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use an explicit CUDA device (e.g. cuda:1), or cpu for testing")
    if device.type == "cuda":
        if device.index is None:
            raise ValueError("Specify an explicit CUDA index, e.g. --device cuda:1")
        if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
            raise ValueError(f"Unavailable device: {device}")
        torch.cuda.set_device(device)
    amp = args.amp and device.type == "cuda"
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32))
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(args.seed)
    with exclusive_lock(output), StopRequest() as stop:
        if args.command == "train" and not args.resume and any(
                (output / name).exists() for name in ("checkpoint.pth", "last.pth", "best.pth")):
            raise ValueError("Output already contains weights; use --resume or a new output directory")
        save_status(output, "selecting", device=str(device), step=0)
        train_frames = select_frames(manifest, "train", args.max_frames_per_episode, args.seed)
        dev_frames = select_frames(manifest, "dev", args.max_frames_per_episode, args.seed)
        if not train_frames or not dev_frames:
            raise ValueError("Both train and dev must contain visible selected frames")
        frames = train_frames + dev_frames
        fingerprint = checkpoint_fingerprint(checkpoint, manifest, amp)
        selection = [{**frame.identity(), "item": frame.item, "split": frame.split,
                      "mask_sha256": frame.mask_sha256} for frame in frames]
        contract = {"fingerprint": fingerprint, "selection_sha256": stable_hash(selection),
                    "seed": args.seed, "lr": args.lr, "box_jitter": args.box_jitter,
                    "negative_point": args.negative_point, "iou_weight": args.iou_weight,
                    "max_frames_per_episode": args.max_frames_per_episode, "amp": amp,
                    "best_metric": "fixed_jitter.episode_macro_iou"}
        # Construct on CPU from local weights; this registry is original SAM, not SAM2.
        save_status(output, "loading_model", device=str(device), step=0)
        sam = sam_model_registry["vit_h"](checkpoint=str(checkpoint))
        sam.requires_grad_(False)
        sam.mask_decoder.requires_grad_(True)
        sam.eval()
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        step, best, validated_step = 0, -1.0, -1
        resume_state = None
        if args.resume:
            # Full RNG state contains Python/NumPy objects: only load a trusted local file.
            resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
            if resume_state.get("format_version") != 1 or resume_state.get("contract") != contract:
                raise ValueError("Resume contract differs (weights, manifest, selected data, or training settings)")
            sam.load_state_dict(resume_state["model"], strict=True)
            step, best = int(resume_state["step"]), float(resume_state["best"])
            validated_step = int(resume_state["validated_step"])
            if step < 0 or step > args.max_steps:
                raise ValueError("Resume step must lie in [0, --max-steps]")
        sam.to(device)
        optimizer = torch.optim.AdamW(sam.mask_decoder.parameters(), lr=args.lr, weight_decay=0.0)
        # Load optimizer only after moving the parameters, so its tensors follow --device.
        if resume_state is not None:
            optimizer.load_state_dict(resume_state["optimizer"])
            scaler.load_state_dict(resume_state["scaler"])
            restore_rng(resume_state["rng"], rng, device, torch)
            del resume_state
        transform = ResizeLongestSide(1024)
        cache = EmbeddingCache(cache_dir, fingerprint, torch)
        save_json(output / "selection.json", {"contract": contract, "frames": selection})
        print(f"device={device} amp={amp} train={len(train_frames)} dev={len(dev_frames)} "
              f"cache={cache.root}", flush=True)
        started = time.monotonic()

        def status(stage, **fields):
            save_status(output, stage, step=step, max_steps=args.max_steps,
                        best_fixed_jitter_iou=best if best >= 0 else None,
                        best_metric=contract["best_metric"], validated_step=validated_step,
                        device=str(device), train_frames=len(train_frames), dev_frames=len(dev_frames),
                        fingerprint=fingerprint, elapsed_seconds=time.monotonic() - started, **fields)

        try:
            status("precomputing", cached_frames=0, total_frames=len(frames))
            cache.precompute(frames, sam, transform, device, amp, stop,
                             lambda done, total: status("precomputing", cached_frames=done, total_frames=total))
            if args.command == "precompute":
                status("completed", command="precompute", cached_frames=len(frames))
                return 0
            # Frozen ViT-H no longer needs GPU memory once embeddings exist.
            sam.image_encoder.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            sam.mask_decoder.train()
            sampler = BalancedSampler(train_frames)
            while True:
                stop.check()
                # A signal may have arrived after an update but before its dev
                # pass. Persist this boundary so resume cannot skip best.pth.
                if validated_step != step and (
                        step == 0 or step % args.validate_every == 0 or step == args.max_steps):
                    status("baseline" if step == 0 else "validating")
                    metrics = validate(sam, dev_frames, cache, transform, device, amp,
                                       args.negative_point, args.seed, stop, torch)
                    save_json(output / f"dev_{step:06d}.json", {"step": step, **metrics})
                    score = metrics["fixed_jitter"]["episode_macro_iou"]
                    if score > best:
                        best = score
                        weights = {key: value.detach().cpu() for key, value in sam.state_dict().items()}
                        atomic_write(output / "best.pth", lambda stream: torch.save(weights, stream))
                        del weights
                    validated_step = step
                    save_training(output, sam, optimizer, scaler, rng, device, step, best,
                                  validated_step, contract, torch)
                    print(json.dumps({"step": step, "dev": metrics, "best_fixed_jitter_iou": best}), flush=True)
                if step >= args.max_steps:
                    break
                frame = sampler.sample(rng)
                mask = read_mask(frame.mask)
                optimizer.zero_grad(set_to_none=True)
                logits, quality = decode(sam, cache, frame, mask, rng, args.box_jitter,
                                         args.negative_point, transform, device, amp, torch)
                target = torch.as_tensor(mask, dtype=torch.float32, device=device)[None, None]
                loss, components = segmentation_loss(logits, quality, target, args.iou_weight, torch)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Nonfinite decoder loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(sam.mask_decoder.parameters(), 1.0)
                if not torch.isfinite(norm).item() and not amp:
                    raise FloatingPointError("Nonfinite decoder gradients")
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < old_scale:
                    print("AMP overflow: skipped update", flush=True)
                    continue
                step += 1
                print(json.dumps({"step": step, "loss": float(loss.detach()),
                                  **dict(zip(("bce", "dice", "iou_mse"),
                                             (float(c.detach()) for c in components)))}), flush=True)
                status("training", loss=float(loss.detach()))
            status("completed", command="train")
        except InterruptedRun:
            status("saving_on_signal")
            if args.command == "train":
                save_training(output, sam, optimizer, scaler, rng, device, step, best,
                              validated_step, contract, torch)
            print("Stop requested; completed work saved, lock released.", flush=True)
            status("stopped", reason="SIGTERM/SIGINT", resumable=args.command == "train")
            return 143
        except Exception as exc:
            status("failed", error=f"{type(exc).__name__}: {exc}")
            raise
    return 0


def main(argv=None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())

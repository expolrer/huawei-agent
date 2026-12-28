"""CPU-only contracts; no SAM installation, weights, GPU, or network required.

Run: python -B -m pytest -q -p no:cacheprovider mask_supervision/test_sam_contract.py
"""

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest


SPEC = importlib.util.spec_from_file_location("train_sam_contract_target", Path(__file__).with_name("train_sam.py"))
sam = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sam
SPEC.loader.exec_module(sam)


def test_bbox_half_open_includes_edges_and_single_pixel():
    mask = np.zeros((256, 256), dtype=bool)
    mask[255, 255] = True
    np.testing.assert_array_equal(sam.mask_bbox(mask), [255, 255, 256, 256])
    mask[0, 0] = True
    np.testing.assert_array_equal(sam.mask_bbox(mask), [0, 0, 256, 256])
    with pytest.raises(ValueError, match="empty"):
        sam.mask_bbox(np.zeros((256, 256), dtype=bool))


@pytest.mark.parametrize("kind", ["concave", "single", "full", "edge"])
def test_prompt_positivity_negative_and_box_validity(kind):
    mask = np.zeros((256, 256), dtype=bool)
    if kind == "concave":
        mask[70:150, 60:65] = True
        mask[145:150, 60:140] = True
    elif kind == "single":
        mask[255, 255] = True
    elif kind == "full":
        mask[:] = True
    else:
        mask[:90, :12] = True
    exact = sam.mask_bbox(mask)
    for seed in range(60):
        box, points, labels = sam.mask_prompts(mask, np.random.default_rng(seed))
        assert 0 <= box[0] < box[2] <= 256
        assert 0 <= box[1] < box[3] <= 256
        assert np.all(np.abs(box - exact) <= np.tile(exact[2:] - exact[:2], 2) * 0.1 + 1e-5)
        assert labels[0] == 1
        for (x, y), label in zip(points.astype(int), labels):
            assert 0 <= x < 256 and 0 <= y < 256
            assert bool(mask[y, x]) == bool(label)
        assert len(labels) == (1 if kind == "full" else 2)
        _, one_point, one_label = sam.mask_prompts(mask, np.random.default_rng(seed), negative=False)
        assert one_point.shape == (1, 2)
        np.testing.assert_array_equal(one_label, [1])


def test_exact_and_fixed_jitter_are_deterministic():
    mask = np.zeros((256, 256), bool)
    mask[23:73, 42:119] = True
    for jitter in (0, 0.1):
        first = sam.mask_prompts(mask, np.random.default_rng(15), jitter)
        second = sam.mask_prompts(mask, np.random.default_rng(15), jitter)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)
        if jitter == 0:
            np.testing.assert_array_equal(first[0], [42, 23, 119, 73])


@pytest.mark.parametrize("fraction", [-0.1, 0.1001, float("nan")])
def test_jitter_rejects_excess_or_invalid_fraction(fraction):
    with pytest.raises(ValueError):
        sam.jitter_box(np.array([0, 0, 10, 10]), (256, 256), np.random.default_rng(1), fraction)


@pytest.mark.parametrize("box", [[1, 1, 1, 2], [-1, 0, 10, 10], [0, 0, 257, 2], [0, 0, float("nan"), 2]])
def test_jitter_rejects_invalid_boxes(box):
    with pytest.raises(ValueError):
        sam.jitter_box(np.array(box), (256, 256), np.random.default_rng(1))


def test_phase_stratification_and_visibility():
    rng = np.random.default_rng(9)
    selected = sam.phase_sample(list(range(90)), 90, 12, rng)
    assert len(selected) == len(set(selected)) == 12
    assert [sum(i // 30 == phase for i in selected) for phase in range(3)] == [4, 4, 4]
    sparse = [0, 1, 65, 66, 67, 89]
    chosen = sam.phase_sample(sparse, 90, 5, np.random.default_rng(9))
    assert len(chosen) == 5 and set(chosen) <= set(sparse)
    assert sam.phase_sample([], 90, 12, rng) == []
    assert sam.phase_sample([89], 90, 12, rng) == [89]
    with pytest.raises(ValueError):
        sam.phase_sample([0, 0], 2, 1, rng)


def create_manifest(tmp_path):
    episodes = []
    for split in ("train", "dev"):
        rgb_dir, masks_dir = tmp_path / split / "rgb", tmp_path / split / "masks"
        rgb_dir.mkdir(parents=True)
        masks_dir.mkdir()
        for index in range(6):
            Image.new("RGB", (256, 256), (index, 40, 90)).save(rgb_dir / f"{index:06d}.png")
            mask = np.zeros((256, 256), dtype=np.uint8)
            if index % 2:
                mask[10:20, 30:50] = 255
            Image.fromarray(mask).save(masks_dir / f"{index:06d}.png")
        episodes.append({"id": split + "_episode", "split": split, "item": "cup",
                         "frames_dir": str(rgb_dir.resolve()), "masks_dir": str(masks_dir.resolve()),
                         "frame_count": 6})
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"episodes": episodes}), encoding="utf-8")
    return path


def test_manifest_split_filters_and_visible_selection(tmp_path):
    manifest = sam.load_manifest(create_manifest(tmp_path))
    assert [e["id"] for e in sam.filter_split(manifest, "train")] == ["train_episode"]
    assert [e["id"] for e in sam.filter_split(manifest, "dev")] == ["dev_episode"]
    with pytest.raises(ValueError):
        sam.filter_split(manifest, "test")
    train = sam.select_frames(manifest, "train", 12, 7)
    dev = sam.select_frames(manifest, "dev", 2, 7)
    assert [f.index for f in train] == [1, 3, 5]
    assert len(dev) == 2
    assert all(f.split == "dev" for f in dev)
    assert not {f.episode for f in train} & {f.episode for f in dev}
    assert dev == sam.select_frames(manifest, "dev", 2, 7)
    with pytest.raises(ValueError, match="train frames only"):
        sam.BalancedSampler(train + dev)


@pytest.mark.parametrize("change", ["split", "relative", "count", "duplicate", "leakage"])
def test_manifest_rejects_invalid_or_leaking_episodes(tmp_path, change):
    path = create_manifest(tmp_path)
    value = json.loads(path.read_text(encoding="utf-8"))
    first, second = value["episodes"]
    if change == "split":
        first["split"] = "test"
    elif change == "relative":
        first["frames_dir"] = "relative/path"
    elif change == "count":
        first["frame_count"] = True
    elif change == "duplicate":
        second["id"] = first["id"]
    else:
        second["frames_dir"] = first["frames_dir"]
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError):
        sam.load_manifest(path)


def test_mask_contract_rejects_non_binary_and_wrong_size(tmp_path):
    path = tmp_path / "bad.png"
    Image.fromarray(np.ones((256, 256), dtype=np.uint8)).save(path)
    with pytest.raises(ValueError, match="0/255"):
        sam.read_mask(path)
    Image.new("L", (128, 128), 255).save(path)
    with pytest.raises(ValueError, match="256x256"):
        sam.read_mask(path)


def make_frame(item, episode, index=0, split="train"):
    return sam.Frame(episode, item, split, index, Path("rgb"), Path("mask"), "rgb_hash", "mask_hash")


def test_training_is_class_balanced_not_frame_weighted():
    frames = [make_frame("many", "a", index) for index in range(100)]
    frames += [make_frame("many", "b"), make_frame("rare", "c")]
    sampler = sam.BalancedSampler(frames)
    rng = np.random.default_rng(22)
    samples = [sampler.sample(rng) for _ in range(10000)]
    rare = sum(frame.item == "rare" for frame in samples)
    assert 4700 < rare < 5300
    many_a = sum(frame.episode == "a" for frame in samples)
    many_b = sum(frame.episode == "b" for frame in samples)
    assert abs(many_a - many_b) < 350


def test_validation_is_episode_macro_not_frame_micro():
    macro, episodes = sam.episode_macro({"short": [1], "long": [0] * 12})
    assert macro == 0.5
    assert episodes == {"long": 0.0, "short": 1.0}


def test_checkpoint_fingerprint_tracks_contents_and_manifest(tmp_path):
    checkpoint = tmp_path / "weights.pth"
    checkpoint.write_bytes(b"checkpoint-one")
    manifest = {"episodes": [{"id": "a", "split": "train"}]}
    first = sam.checkpoint_fingerprint(checkpoint, manifest)
    moved = tmp_path / "renamed.pth"
    moved.write_bytes(checkpoint.read_bytes())
    assert sam.checkpoint_fingerprint(moved, manifest) == first
    checkpoint.write_bytes(b"checkpoint-two")  # Same byte count, different content.
    assert sam.checkpoint_fingerprint(checkpoint, manifest) != first
    moved_manifest = {"episodes": [{"id": "a", "split": "dev"}]}
    assert sam.checkpoint_fingerprint(moved, moved_manifest) != first
    assert sam.checkpoint_fingerprint(moved, json.loads(json.dumps(manifest))) == first


def test_cache_identity_tracks_frame_content_not_gt(tmp_path):
    cache = sam.EmbeddingCache(tmp_path, "fingerprint", None)
    frame = make_frame("cup", "episode")
    different_rgb = sam.Frame(frame.episode, frame.item, frame.split, frame.index,
                              frame.rgb, frame.mask, "changed", frame.mask_sha256)
    different_mask = sam.Frame(frame.episode, frame.item, frame.split, frame.index,
                               frame.rgb, frame.mask, frame.rgb_sha256, "changed")
    assert cache.path(frame) != cache.path(different_rgb)
    assert cache.path(frame) == cache.path(different_mask)
    assert cache.metadata(frame)["input_size"] == [1024, 1024]


def test_output_and_cache_cannot_overwrite_sources(tmp_path):
    manifest_path = create_manifest(tmp_path)
    manifest = sam.load_manifest(manifest_path)
    weights = tmp_path / "weights" / "sam.pth"
    output, cache = tmp_path / "run", tmp_path / "run" / "cache"
    sam.validate_output_paths(output, cache, weights, manifest_path, manifest)
    for bad in (weights.parent, tmp_path, Path(manifest["episodes"][0]["masks_dir"])):
        with pytest.raises(ValueError):
            sam.validate_output_paths(bad, cache, weights, manifest_path, manifest)


def test_exclusive_lock_and_atomic_failure_preserve_previous_file(tmp_path):
    with sam.exclusive_lock(tmp_path):
        with pytest.raises(RuntimeError, match="locked"):
            with sam.exclusive_lock(tmp_path):
                pytest.fail("Duplicate lock acquired")
    assert not (tmp_path / ".train_sam.lock").exists()
    path = tmp_path / "state"
    path.write_bytes(b"old")

    def broken_writer(stream):
        stream.write(b"incomplete")
        raise RuntimeError("simulated crash")

    with pytest.raises(RuntimeError, match="simulated crash"):
        sam.atomic_write(path, broken_writer)
    assert path.read_bytes() == b"old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state"]
    sam.atomic_write(path, lambda stream: stream.write(b"new"))
    assert path.read_bytes() == b"new"


def test_cli_defaults_and_smoke():
    required = ["--manifest", "m.json", "--checkpoint", "sam.pth", "--output", "run"]
    args = sam.parse_args(required)
    assert (args.command, args.device, args.lr, args.max_steps) == ("train", "cuda:1", 1e-5, 1000)
    assert args.max_frames_per_episode == 12
    smoke = sam.parse_args(["train", *required, "--smoke2steps", "--no-negative-point"])
    assert (smoke.max_steps, smoke.validate_every, smoke.max_frames_per_episode) == (2, 2, 2)
    assert not smoke.negative_point
    for extra in (["--max-steps", "0"], ["--box-jitter", "0.11"], ["--lr", "nan"]):
        with pytest.raises(SystemExit):
            sam.parse_args([*required, *extra])

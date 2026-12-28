"""Replay the stopped-observation camera stage on unmodified archived images."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from audit_depth_grasp_cans_discovery import first_run
from audit_depth_grasp_frontlock import score, sha
from audit_depth_grasp_frontlock_cohort import read, write
from probe_depth_grasp_stopped_observation import CAMERAS, ObservationVision
from run_depth_grasp_observation_probe import SKUS, preflight


CHANNELS = ("_depth_raw_mm", "_intrinsic_cv", "_cam2world_gl")


def replay(source, spec, slot, end, drop=None):
    observations = []
    predictions = []
    vision = ObservationVision(spec, slot)
    with np.load(source, allow_pickle=False) as raw:
        streams = [[raw[s + key] for s in CAMERAS] for key in CHANNELS]
        if (end >= len(raw["stamp_s"]) or not np.allclose(np.diff(raw["stamp_s"]), .05, atol=1e-5)
                or any(len(a) != len(raw["stamp_s"]) for pair in streams for a in pair)):
            raise ValueError("Unsynchronized camera replay")
        for i in range(end + 1):
            ds, ks, ts = ([v[i] for v in pair] for pair in streams)
            if i == drop:
                ds = [np.zeros_like(d) for d in ds]
            obs, pred = vision.observe(ds, ks, ts)
            observations.append(obs)
            predictions.append(pred)
            if drop is not None and obs["lock_status"] != "observed":
                break
    return observations, predictions


def run(folder, old, out):
    training = folder / "training_manifest.json"
    meta = read(training)
    prior = read(folder / "can_observation_timing_20261120.json")
    timing = {r["sku"]: r for r in prior["rows"]}
    rows = []
    for sku in SKUS:
        timing_row = timing[sku]
        record, = [r for r in meta["examples"] if r["sha256"] == timing_row["episode_sha256"]]
        j = record["job"]
        filename = Path(record["file"]).name
        episode, = [base / filename for base in (folder, old) if (base / filename).is_file()]
        trace = folder / f"level_{j['level']}_column_{j['column']:02d}_row_1_trace.json"
        args = SimpleNamespace(sku=sku, training=training, capture=folder / "capture_protocol.json",
                               scene=folder / "manifest.json", planogram=old / "planogram.json",
                               calibration=old / "geometry/level_4_column_06.json",
                               probes=folder / "stopped_observation_probes_20261120.json",
                               episode=episode, trace=trace)
        _, _, probe, _, spec, slot = preflight(args)
        end = probe["source_end_frame"]
        obs, pred = replay(episode, spec, slot, end)
        # The entire blind baseline is fixed before the target masks are read by the scorer.
        scores = score(episode, pred)
        ready = [r["grasp_band_status"] == "candidate_only" for r in obs]
        first_confirm = first_run(ready, 3)
        contrast_at = end - 2
        contrast, _ = replay(episode, spec, slot, end, drop=contrast_at)
        stopped = next((i for i, r in enumerate(contrast) if r["lock_status"] != "observed"), None)
        rows.append(dict(sku=sku, actor=probe["actor"], episode_sha256=sha(episode), end_frame=end,
                         tracked_frames=sum(r["lock_status"] == "observed" for r in obs),
                         first_three_grasp_band_frame=first_confirm, observations=obs,
                         offline_target_support_counts=scores["counts"],
                         first_unsupported=scores["first_unsupported"],
                         double_depth_dropout_frame=contrast_at, interrupted_at=stopped))
    write(out, dict(protocol="same_frontend_open_observation_archived_depth_v1", commands_sent=0,
                    collision_checked=False, frozen_observation_probe_sha256=sha(args.probes),
                    frontend_sha256=sha(Path(__file__).with_name("probe_depth_grasp_stopped_observation.py")),
                    rows=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "old", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))

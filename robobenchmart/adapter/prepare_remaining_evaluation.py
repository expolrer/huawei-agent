"""Prepare training-only Fanta references, verify localization, start guarded queue."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    output = root / "evaluations/remaining_items_s60_w15_20261027"
    catalog = root / "assets/remaining_items_catalog_20261027"
    if not catalog.exists():
        shutil.copytree(root / "assets/grounding_v3_catalog", catalog)
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                       PYTHONPATH=str(root) + ":/work/robot/dexgraspvla",
                       PATH="/work/robot/RoboBenchMart/.venv/bin:" + environment.get("PATH", ""))
    rbm_python = "/work/robot/RoboBenchMart/.venv/bin/python"
    full_python = "/work/robot/dexgraspvla/venvs/dexgraspvla-full/bin/python"

    def status(phase, **extra):
        (output / "preparation_status.json").write_text(json.dumps({"phase": phase, **extra}, indent=2) + "\n")
        print("PREPARATION " + phase, flush=True)

    try:
        status("adapt_legacy_fanta_preparation_only")
        from legacy_fanta_setup import build_manifest
        setup_manifest = build_manifest(root / "data/fanta_100/split_manifest.json", output / "fanta_setup_manifest.json",
                                        Path.home() / "robot/RoboBenchMart/demo_envs/pick_to_basket")
        for split, count in (("train", 2), ("validation", 3)):
            status("capture_fanta_" + split)
            subprocess.run([rbm_python, str(root / "capture_grounding_probes.py"), "--items", "fanta",
                            "--split", split, "--count", str(count), "--size", "1024",
                            "--output", str(output / "grounding" / split), "--manifest", str(setup_manifest)], env=environment, check=True)
        status("build_training_only_references")
        from probe_grounding_v3 import build_reference
        sources = sorted((output / "grounding/train/fanta").glob("seed_*_initial.npz"))
        for source, name in zip(sources, ("fanta_reference.png", "fanta_reference_alt.png")):
            build_reference(source, catalog / name)
        status("validate_fanta_localization")
        subprocess.run([full_python, str(root / "probe_grounding_v3.py"), "--root", str(output / "grounding/validation"),
                        "--output", str(output / "grounding/fanta_probes"), "--references", str(catalog),
                        "--count", "3", "--items", "fanta", "--candidates", "--pose-gate", "--sam-checkpoint",
                        "/work/robot/dexgraspvla/assets/full_pipeline_weights/sam_vit_h_4b8939.pth"],
                       env=environment, check=True)
        status("running_audited_evaluation_queue")
        # Do not constrain the coordinator to GPU1: its children choose explicit physical GPUs.
        coordinator_environment = environment.copy()
        coordinator_environment.pop("CUDA_VISIBLE_DEVICES", None)
        subprocess.run([full_python, "-u", str(root / "evaluate_remaining_then_resume.py"),
                        "--output", str(output), "--pause", str(root / "outputs/training_pauses/20261024_214321/pause_manifest.json"),
                        "--catalog", str(catalog), "--fanta-probes", str(output / "grounding/fanta_probes/results.jsonl")],
                       env=coordinator_environment, check=True)
        status("queue_finished_inspect_queue_status")
    except BaseException as exc:
        status("failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()

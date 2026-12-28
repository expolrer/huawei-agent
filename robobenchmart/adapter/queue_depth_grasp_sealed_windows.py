"""Own GPU0 and both existing locks while running the fixed capture-only roster."""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import subprocess
import time

from queue_depth_grasp_endpoint_probe import GPU_UUID, PY, RUN, check_frozen, check_volume, command, identity, read, sha, write
from run_depth_grasp_sealed_window import CASES


def run(root, skus):
    check_volume(root)
    code = root / "code"
    frozen = read(root / "code_hashes.json")
    check_frozen(code, frozen)
    token = os.environ["FORCE_OWNER_TOKEN"].encode()
    if len(token) < 32:
        raise ValueError("Missing worker ownership token")
    write(root / "launch.json", dict(pid=os.getpid(), start_ticks=identity(Path("/proc/self"))[1],
                                    owner_token_sha256=sha(token), gpu_uuid=GPU_UUID,
                                    code_manifest_sha256=sha((root / "code_hashes.json").read_bytes()),
                                    roster=skus, no_training=True))
    results = []

    def report(phase, **extra):
        write(root / "status.json", dict(phase=phase, at=time.time(), results=results, **extra))

    try:
        with ExitStack() as stack:
            for lock in (RUN.parent / "after_contact_collection.lock", RUN / "evaluations/replay_gpu0.lock"):
                fcntl.flock(stack.enter_context(lock.open("rb")), fcntl.LOCK_EX | fcntl.LOCK_NB)
            for sku in skus:
                if (root / "STOP").exists():
                    report("stopped_before_case")
                    return
                check_volume(root)
                check_frozen(code, frozen)
                if (os.environ.get("CUDA_VISIBLE_DEVICES") != "0"
                        or command("nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader") != GPU_UUID
                        or command("nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader")):
                    raise RuntimeError("GPU0 is not exclusively available; no tasks interrupted")
                out = root / sku
                log = root / (sku + ".log")
                if out.exists():
                    raise ValueError("Never reuse a case output directory")
                report("running_case", sku=sku, fixed_prefix=CASES[sku], log=str(log))
                with log.open("xb") as stream, subprocess.Popen(
                    [str(PY), "-B", "-u", str(code / "run_depth_grasp_sealed_window.py"), "--sku", sku,
                     "--output", str(out)], cwd=root, stdout=stream, stderr=subprocess.STDOUT
                ) as child:
                    report("running_case", sku=sku, child_pid=child.pid,
                           child_start_ticks=identity(Path("/proc") / str(child.pid))[1], log=str(log))
                    try:
                        rc = child.wait(timeout=1800)
                    except subprocess.TimeoutExpired:
                        child.terminate()
                        try:
                            child.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()
                        rc = 124
                result = dict(sku=sku, prefix=CASES[sku], return_code=rc, log=str(log))
                if rc == 0:
                    row, = read(out / "summary.json")
                    result.update(accepted=row["accepted"], rejected_at=row.get("rejected_at"),
                                  rejection=row.get("rejection"))
                results.append(result)
                report("case_recorded")
        report("finished")
    except Exception as exc:
        report("failed", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=lambda value: Path(value).resolve(strict=True), required=True)
    p.add_argument("--sku", choices=CASES, action="append")
    a = p.parse_args()
    picks = a.sku or list(CASES)
    if len(picks) != len(set(picks)):
        p.error("Repeated selections")
    run(a.root, picks)

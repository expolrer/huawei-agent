# Fixed-arm RoboBenchMart / DexGraspVLA adapter

This is a custom **Fetch single-arm, fixed-base/torso** adaptation for
`PickToBasketContFantaEnv`. It is not an official RoboBenchMart score. The
base and torso are placed with privileged simulator state before each episode,
then locked; only seven arm joints and one gripper command are learned.

The official RoboBenchMart checkout is pinned to
`33ca547ffeb4e4aac9af53bd685b17c05b971fc8`; official asset pointers are
from `624b22743450e53670fbfd4dffade3dceff9f3e0`. Existing Franka
checkpoints and results in `~/robot/dexgraspvla` are not modified.

The official Fanta motion-planning expert generated one successful 480-step
trajectory, and the official replay tool replayed it successfully. This
checks the original scene, not the fixed-arm adaptation; its mobile actions
are never mixed into Fetch training data.

## Paths on the 32 server

- Official environment: `/work/robot/RoboBenchMart`
- This adapter: `/work/robot/robobenchmart-dexgraspvla`
- Scene: `/work/robot/RoboBenchMart/demo_envs/pick_to_basket`
- Official seed list: `demos/motionplanning/pick_to_basket_fanta_248traj_4workers.json`
  under the scene directory. The first 197 seeds are eligible for training.
  Seed 87 (index 198) is a visual-debug seed and is excluded from results.
  The fixed 50-seed evaluation set is index 197 (seed 71) plus the final 49
  official seeds; the first ten evaluations use the first ten of that set.

## Run order

Use the official environment's `.venv/bin/python` for collection and replay.
`CUDA_VISIBLE_DEVICES` should select a free GPU for Vulkan rendering. All
commands below run from the adapter directory.

```bash
cd /work/robot/robobenchmart-dexgraspvla
RBM=/work/robot/RoboBenchMart
SCENE="$RBM/demo_envs/pick_to_basket"
SEEDS="$SCENE/demos/motionplanning/pick_to_basket_fanta_248traj_4workers.json"
CUDA_VISIBLE_DEVICES=1 "$RBM/.venv/bin/python" collect_fixed_arm.py \
  --scene-dir "$SCENE" --seeds-json "$SEEDS" \
  --output data/fanta_fixed_arm --first 0 --count 197
CUDA_VISIBLE_DEVICES=1 "$RBM/.venv/bin/python" replay_episode.py \
  --episode data/fanta_fixed_arm/seed_000000.npz --scene-dir "$SCENE"
"$RBM/.venv/bin/python" convert_zarr.py \
  --input-dir data/fanta_fixed_arm --output data/fanta_fixed_arm_verified.zarr \
  --min-episodes 20
bash train_fetch_fixed_fanta.sh 1 data/fanta_fixed_arm_verified.zarr
```

Replay each successful NPZ before conversion; the replay command above is
illustrative, not a claim that seed 0 succeeds. The converter rejects fewer
than 20 replay-verified episodes. Collection records seed-level failures and
does not save them as demonstrations. Training initializes a new Fetch
checkpoint using cached frozen DINOv2 weights, not a Franka checkpoint.

The replay loop for newly saved demos is:

```bash
for episode in data/fanta_fixed_arm/seed_*.npz; do
  test -f "${episode%.npz}.replay.json" && continue
  CUDA_VISIBLE_DEVICES=1 "$RBM/.venv/bin/python" replay_episode.py \
    --episode "$episode" --scene-dir "$SCENE" \
    > "${episode%.npz}.replay.log" 2>&1
done
```

After at least 20 reports say `"verified": true`, convert the formal Zarr
dataset and train with `train_fetch_fixed_fanta.sh`. The preflight 8-demo Zarr
is only a format check and must not be used for final training.

The first formal dataset has 22 separately replay-verified fixed-arm successes
(4082 frames) in `data/fanta_fixed_arm_verified.zarr`. The short oracle-mask
preflight in `data/preflight_oracle` verifies the policy/simulator interface
using an early checkpoint for eight steps. It is not a success-rate result.
Qwen box diagnostics on seed 87 are development-only and never count toward
the 10/50-seed result. The evaluator rejects overlap with the verified
training seed list.

## RGB trajectory videos and additional stationary demonstrations

`export_dataset_rgb.py` distinguishes the mobile expert, a complete custom
episode, and the arm-only training segments:

```bash
CUDA_VISIBLE_DEVICES=0 "$RBM/.venv/bin/python" export_dataset_rgb.py \
  --official-h5 "$SCENE/demos/motionplanning/official_fanta_fixed_base_comparison.h5" \
  --scene-dir "$SCENE" --output data/videos/official_fanta_full_30fps.mp4
CUDA_VISIBLE_DEVICES=0 "$RBM/.venv/bin/python" export_dataset_rgb.py \
  --episode data/fanta_fixed_arm/seed_000008.npz --scene-dir "$SCENE" \
  --output data/videos/fixed_arm_seed_000008_full_30fps.mp4
"$RBM/.venv/bin/python" export_dataset_rgb.py \
  --input-dir data/fanta_fixed_arm \
  --output data/videos/fanta_fixed_arm_all22_30fps.mp4 --panel-size 320
```

The complete custom episode includes mobile/torso setup, followed by the
saved stationary arm-only demonstration. The reel contains only the saved
arm-only demonstrations. The simulator supplies 20 Hz frames; 30 fps export
holds source frames and does not create new 30 Hz measurements. The third
view in the two complete replays is the robot's right head camera, not an
external/global camera.

Additional stationary-arm demonstrations must be collected into a separate
directory and exclude the original training seeds. Setup may move the base,
but every saved demonstration commands zero base velocity and is rejected
when actual base translation exceeds 2 cm. This is a fixed-base *training
segment*, not a claim that the robot started at the shelf without setup.

```bash
CUDA_VISIBLE_DEVICES=1 "$RBM/.venv/bin/python" collect_fixed_arm.py \
  --scene-dir "$SCENE" --seeds-json "$SEEDS" \
  --output data/fanta_stationary_extra --exclude-dir data/fanta_fixed_arm \
  --first 62 --count 135 --standoff 1.05 \
  --max-base-translation 0.02 --max-saved 20
```

Replay each new NPZ with `replay_episode.py` before conversion. Keep held-out
evaluation seeds excluded; no extra NPZ is part of the formal training set
until its replay report says `verified` and a new Zarr is built.

`finalize_stationary_extra.py` checks the new seeds against both old training
and held-out evaluation seeds, replays every new NPZ, and only then writes
`data/fanta_stationary_extra_verified.zarr` when at least 20 new episodes pass.
The first additional set contains **20 replay-verified successful episodes / 3,761 frames**
in that independent Zarr. The collection process crashed once in the native
simulator after saving 19 episodes; it resumed from later training seeds and
all 20 saved episodes passed independent replay. Two accidentally duplicated
early trials are isolated under `data/fanta_stationary_extra/duplicate_existing`
and are not part of the verified dataset.

```bash
"$RBM/.venv/bin/python" export_dataset_rgb.py \
  --input-dir data/fanta_stationary_extra \
  --output data/videos/fanta_stationary_extra_all20_30fps.mp4 --panel-size 320
```

The environment's product arrangement cannot currently be reset without
reconfiguration, so these are stationary *recorded training segments* after
privileged prepositioning, not independently resettable fixed-spawn scenes.

The strict `auto` mode uses Qwen's box directly. On three training seeds,
Qwen-box SAM had target-mask IoU 0.00, 0.00, and 0.39. A tight region derived
only from the 22 training masks gave SAM IoU 0.42-0.49 and target recall
0.95-0.97. `derive_target_prior.py` stores that training-only region in
`data/fanta_fixed_arm_target_prior.json`. The separately labeled `auto_prior`
mode still calls Qwen, but records and replaces a box that covers under 60%
of this training-derived region before SAM/Cutie. Neither automatic mode reads
the simulator target mask at evaluation time.

For evaluation, use the new Fetch checkpoint. Start Qwen3-VL-4B on GPU0 in a
separate terminal before `auto`:

```bash
bash /work/robot/dexgraspvla/scripts/start_qwen3vl4b_planner.sh 0 18001
```

The policy and simulation use GPU1 in the following commands:

```bash
CKPT="$PWD/outputs/fetch_fixed_fanta_v1/checkpoints/latest.ckpt"
bash run_fetch_eval.sh oracle 10 1 "$CKPT" data/eval_oracle
bash run_fetch_eval.sh auto 10 1 "$CKPT" data/eval_auto
```

The two modes use identical checkpoint and held-out seeds. `auto` feeds Qwen
initial boxes, SAM segmentation, and Cutie tracking; `oracle` feeds only the
simulator target-instance mask. The simulator target instance is used for the
privileged fixed stand setup in both modes, so results are **not official
unmodified RoboBenchMart scores**. Only after at least one genuine success in
the ten closed-loop trials should both modes be rerun with `50` instead of
`10`. Per-seed results and 30 Hz RGB videos are saved under the output path.
An episode with base/torso drift over 0.03 is marked invalid and cannot count
as a success. `summarize_eval.py` compares the paired seed lists, reports
target-initialization failures and planner boxes, and hashes the checkpoint.

To continue automatically after a foreground training process has exited,
start the watcher while that process is still running:

```bash
nohup bash finish_fetch_pipeline.sh <training-process-pid> \
  > finish_fetch_pipeline.log 2>&1 < /dev/null &
```

It waits for a complete epoch 124 and a final checkpoint, refuses to seize a
busy GPU, runs both modes on the same first 10 held-out seeds, and extends to
50 only if the strict automatic-mask pipeline has at least one genuine
success. If strict `auto` is 0/10, it also tests the explicitly labeled
`auto_prior` variant on those ten seeds and only extends that variant to 50
after at least one genuine success. If neither succeeds, it stops for
diagnosis and more demonstrations rather than reporting the adaptation as
working.

## Grounding Repair V3 (2026-10-23)

The previous `strict_sku_v2` experiment was stopped after its RGB grounding
audit found wrong-product boxes. Its logs and scores remain in
`evaluations/paused47_11_nonfanta_20261023`; never merge them into V3 results.

V3 uses a 1024-pixel head render for grounding, a frozen training-only RGB
catalog, masked RGB template proposals, calibrated gripper projection for
candidate ranking, Qwen3-VL-4B SKU verification, local multi-point SAM, and
high-resolution Cutie tracking (1024-pixel input, 768-pixel internal limit).
Only the tracker output is downsampled to 256 pixels. The controller still receives head RGB, wrist RGB,
joint state, and the predicted mask. Neither automatic grounding nor the
controller reads evaluation object identities or simulator segmentation.
Catalog alpha masks are training annotations, not evaluation oracle masks.
The head RGB is downsampled to 256 pixels in both V3 automatic and oracle runs.

`grounding_readiness_v3.py` excludes the catalog exemplar images and requires
at least 10 independent training probes per product. A correct probe requires
box IoU >= 0.5, foreground coverage >= 0.7, and SAM mask IoU >= 0.5 against a
valid task-SKU instance. An additional three held-out probes per product must
all pass. These are localization checks, not manipulation success rates.
The environment permits any instance of the required SKU; agreement with the
expert preparation instance is reported separately, including mismatches.

The formal coordinator now aborts on failed readiness instead of merely
recording the failure. It also checks the first automatic closed-loop mask
before proceeding with the 50-seed groups. A read-only temporal audit follows
the initially grounded instance; two consecutive sampled losses while it is
clearly visible block the batch. Oracle visibility is not sent to the policy.
Checkpoints remain frozen and
training remains paused. Run only after the two readiness stages pass:

```bash
python evaluate_paused_nonfanta.py \
  --pause outputs/training_pauses/20261023_011648/pause_manifest.json \
  --output evaluations/paused47_11_nonfanta_grounding_v3_tracking768_20261023 \
  --grounding-v3-catalog assets/grounding_v3_catalog \
  --grounding-v3-results audits/grounding_v3_20261023/probe_multipoint/results.jsonl \
  --grounding-v3-validation-results audits/grounding_v3_20261023/validation_probes/results.jsonl
```

The new directory records the two checkpoint hashes, fixed validation seeds,
catalog and code hashes, readiness reports, per-seed target audits and RGB
videos. These remain fixed-base, fixed-torso Fetch adaptation results, not
unmodified official RoboBenchMart scores. An 800-rollout comparison is planned;
failed localization preflight blocks it, and no success is assumed in advance.
The earlier `paused47_11_nonfanta_grounding_v3_20261023` preflight is retained
separately: its initial localization passed but its 256-pixel Cutie mask
became empty while the target was still visible. It was stopped, not pooled
into the high-resolution tracking experiment.

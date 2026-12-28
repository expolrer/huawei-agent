"""Pure grounding/replay contract tests; no simulator, GPU or policy is started."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from mask_supervision.grounding_contract import grounding_prompt, parse_grounding
from mask_supervision import render_initial as renderer


class GroundingContractTests(unittest.TestCase):
    def test_prompt_contains_only_product_and_observable_gripper_hint(self):
        prompt = grounding_prompt("Nivea Body Milk bottle", [123.456, 789.01])
        self.assertIn("Nivea Body Milk bottle", prompt)
        self.assertIn("[123.5, 789.0]", prompt)
        self.assertIn("ENTIRE second image", prompt)
        self.assertIn("abstain", prompt)
        for private in ("target_actor", "instance_id", "all_candidate_audit", "designated_margin_px"):
            self.assertNotIn(private, prompt)

    def test_parser_accepts_box_and_interior_point(self):
        value = dict(visible=True, bbox_2d=[10, 20, 40, 60], point_2d=[25, 35])
        self.assertEqual(parse_grounding(json.dumps(value)), value)

    def test_parser_normalizes_abstention(self):
        self.assertEqual(parse_grounding('{"visible":false,"bbox_2d":null,"point_2d":null}'),
                         dict(visible=False, bbox_2d=None, point_2d=None))

    def test_parser_rejects_invalid_positive_labels(self):
        cases = [([0, 0, 1001, 20], [5, 5]), ([20, 0, 10, 20], [15, 5]),
                 ([0, 0, 20, 20], [30, 5]), ([0, 0, 20, 20], [True, 5]),
                 ([0, 0, 20, float("nan")], [5, 5]), ([0, 0, 20], [5, 5]),
                 ([0, 0, 20, 20], [5]), ([0, 0, 20, 20], [float("inf"), 5])]
        for box, point in cases:
            with self.subTest(box=box, point=point), self.assertRaises(ValueError):
                parse_grounding(json.dumps(dict(visible=True, bbox_2d=box, point_2d=point)))

    def test_gt_label_is_half_open_with_interior_distance_transform_point(self):
        mask = np.zeros((8, 16), np.uint8)
        mask[2:6, 4:12] = 1
        box, point = renderer.mask_label(mask)
        self.assertEqual(box, [250, 250, 750, 750])
        x, y = int(point[0] * 16 / 1000), int(point[1] * 8 / 1000)
        self.assertTrue(mask[y, x])
        parsed = parse_grounding(json.dumps(dict(visible=True, bbox_2d=box, point_2d=point)))
        self.assertEqual(parsed["bbox_2d"], box)
        self.assertEqual(renderer.mask_label(np.zeros((8, 16), np.uint8)), (None, None))

    def test_full_frame_foreground_has_valid_interior(self):
        box, point = renderer.mask_label(np.ones((8, 8), np.uint8))
        self.assertEqual(box, [0, 0, 1000, 1000])
        self.assertTrue(all(0 < value < 1000 for value in point))

    def test_projection_uses_camera_geometry_and_does_not_clip(self):
        intrinsic = np.array([[100, 0, 128], [0, 100, 128], [0, 0, 1]])
        pixel, normalized = renderer.project_gripper(np.eye(4), intrinsic, [2, 0, 1], (256, 256))
        self.assertEqual(pixel, [328, 128])
        self.assertEqual(normalized, [1281.25, 500])
        with self.assertRaises(ValueError):
            renderer.project_gripper(np.eye(4), intrinsic, [0, 0, -1], (256, 256))


class EligibilityTests(unittest.TestCase):
    def audit(self, target_x=5, other_x=15, point=(5, 8)):
        seg = np.zeros((32, 32), np.int32)
        seg[4:12, target_x:target_x + 3] = 1
        seg[4:12, other_x:other_x + 3] = 2
        return renderer.candidate_audit(seg, {"sku:target": 1, "sku:other": 2}, "sku:target", point)

    def test_designated_nearest_with_margin_is_eligible(self):
        eligible, reason, details = renderer.grounding_eligibility(self.audit(), "sku:target")
        self.assertTrue(eligible)
        self.assertEqual(reason, "eligible")
        self.assertEqual(details["designated_margin_px"], 10)

    def test_wrong_duplicate_nearest_is_not_silently_relabelled(self):
        rows = self.audit(point=(15, 8))
        eligible, reason, details = renderer.grounding_eligibility(rows, "sku:target")
        self.assertFalse(eligible)
        self.assertEqual(reason, "conflicting_nearest")
        self.assertEqual(details["nearest_actor"], "sku:other")
        self.assertTrue(next(row for row in rows if row["actor"] == "sku:target")["designated"])

    def test_ties_and_small_margins_abstain_but_exact_two_passes(self):
        rows = self.audit()
        for distance, expected in ((0, False), (1.999, False), (2, True)):
            for row in rows:
                row["gripper_distance_px"] = 0 if row["designated"] else distance
            eligible, _, _ = renderer.grounding_eligibility(rows, "sku:target")
            self.assertEqual(eligible, expected)

    def test_single_visible_candidate_needs_at_least_eight_pixels(self):
        for count, expected in ((0, False), (7, False), (8, True)):
            rows = [dict(actor="target", visible_pixels=count, gripper_distance_px=0 if count else None)]
            self.assertEqual(renderer.grounding_eligibility(rows, "target")[0], expected)

    def test_support_distance_does_not_use_empty_box_interior(self):
        seg = np.zeros((16, 16), np.int32)
        seg[2, 2:12] = 1
        seg[11, 2:12] = 1
        rows = renderer.candidate_audit(seg, {"target": 1}, "target", [6, 6])
        self.assertEqual(rows[0]["gripper_distance_px"], 4)

    def test_missing_designated_actor_fails(self):
        with self.assertRaises(ValueError):
            renderer.grounding_eligibility([], "target")

    def test_ineligible_label_abstains_without_losing_gt_audit(self):
        sample = dict(eligible=False, bbox_2d=[0, 0, 100, 100], point_2d=[50, 50])
        self.assertEqual(renderer.assistant_label(sample), dict(visible=False, bbox_2d=None, point_2d=None))
        self.assertEqual(sample["bbox_2d"], [0, 0, 100, 100])


class ReferenceAndReplayTests(unittest.TestCase):
    def test_catalog_uses_max_area_sample_and_unpainted_train_rgb(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frames, masks = root / "rgb", root / "masks"
            frames.mkdir()
            masks.mkdir()
            source = root / "source.npz"
            source.write_bytes(b"fingerprint fixture")
            rgb = np.zeros((256, 256, 3), np.uint8)
            rgb[:] = [30, 80, 170]
            for index, size in enumerate((3, 9, 5)):
                support = np.zeros((256, 256), np.uint8)
                support[10:10 + size, 20:20 + size] = 255
                renderer.save_png(frames / f"{index:06d}.png", rgb, rgb=True)
                renderer.save_png(masks / f"{index:06d}.png", support)
            episode = dict(id="fanta_1", item="fanta", split="train", frame_count=3,
                           source=str(source), frames_dir=str(frames), masks_dir=str(masks))
            record = renderer.build_reference(episode, root / "catalog")
            self.assertEqual(Path(record["image"]).name, "fanta.png")
            image = cv2.imread(record["image"])
            self.assertEqual(record["frame"], 1)
            self.assertEqual(image.shape, (9, 9, 3))
            self.assertTrue(np.all(image == [170, 80, 30]))
            self.assertFalse(record["mask_painted"])
            self.assertEqual(renderer.build_reference(episode, root / "catalog"), record)
            with self.assertRaises(ValueError):
                renderer.build_reference(dict(episode, split="dev"), root / "bad_catalog")

    def test_actor_name_parsing_matches_collection_product_format(self):
        self.assertEqual(renderer.actor_product("package.FantaSaborNaranja2L:42"), "FantaSaborNaranja2L")

    def test_replay_spec_falls_back_to_attempt_and_fails_missing_target_or_scene(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.npz"
            np.savez(source, setup_actions=np.zeros((1, 13)), robot_state=np.zeros((1, 8)))
            episode = dict(id="fanta_1", item="fanta", source=str(source), default_scene=str(root),
                           collection_entry=dict(attempt=dict(target_actor="FantaSaborNaranja2L:0")))
            env_id, scene, target, setup, _ = renderer.replay_spec(episode)
            self.assertEqual(env_id, "PickToBasketContFantaEnv")
            self.assertEqual(scene, root.resolve())
            self.assertEqual(target, "FantaSaborNaranja2L:0")
            self.assertEqual(setup.shape, (1, 13))
            with self.assertRaises(ValueError):
                renderer.replay_spec(dict(episode, collection_entry={}))
            with self.assertRaises(ValueError):
                renderer.replay_spec(dict(episode, default_scene=str(root / "missing")))

    def test_legacy_fanta_replay_uses_independent_audit_scene_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rbm = root / "RoboBenchMart"
            scene = rbm / "demo_envs" / "pick_to_basket"
            scene.mkdir(parents=True)
            source = root / "legacy.npz"
            np.savez(source, setup_actions=np.zeros((2, 13)), robot_state=np.zeros((1, 8)))
            episode = dict(id="fanta_000001", item="fanta", source=str(source), default_scene=None,
                           collection_entry=dict(attempt=dict(target_actor="FantaSaborNaranja2L:0")))
            with patch.dict("os.environ", ROBOBENCHMART_ROOT=str(rbm)):
                env_id, replay_scene, target, setup, _ = renderer.replay_spec(episode)
                self.assertEqual(env_id, "PickToBasketContFantaEnv")
                self.assertEqual(replay_scene, scene.resolve())
                self.assertEqual(target, "FantaSaborNaranja2L:0")
                self.assertEqual(len(setup), 2)
                with self.assertRaises(ValueError):
                    renderer.replay_spec(dict(episode, collection_entry={}))
            with patch.dict("os.environ", ROBOBENCHMART_ROOT=""):
                # With the variable absent, match the independent audit's exact home path.
                with patch.dict("os.environ"):
                    renderer.os.environ.pop("ROBOBENCHMART_ROOT", None)
                    with patch.object(renderer.Path, "home", return_value=root):
                        home_scene = root / "robot" / "RoboBenchMart" / "demo_envs" / "pick_to_basket"
                        home_scene.mkdir(parents=True)
                        self.assertEqual(renderer.replay_spec(episode)[1], home_scene.resolve())

    def test_replay_metadata_precedes_legacy_scene_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.npz"
            np.savez(source, setup_actions=np.zeros((1, 13)), robot_state=np.zeros((1, 8)),
                     env_id="PickToBasketContFantaEnv", scene_dir=str(root),
                     target_actor="FantaSaborNaranja2L:0")
            episode = dict(id="fanta_1", item="fanta", source=str(source),
                           default_scene=str(root / "missing"),
                           collection_entry=dict(attempt=dict(target_actor="FantaSaborNaranja2L:0")))
            self.assertEqual(renderer.replay_spec(episode)[1], root.resolve())

    def test_resume_requires_matching_fingerprint_and_intact_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = dict(image=root / "rgb.png", wrist_image=root / "wrist.png",
                         mask=root / "mask.png", reference=root / "reference.png")
            for key, size in (("image", 16), ("wrist_image", 8), ("mask", 16), ("reference", 4)):
                shape = (size, size) if key == "mask" else (size, size, 3)
                renderer.save_png(files[key], np.zeros(shape, np.uint8))
            record = dict(id="fanta_1", item="fanta", product="Fanta bottle", split="dev", status="complete", source_fingerprint="abc",
                          **{key: str(path) for key, path in files.items()}, gripper_xy1000=[500, 500],
                          bbox_2d=None, point_2d=None, eligible=False, reason="invisible", all_candidate_audit=[],
                          artifact_sha256={key: renderer.digest(path) for key, path in files.items()})
            record["assistant_label"] = renderer.assistant_label(record)
            path = root / "initial.json"
            renderer.atomic_json(path, record)
            with patch.object(renderer, "HEAD_SIZE", 16), patch.object(renderer, "WRIST_SIZE", 8):
                self.assertEqual(renderer.load_complete(path, "abc"), record)
                self.assertIsNone(renderer.load_complete(path, "changed"))
                files["mask"].write_bytes(b"truncated")
                self.assertIsNone(renderer.load_complete(path, "abc"))

    def test_mock_replay_uses_only_setup_and_preserves_requested_cameras(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            head = np.zeros((1024, 1024, 3), np.uint8)
            head[:] = [10, 50, 90]
            wrist = np.zeros((128, 128, 3), np.uint8)
            wrist[:] = [25, 75, 125]
            segmentation = np.zeros((1024, 1024, 1), np.int32)
            segmentation[500:520, 500:520, 0] = 7
            segmentation[500:520, 600:620, 0] = 8
            target, other = "package.FantaSaborNaranja2L:0", "package.FantaSaborNaranja2L:1"
            actors = {target: SimpleNamespace(per_scene_id=np.array([7])),
                      other: SimpleNamespace(per_scene_id=np.array([8])),
                      "package.NiveaBodyMilk:0": SimpleNamespace(per_scene_id=np.array([9]))}
            intrinsic = np.array([[100, 0, 512], [0, 100, 512], [0, 0, 1]])
            obs = dict(sensor_data=dict(head=dict(rgb=head[None], segmentation=segmentation[None]),
                                        wrist=dict(rgb=wrist[None])),
                       sensor_param=dict(head=dict(extrinsic_cv=np.eye(4)[None], intrinsic_cv=intrinsic[None])))
            base = SimpleNamespace(actors=dict(products=actors), get_obs=lambda: obs)
            env = Mock(unwrapped=base)
            gym = SimpleNamespace(make=Mock(return_value=env))
            collect = SimpleNamespace(HEAD_CAMERA="head", WRIST_CAMERA="wrist", arm_joint_names=lambda _: [],
                                      arm_state=lambda *_: np.zeros(8), as_numpy=np.asarray,
                                      get_tcp_pose=lambda _: SimpleNamespace(p=np.array([0, 0, 1])))
            source = root / "source.npz"
            source.write_bytes(b"fixture")
            reference = root / "fanta.png"
            renderer.save_png(reference, np.zeros((8, 8, 3), np.uint8))
            episode = dict(id="fanta_1", item="fanta", product="Fanta bottle", split="dev", seed=1,
                           source=str(source), source_sha256=renderer.digest(source))
            setup = np.arange(26).reshape(2, 13)
            replay = ("PickToBasketContFantaEnv", root, target, setup, np.zeros(8))
            with patch.dict("sys.modules", gymnasium=gym, collect_fixed_arm=collect):
                sample = renderer.render_episode(episode, dict(image=str(reference)), root, 3, "fixture", replay)
            options = gym.make.call_args.kwargs
            self.assertEqual(options["sim_backend"], "cpu")
            self.assertEqual(options["render_backend"], "cuda:3")
            self.assertEqual(options["sensor_configs"], dict(head=dict(width=1024, height=1024),
                                                           wrist=dict(width=128, height=128)))
            env.reset.assert_called_once_with(seed=1, options=dict(reconfigure=True))
            self.assertEqual(env.step.call_count, len(setup))
            for call, command in zip(env.step.call_args_list, setup):
                np.testing.assert_array_equal(call.args[0], command)
            env.close.assert_called_once()
            self.assertTrue(sample["eligible"])
            self.assertEqual(sample["split"], "dev")
            self.assertEqual(sample["gripper_xy1000"], [500, 500])
            self.assertEqual(len(sample["all_candidate_audit"]), 2)
            for key, expected in (("image", head), ("wrist_image", wrist)):
                image = cv2.cvtColor(cv2.imread(sample[key]), cv2.COLOR_BGR2RGB)
                np.testing.assert_array_equal(image, expected)
            expected_mask = (segmentation[..., 0] == 7).astype(np.uint8) * 255
            np.testing.assert_array_equal(cv2.imread(sample["mask"], cv2.IMREAD_GRAYSCALE), expected_mask)
            self.assertFalse(sample["model_inference_used"])
            self.assertFalse(sample["official_validation_used"])
            required = {"id", "item", "split", "product", "image", "mask", "reference", "gripper_xy1000",
                        "bbox_2d", "point_2d", "eligible"}
            self.assertTrue(required.issubset(sample))
            record = root / "episodes" / episode["id"] / "initial.json"
            renderer.atomic_json(record, sample)
            self.assertIsNotNone(renderer.load_complete(record, "fixture"))

    def test_manifest_keeps_all_150_train_and_dev_episodes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for item in renderer.PRODUCTS:
                count = 50 if item == "fanta" else 25
                for seed in range(count):
                    source = root / f"{item}_{seed}.npz"
                    source.write_bytes(f"{item}/{seed}".encode())
                    rows.append(dict(id=source.stem, item=item, seed=seed, source=str(source),
                                     source_sha256=renderer.digest(source), frames_dir=str(root / "rgb"),
                                     masks_dir=str(root / "masks"), split="dev" if seed < count // 5 else "train"))
            manifest = root / "manifest.json"
            renderer.atomic_json(manifest, dict(official_validation_used=False, episodes=rows))
            loaded = renderer.load_manifest(manifest)
            self.assertEqual(len(loaded), 150)
            self.assertEqual(sum(row["split"] == "train" for row in loaded), 120)
            self.assertEqual(sum(row["split"] == "dev" for row in loaded), 30)
            sharded = [row["id"] for shard in range(4) for row in loaded[shard::4]]
            self.assertEqual(len(set(sharded)), 150)
            renderer.atomic_json(manifest, dict(official_validation_used=True, episodes=rows))
            with self.assertRaises(ValueError):
                renderer.load_manifest(manifest)

    def test_project_root_prefers_explicit_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "collect_fixed_arm.py").write_text("# fixture\n")
            with patch.dict("os.environ", FETCH_PROJECT_ROOT=str(root)):
                self.assertEqual(renderer.resolve_project_root(), root.resolve())
            with patch.dict("os.environ", FETCH_PROJECT_ROOT=str(root / "missing")):
                with self.assertRaises(ValueError):
                    renderer.resolve_project_root()

    def test_project_root_finds_script_ancestor_or_external_pythonpath(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project, version = root / "project", root / "version"
            project.mkdir()
            (project / "collect_fixed_arm.py").write_text("# fixture\n")
            with patch.dict("os.environ", FETCH_PROJECT_ROOT=""):
                with patch.object(renderer, "__file__", str(project / "nested" / "render_initial.py")):
                    self.assertEqual(renderer.resolve_project_root(), project.resolve())
                with patch.object(renderer, "__file__", str(version / "mask_supervision" / "render_initial.py")):
                    with patch.object(renderer.sys, "path", [str(project)]):
                        self.assertEqual(renderer.resolve_project_root(), project.resolve())


if __name__ == "__main__":
    unittest.main()

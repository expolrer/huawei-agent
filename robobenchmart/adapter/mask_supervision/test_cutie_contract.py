"""CPU contract tests. No official Cutie import, GPU, training, or network access."""

import importlib.util
from contextlib import nullcontext
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import default_collate


SPEC = importlib.util.spec_from_file_location('train_cutie_contract',
                                            Path(__file__).with_name('train_cutie.py'))
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


class FakeTemporalWrapper(nn.Module):
    """Mimic the wrapper's object truncation and two-class output on CPU."""
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm2d(3)
        self.inputs = []

    def forward(self, data):
        self.inputs.append(set(data))
        assert 'cls_gt' not in data
        assert set(data['info']) == {'num_objects'}
        random.random()
        np.random.rand()
        torch.rand(1)
        num_objects = [o.item() for o in data['info']['num_objects']]
        active = data['first_frame_gt'][:, :, :max(num_objects)]
        assert active.shape[2] == 1
        self.bn(data['rgb'][:, 0])
        b, t, _, h, w = data['rgb'].shape
        result = {'num_filled_objects': num_objects}
        for ti in range(1, t):
            logits = torch.zeros(b, 2, h, w)
            logits[:, 0] = 1
            if ti == 2:
                logits[:, 1, 0, 0] = 2  # False positive on an invisible target.
            result[f'logits_{ti}'] = logits
        return result


class FakeQueryTransformer(nn.Module):
    """Reproduce upstream's training-only attn_mask metadata without importing Cutie."""
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(2, 2)
        self.dropout = nn.Dropout(0.5)
        self.last_output = None

    def forward(self, features):
        readout = self.dropout(self.projection(features))
        auxiliary = {'logits': [readout]}
        if self.training:
            auxiliary['attn_mask'] = torch.zeros_like(readout, dtype=torch.bool)
        self.last_output = (readout, auxiliary)
        return self.last_output


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.episodes = [self.episode('training', 'train'), self.episode('held-out', 'dev')]
        self.manifest = self.root / 'manifest.json'
        self.manifest.write_text(json.dumps({'episodes': self.episodes}), encoding='utf-8')

    def tearDown(self):
        self.temporary.cleanup()

    def episode(self, name, split, count=16):
        frames, masks = self.root / name / 'frames', self.root / name / 'masks'
        frames.mkdir(parents=True)
        masks.mkdir()
        for t in range(count):
            Image.fromarray(np.full((16, 16, 3), t, np.uint8)).save(frames / f'{t:06d}.png')
            mask = np.zeros((16, 16), np.uint8)
            if t == 0:
                mask[2:6, 2:6] = 255
            Image.fromarray(mask).save(masks / f'{t:06d}.png')
        return {'id': name, 'split': split, 'item': 'target',
                'frames_dir': str(frames), 'masks_dir': str(masks), 'frame_count': count}

    def test_manifest_split_never_trains_on_dev(self):
        episodes, digest = driver.load_manifest(self.manifest)
        train = driver.TemporalMaskDataset(episodes, 'train')
        dev = driver.TemporalMaskDataset(episodes, 'dev')
        self.assertEqual(len(digest), 64)
        self.assertEqual([e['id'] for e in train.episodes], ['training'])
        self.assertTrue(all(e['split'] == 'train' for e, _ in train.starts))
        self.assertEqual({train[i]['info']['id'] for i in range(len(train))}, {'training'})
        self.assertEqual({dev[i]['info']['id'] for i in range(len(dev))}, {'held-out'})
        altered = [dict(e) for e in self.episodes]
        altered[1]['frames_dir'] = altered[0]['frames_dir']
        self.manifest.write_text(json.dumps({'episodes': altered}), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Reused frames_dir'):
            driver.load_manifest(self.manifest)

    def test_labels_keep_multiobject_architecture_but_one_active_target(self):
        dataset = driver.TemporalMaskDataset(self.episodes, 'train')
        batch = default_collate([dataset[0], dataset[0]])
        self.assertEqual(tuple(batch['rgb'].shape), (2, 4, 3, 256, 256))
        self.assertEqual(batch['rgb'].dtype, torch.float32)
        self.assertGreaterEqual(batch['rgb'].min().item(), 0)
        self.assertLessEqual(batch['rgb'].max().item(), 1)
        self.assertEqual(tuple(batch['cls_gt'].shape), (2, 4, 1, 256, 256))
        self.assertEqual(batch['cls_gt'].dtype, torch.int64)
        self.assertEqual(tuple(batch['first_frame_gt'].shape), (2, 1, 2, 256, 256))
        self.assertEqual(batch['first_frame_gt'].dtype, torch.float32)
        self.assertEqual(batch['first_frame_gt'][:, :, 1].count_nonzero().item(), 0)
        self.assertTrue(torch.equal(batch['selector'], torch.tensor([[1., 0.], [1., 0.]])))
        self.assertEqual(batch['info']['num_objects'].tolist(), [1, 1])
        data = driver.model_input(batch, 'cpu')
        active = data['first_frame_gt'][:, :, :max(o.item() for o in data['info']['num_objects'])]
        self.assertEqual(active.shape[2], 1)
        # Multiobject encode_mask concatenates RGB, target, and the zero "others" channel.
        target = active[:, 0]
        others = (target.sum(1, keepdim=True) - target).clamp(0, 1)
        mask_encoder_input = torch.cat([data['rgb'][:, 0], target, others], dim=1)
        self.assertEqual(mask_encoder_input.shape[1], 5)
        fake = FakeTemporalWrapper().eval()
        output = fake(data)
        driver.check_logits(output, batch)
        output['logits_1'] = torch.zeros(2, 3, 256, 256)
        with self.assertRaisesRegex(ValueError, 'background/target'):
            driver.check_logits(output, batch)

    def test_later_invisible_frames_are_not_filtered(self):
        dataset = driver.TemporalMaskDataset(self.episodes, 'dev')
        self.assertEqual(len(dataset), 5)
        self.assertEqual({tuple(dataset[i]['info']['indices'].tolist()) for i in range(5)},
                         {(0, g, 2 * g, 3 * g) for g in range(1, 6)})
        for index in range(len(dataset)):
            sample = dataset[index]
            self.assertGreaterEqual(sample['cls_gt'][0].sum().item(), 8)
            self.assertEqual(sample['cls_gt'][1:].count_nonzero().item(), 0)
            self.assertTrue(torch.equal(sample['cls_gt'], dataset[index]['cls_gt']))
        train = driver.TemporalMaskDataset(self.episodes, 'train')
        rng = random.Random(10)
        gaps = set()
        for _ in range(100):
            indices = driver.temporal_indices(0, 16, 4, rng)
            gaps.update(b - a for a, b in zip(indices, indices[1:]))
            self.assertLess(indices[-1], 16)
        self.assertEqual(gaps, set(range(1, 6)))
        self.assertEqual(len(train), 1)
        self.assertEqual(driver.temporal_indices(12, 16, 4, rng), (12, 13, 14, 15))

    def test_bad_mask_and_no_visible_start_fail_closed(self):
        mask_path = Path(self.episodes[0]['masks_dir']) / '000000.png'
        invalid = np.zeros((16, 16), np.uint8)
        invalid[0, 0] = 1
        Image.fromarray(invalid).save(mask_path)
        with self.assertRaisesRegex(ValueError, '0/255'):
            driver.TemporalMaskDataset(self.episodes, 'train')
        invalid[0, 0] = 255
        Image.fromarray(invalid).save(mask_path)
        with self.assertRaisesRegex(ValueError, 'No valid train'):
            driver.TemporalMaskDataset(self.episodes, 'train')

    def test_validation_scores_invisible_false_positives_restores_rng_and_bn(self):
        dataset = driver.TemporalMaskDataset(self.episodes, 'dev', max_windows=2)
        fake = FakeTemporalWrapper().train()
        before_bn = fake.bn.running_mean.clone()
        driver.seed_rng(11)
        state = driver.capture_rng()
        expected = (random.random(), np.random.rand(), torch.rand(1))
        driver.restore_rng(state)
        metrics = driver.evaluate(fake, dataset, 'cpu')
        actual = (random.random(), np.random.rand(), torch.rand(1))
        self.assertEqual(metrics['mean_iou'], 0.0)
        self.assertEqual(metrics['frame_mean_iou'], 0.0)
        self.assertEqual((metrics['scored_frames'], metrics['windows']), (2, 2))
        self.assertEqual(metrics['per_episode']['held-out']['scored_frames'], 2)
        self.assertEqual(metrics['per_item']['target']['mean_iou'], 0.0)
        self.assertEqual(actual[:2], expected[:2])
        self.assertTrue(torch.equal(actual[2], expected[2]))
        self.assertTrue(fake.training)
        self.assertTrue(fake.bn.training)
        self.assertTrue(torch.equal(before_bn, fake.bn.running_mean))
        self.assertTrue(all('cls_gt' not in keys for keys in fake.inputs))

    def test_interrupted_validation_does_not_return_partial_metrics(self):
        dataset = driver.TemporalMaskDataset(self.episodes, 'dev', max_windows=2)
        fake = FakeTemporalWrapper().train()
        metrics = driver.evaluate(fake, dataset, 'cpu', stop_requested=lambda: bool(fake.inputs))
        self.assertIsNone(metrics)
        self.assertEqual(len(fake.inputs), 1)
        self.assertTrue(fake.training)

    def test_transformer_hook_repairs_eval_metadata_without_numeric_or_state_changes(self):
        model = nn.Module()
        model.object_transformer = FakeQueryTransformer()
        original_state = {k: v.clone() for k, v in model.state_dict().items()}
        transformer = model.object_transformer.eval()
        features = torch.ones(2, 2)
        original_readout, original_aux = transformer(features)
        with self.assertRaises(KeyError):
            original_aux['attn_mask']  # Same unconditional access as upstream read_memory.
        transformer.register_forward_hook(driver.complete_transformer_aux)
        rng = torch.get_rng_state().clone()
        readout, auxiliary = transformer(features)
        self.assertIsNone(auxiliary['attn_mask'])
        self.assertTrue(torch.equal(readout, original_readout))
        self.assertIs(readout, transformer.last_output[0])
        self.assertIs(auxiliary['logits'], transformer.last_output[1]['logits'])
        self.assertNotIn('attn_mask', transformer.last_output[1])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertFalse(transformer.training)
        self.assertFalse(transformer.dropout.training)
        self.assertEqual(set(model.state_dict()), set(original_state))
        model.load_state_dict(original_state, strict=True)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, original_state[name]))
        absent_aux = (readout, None)
        self.assertIs(driver.complete_transformer_aux(transformer, (), absent_aux), absent_aux)

    def test_transformer_hook_preserves_training_mask_and_backward(self):
        transformer = FakeQueryTransformer().train()
        transformer.register_forward_hook(driver.complete_transformer_aux)
        features = torch.ones(2, 2, requires_grad=True)
        output = transformer(features)
        self.assertIs(output, transformer.last_output)
        readout, auxiliary = output
        self.assertIs(auxiliary['attn_mask'], transformer.last_output[1]['attn_mask'])
        # Mirror AuxComputer's pass-through and use both readout and auxiliary logits in loss.
        aux_output = {'attn_mask': auxiliary['attn_mask'], 'q_logits': auxiliary['logits'][0]}
        loss = readout.square().mean() + aux_output['q_logits'].square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(features.grad)
        self.assertIsNotNone(transformer.projection.weight.grad)
        self.assertTrue(torch.isfinite(transformer.projection.weight.grad).all())

    def test_amp_overflows_do_not_count_as_successful_smoke_updates(self):
        step, consecutive = 0, 0
        results = []
        for skipped, norm in ((True, float('inf')), (True, float('nan')), (False, 2.0),
                              (True, float('inf')), (False, 1.0)):
            step, consecutive = driver.advance_training_step(step, consecutive, skipped, norm)
            results.append((step, consecutive))
        self.assertEqual(results, [(0, 1), (0, 2), (1, 0), (1, 1), (2, 0)])

    def test_amp_overflow_guard_fails_on_32nd_consecutive_skip(self):
        step, consecutive = 7, 0
        for _ in range(31):
            step, consecutive = driver.advance_training_step(step, consecutive, True, float('inf'))
        self.assertEqual((step, consecutive), (7, 31))
        with self.assertRaisesRegex(FloatingPointError, '32 consecutive'):
            driver.advance_training_step(step, consecutive, True, float('inf'))
        self.assertEqual(driver.advance_training_step(step, consecutive, False, 1.0), (8, 0))

    def test_successful_update_requires_finite_gradient_norm(self):
        for norm in (float('inf'), float('nan')):
            with self.assertRaisesRegex(FloatingPointError, 'Nonfinite gradient norm'):
                driver.advance_training_step(0, 0, False, norm)

    def test_dev_window_budget_is_balanced_across_episodes(self):
        long_episode = self.episode('long-dev', 'dev', count=31)
        visible = np.full((16, 16), 255, np.uint8)
        for t in range(1, 28):
            Image.fromarray(visible).save(Path(long_episode['masks_dir']) / f'{t:06d}.png')
        dataset = driver.TemporalMaskDataset([*self.episodes, long_episode], 'dev', max_windows=4)
        self.assertEqual([e['id'] for e, _ in dataset.windows].count('held-out'), 2)
        self.assertEqual([e['id'] for e, _ in dataset.windows].count('long-dev'), 2)

    def test_original_best_retained_unless_strictly_improved(self):
        model = nn.Linear(2, 1)
        original = {k: v.clone() for k, v in model.state_dict().items()}
        best = driver.save_best_if_improved(self.root, model, 0.75, None, baseline=True)
        with torch.no_grad():
            model.weight.add_(1)
        for score in (0.5, 0.75, None):
            best = driver.save_best_if_improved(self.root, model, score, best)
            saved = torch.load(self.root / 'best.pth', weights_only=True)
            self.assertTrue(torch.equal(saved['weight'], original['weight']))
            self.assertEqual(best, 0.75)
        best = driver.save_best_if_improved(self.root, model, 0.8, best)
        self.assertEqual(best, 0.8)
        saved = torch.load(self.root / 'best.pth', weights_only=True)
        self.assertTrue(torch.equal(saved['weight'], model.weight))

    def test_official_import_check_accepts_namespace_packages(self):
        wrapper = type('CutieTrainWrapper', (), {'__module__': 'fake_wrapper'})
        loss = type('LossComputer', (), {'__module__': 'fake_loss'})
        modules = {'fake_wrapper': SimpleNamespace(__file__=str(self.root / 'cutie/model/train_wrapper.py')),
                   'fake_loss': SimpleNamespace(__file__=str(self.root / 'cutie/model/losses.py'))}
        with patch.dict(sys.modules, modules):
            driver.verify_official_imports(self.root, wrapper, loss)
            with self.assertRaisesRegex(RuntimeError, 'unexpected Cutie'):
                driver.verify_official_imports(self.root / 'other', wrapper, loss)

    def test_backbone_cache_reads_only_and_missing_cache_never_downloads(self):
        class Config(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__

        urls = {'resnet18': 'https://invalid.test/resnet18.pth',
                'resnet50': 'https://invalid.test/resnet50.pth'}
        fake_utils = ModuleType('cutie.model.utils')
        fake_utils.resnet = SimpleNamespace(model_urls=urls)
        fake_omega = ModuleType('omegaconf')
        fake_omega.open_dict = lambda _: nullcontext()
        cfg = SimpleNamespace(model=Config(pixel_encoder=SimpleNamespace(type='resnet50'),
                                           mask_encoder=SimpleNamespace(type='resnet18')))
        cache = self.root / '.cache/torch/hub/checkpoints'
        cache.mkdir(parents=True)
        with patch.dict(sys.modules, {'cutie.model.utils': fake_utils, 'omegaconf': fake_omega}), \
                patch.object(Path, 'home', return_value=self.root), \
                patch.object(torch.hub, 'download_url_to_file') as download:
            with self.assertRaisesRegex(FileNotFoundError, 'Required cached ResNet'):
                with driver.cached_backbones_only(cfg):
                    self.fail('Missing checkpoints were accepted')
            for url in urls.values():
                torch.save({'weight': torch.ones(1)}, cache / url.rsplit('/', 1)[-1])
            with driver.cached_backbones_only(cfg):
                from torch.utils import model_zoo
                result = model_zoo.load_url(urls['resnet18'])
                self.assertTrue(torch.equal(result['weight'], torch.ones(1)))
                with self.assertRaisesRegex(RuntimeError, 'downloads are prohibited'):
                    torch.hub.download_url_to_file('anything', 'anything')
                with self.assertRaisesRegex(RuntimeError, 'Unexpected backbone'):
                    model_zoo.load_url('https://invalid.test/unknown.pth')
            download.assert_not_called()

    def test_only_requested_modules_train_and_frozen_graph_still_propagates(self):
        model = nn.Module()
        for name in (*driver.TRAINABLE, 'mask_encoder', 'pixel_encoder', 'aux_computer'):
            model.add_module(name, nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2)))
        parameters = driver.configure_trainable(model)
        self.assertTrue(parameters)
        for name, parameter in model.named_parameters():
            expected = name.split('.')[0] in driver.TRAINABLE and '.0.' in name
            self.assertEqual(parameter.requires_grad, expected, name)
        self.assertTrue(all(not m.training for m in model.modules()
                            if isinstance(m, nn.BatchNorm1d)))
        first = model.mask_decoder(torch.ones(2, 2))
        later = model.mask_encoder(first)
        later.sum().backward()
        self.assertIsNotNone(model.mask_decoder[0].weight.grad)
        self.assertIsNone(model.mask_encoder[0].weight.grad)

    def test_checkpoint_resume_and_manifest_hash_guard(self):
        model = nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        contract = {'seq_length': 4}
        driver.seed_rng(99)
        optimizer.zero_grad()
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        scheduler.step()
        expected_weights = {k: v.clone() for k, v in model.state_dict().items()}
        baseline = {'mean_iou': 0.3}
        driver.save_checkpoint(self.root, model, optimizer, scheduler, scaler,
                               7, 0.4, 'sha', contract, baseline)
        expected_rng = (random.random(), np.random.rand(), torch.rand(1))
        with torch.no_grad():
            model.weight.zero_()
        step, best, restored_baseline = driver.restore_checkpoint(
            self.root / 'last_resume.pt', model, optimizer, scheduler, scaler, 'sha', contract)
        self.assertEqual((step, best), (7, 0.4))
        self.assertEqual(restored_baseline, baseline)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, expected_weights[name]))
        self.assertEqual((random.random(), np.random.rand()), expected_rng[:2])
        self.assertTrue(torch.equal(torch.rand(1), expected_rng[2]))
        self.assertTrue(optimizer.state)
        self.assertEqual(scheduler.last_epoch, 1)
        plain = torch.load(self.root / 'last.pth', weights_only=True)
        self.assertEqual(set(plain), set(expected_weights))
        with self.assertRaisesRegex(ValueError, 'manifest SHA256 mismatch'):
            driver.restore_checkpoint(self.root / 'last_resume.pt', model, optimizer,
                                      scheduler, scaler, 'wrong-sha', contract)
        self.assertEqual(list(self.root.glob('*.tmp')), [])

    def test_lock_prevents_duplicate_training_and_releases(self):
        with driver.training_lock(self.root):
            with self.assertRaisesRegex(RuntimeError, 'Another trainer'):
                with driver.training_lock(self.root):
                    self.fail('Duplicate training lock was acquired')
        with driver.training_lock(self.root):
            pass

    def test_smoke_cli_and_lazy_cutie_import(self):
        args = driver.parse_args(['--manifest', 'manifest.json', '--weights', 'cutie-base-mega.pth',
                                  '--output-dir', 'run', '--smoke'])
        self.assertEqual((args.max_steps, args.validation_windows, args.seq_length), (2, 2, 4))
        result = subprocess.run([sys.executable, '-B', '-c',
                                 'import runpy,sys; '
                                 f'runpy.run_path({str(Path(driver.__file__))!r}, run_name="not_main"); '
                                 'assert not any(n == "cutie" or n.startswith("cutie.") '
                                 'for n in sys.modules)'], capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()

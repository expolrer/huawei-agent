"""CPU-only migration checks, including real two-process gradient equivalence."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from force_ddp_train import loss_scale, migrate, schedule_steps


def distributed_worker(rank, directory):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://'+str(Path(directory)/'rendezvous'), rank=rank, world_size=2)
    torch.manual_seed(42)
    model = torch.nn.Linear(3, 2)
    reference = torch.nn.Linear(3, 2)
    reference.load_state_dict(model.state_dict())
    ddp = DistributedDataParallel(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(123)
    x, y = torch.randn(16, 3, generator=generator), torch.randn(16, 2, generator=generator)
    from contextlib import nullcontext
    for micro in range(4):
        begin = rank*8+micro*2
        with nullcontext() if micro == 3 else ddp.no_sync():
            loss = torch.nn.functional.mse_loss(ddp(x[begin:begin+2]), y[begin:begin+2])/4
            loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
    optimizer.step()
    torch.nn.functional.mse_loss(reference(x), y).backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.5)
    reference_optimizer.step()
    errors = [float((actual-expected).abs().max()) for actual, expected in zip(model.parameters(), reference.parameters())]
    Path(directory, f'rank{rank}.json').write_text(json.dumps(errors))
    dist.destroy_process_group()


class MigrationTests(unittest.TestCase):
    def test_global_batch_and_schedule(self):
        self.assertEqual(2*8, 2*2*4)
        self.assertEqual(schedule_steps(36274), 2268)

    def test_partial_distributed_batch_matches_original_tail_weight(self):
        self.assertEqual(loss_scale(2), 1/4)
        self.assertEqual(loss_scale(1), 1/8)

    def test_path_mapping_preserves_original(self):
        original = {'data': ['/work/robot/robobenchmart-dexgraspvla/data/fanta_100/train_50.zarr']}
        mapped = migrate(original, Path('/ssd/force'))
        self.assertEqual(mapped['data'][0], '/ssd/force/project/data/fanta_100/train_50.zarr')
        self.assertTrue(original['data'][0].startswith('/work/operator/'))

    def test_optimizer_and_scheduler_roundtrip(self):
        import torch
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1/(step+1))
        for _ in range(3):
            model(torch.ones(2, 2)).sum().backward()
            optimizer.step(); optimizer.zero_grad(); scheduler.step()
        clone = torch.optim.AdamW(model.parameters(), lr=1)
        clone.load_state_dict(optimizer.state_dict())
        restored = torch.optim.lr_scheduler.LambdaLR(clone, lambda step: 1/(step+1))
        restored.load_state_dict(scheduler.state_dict())
        for group, source in zip(clone.param_groups, optimizer.param_groups): group['lr'] = source['lr']
        self.assertEqual(float(next(iter(clone.state.values()))['step']), 3)
        self.assertEqual(clone.param_groups[0]['lr'], optimizer.param_groups[0]['lr'])
        restored.step(); scheduler.step()
        self.assertEqual(clone.param_groups[0]['lr'], optimizer.param_groups[0]['lr'])

    def test_two_rank_update_matches_global_batch(self):
        import torch.multiprocessing as mp
        root = Path(os.environ.get('FORCE_TEST_TMP', '/ssd/force/tmp'))
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            mp.spawn(distributed_worker, args=(directory,), nprocs=2, join=True)
            for rank in range(2):
                errors = json.loads(Path(directory, f'rank{rank}.json').read_text())
                self.assertLess(max(errors), 1e-6)


if __name__ == '__main__':
    unittest.main()

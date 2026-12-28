"""CPU checks for global-batch preservation and owner-safe scheduling."""
import copy
from pathlib import Path
import tempfile
import unittest

from force_flexible_train import real_batch_count
from force_sequence_agent import eligible_handoff


def gloo_gradient_worker(rank, world, rendezvous):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    torch.set_num_threads(1)
    dist.init_process_group('gloo',rank=rank,world_size=world,init_method='file://'+rendezvous)
    torch.manual_seed(42)
    model=DDP(torch.nn.Linear(3,2).double())
    for total in [16,2]:
        data=torch.arange(48,dtype=torch.float64).reshape(16,3)/20
        target=data[:,:2]/3
        indices=list(range(rank,total,world))
        real=len(indices)
        if not indices:indices=[0]
        model.zero_grad(set_to_none=True)
        loss=(model(data[indices])-target[indices]).square().mean()
        (loss*real/(16//world)).backward()
        reference=copy.deepcopy(model.module)
        reference.zero_grad(set_to_none=True)
        loss=(reference(data[:total])-target[:total]).square().mean()*total/16
        loss.backward()
        for a,b in zip(model.module.parameters(),reference.parameters()):
            torch.testing.assert_close(a.grad,b.grad,rtol=1e-10,atol=1e-10)
    dist.destroy_process_group()


class SequenceTests(unittest.TestCase):
    def test_tail_counts(self):
        self.assertEqual([real_batch_count(36274,4,r,4,2267) for r in range(4)],[1,1,0,0])
        self.assertEqual([real_batch_count(36274,2,r,8,2267) for r in range(2)],[1,1])

    def test_all_ranks_cover_each_sample_once(self):
        self.assertEqual(sum(real_batch_count(36274,4,r,4,i) for r in range(4) for i in range(2268)),36274)

    def test_two_and_four_rank_global_batches_match(self):
        import torch
        from torch.utils.data import DistributedSampler
        n=36274
        for epoch in [0,78,124]:
            expected=torch.randperm(n,generator=torch.Generator().manual_seed(42+epoch)).tolist()
            for world in [2,4]:
                ranks=[]
                for r in range(world):
                    s=DistributedSampler(range(n),num_replicas=world,rank=r,seed=42)
                    s.set_epoch(epoch);ranks.append(list(s))
                batch=16//world
                for i in range(2268):
                    actual=[]
                    for r in range(world):
                        count=real_batch_count(n,world,r,batch,i)
                        actual+=ranks[r][i*batch:i*batch+count]
                    self.assertEqual(sorted(actual),sorted(expected[i*16:(i+1)*16]))

    def test_gloo_two_and_four_rank_gradients(self):
        import torch.multiprocessing as mp
        for world in [2,4]:
            with tempfile.TemporaryDirectory(dir='/ssd/force/tmp') as d:
                mp.spawn(gloo_gradient_worker,args=(world,str(Path(d)/'gloo')),nprocs=world,join=True)

    def test_handoff_only_after_full_completion(self):
        self.assertTrue(eligible_handoff({'epoch':125,'next_batch':0},[0,0]))
        self.assertFalse(eligible_handoff({'epoch':78,'next_batch':1618},[0,0]))
        self.assertFalse(eligible_handoff({'epoch':125,'next_batch':0},[0,None]))
        self.assertFalse(eligible_handoff({'epoch':125,'next_batch':0},[0,1]))
        self.assertFalse(eligible_handoff({'epoch':125,'next_batch':0},[]))


if __name__=='__main__':unittest.main()

"""Separate oracle server recording every forecast before execution-prefix slicing."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from latest_oracle_controller_server import OracleController
from fetch_policy_server import ModelServer
from chunk_trace_metrics import block_metrics


class TraceController(OracleController):
    def __init__(self,checkpoint,device,chunk,trace):
        super().__init__(checkpoint,device)
        self.execution_chunk=chunk
        self.chunk_size=chunk
        self.trace=trace
        trace.mkdir(parents=True,exist_ok=True)

    def get_action(self):
        seed=int(self.observation['additional_info']['episode_seed'])
        query=int(self._action_query_index)
        raw=self.observation
        head=np.asarray(raw['vision']['cam_head']['color']).copy()
        wrist=np.asarray(raw['vision']['cam_left_wrist']['color']).copy()
        joint=np.concatenate([raw['state']['left_arm_joint_state'],raw['state']['left_ee_joint_state']]).copy()
        mask=self.current_mask.copy()
        # Original production sampling, autocast and RNG rule; only defer slicing.
        self.chunk_size=32
        try:
            full=super().get_action()
        finally:
            self.chunk_size=self.execution_chunk
        array=np.stack([np.concatenate([x['left_arm_joint_state'],x['left_ee_joint_state']]) for x in full])
        metrics=block_metrics(array,self.execution_chunk)
        folder=self.trace/f'seed_{seed:06d}';folder.mkdir(exist_ok=True)
        path=folder/f'q_{query:05d}.npz'
        if path.exists():raise RuntimeError('Refusing to overwrite a forecast trace')
        temporary=path.with_suffix('.npz.tmp')
        with temporary.open('wb') as f:
            np.savez_compressed(f,action32=array,head_rgb=head,wrist_rgb=wrist,head_mask=mask,
                robot_state=joint,episode_seed=seed,query_index=query,execution_chunk=self.execution_chunk)
        temporary.replace(path)
        record=dict(seed=seed,query_index=query,control_step=query*self.execution_chunk,
            execution_chunk=self.execution_chunk,forecast_horizon=32,trace_file=str(path),
            diffusion_seed=(seed*1_000_003+query)%(2**63-1),time=time.time(),**metrics)
        with (self.trace/'queries.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        return full[:self.execution_chunk]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--port',type=int,required=True)
    p.add_argument('--chunk',type=int,choices=[4,8,16,32],required=True)
    p.add_argument('--trace',type=Path,required=True)
    args=p.parse_args()
    model=TraceController(args.checkpoint,'cuda:0',args.chunk,args.trace)
    print('FULL_FORECAST_TRACE_SERVER_READY',flush=True)
    ModelServer(model,host='127.0.0.1',port=args.port).start()

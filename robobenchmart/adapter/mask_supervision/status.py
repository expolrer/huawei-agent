"""Read-only current-stage overview; a recovery lane supersedes its failed ancestor."""
import argparse
import json
from pathlib import Path


def overview(version):
    def read(name):
        path=version/name
        return json.loads(path.read_text()) if path.exists() else None
    queue=read('optimization_status.json') or {}
    recovery=read('grounding_recovery_status.json')
    result=dict(controller_training_resumed=False,closed_loop_evaluation_started=False,
                data=read('data/prepare_status.json'),grounding_data=read('data/grounding/render_initial_status.json'),
                sam=read('sam/status.json'),qwen=read('qwen/status.json'),
                cutie=read('cutie/progress.json'),original_queue=queue,
                gpu0_recovery=recovery,
                gpu0_effective=(recovery or queue).get('lanes',{}).get('gpu0'),
                gpu1_effective=queue.get('lanes',{}).get('gpu1'))
    result['execution_checks']={
        'sam':read('smoke/sam/status.json'),
        'qwen':read('smoke/qwen_contract/status.json'),
        'cutie_actual_updates':read('smoke/cutie_update_check/progress.json')}
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--version',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(overview(args.version),indent=2))

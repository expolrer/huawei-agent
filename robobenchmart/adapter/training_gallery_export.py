"""CPU-only video export from the four actual training Zarr stores."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import cv2
import numpy as np
import zarr

ITEMS = [('nivea', 'Nivea 润肤乳'), ('stars', 'Honey Stars 蜂蜜星星谷物'),
         ('nestle', 'Nestle Fitness 巧克力谷物'), ('slam', 'Slam 午餐肉罐头')]


def save(path, data):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def encoder(path):
    return subprocess.Popen(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error',
        '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '512x256', '-r', '20',
        '-i', '-', '-an', '-vf', 'fps=30', '-c:v', 'libx264', '-threads', '1',
        '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output; out.mkdir(parents=True, exist_ok=True)
    lock = (out/'export.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out/'manifest.json').exists():
        raise RuntimeError('Existing gallery export; inspect rather than duplicate')
    cv2.setNumThreads(1)
    stores, manifest = {}, dict(status='exporting', completed=0, total=100, items=[], episodes=[],
        source_hz=20, video_fps=30, split='train', source='actual_training_zarr',
        views=['left_base_camera_link', 'fetch_hand'], mask_view='head_only',
        original_sizes=dict(head=[256,256], wrist=[128,128]),
        third_view_available=False, updated_at=time.time())
    for item, label in ITEMS:
        folder = args.project/'data'/f'{item}_75'
        split = json.loads((folder/'split_manifest.json').read_text())
        summary = json.loads((folder/'train_25.summary.json').read_text())
        entries = split['train']['episodes']
        if len(entries) != 25 or [e['seed'] for e in entries] != summary['seeds']:
            raise ValueError('Training seed order does not match assembled store')
        if set(summary['seeds']) & {e['seed'] for e in split['validation']['episodes']}:
            raise ValueError('Training/validation overlap')
        store = zarr.open(str(folder/'train_25.zarr'), mode='r')
        ends = np.asarray(store['meta']['episode_ends'])
        starts = np.concatenate([[0], ends[:-1]])
        if len(ends) != 25 or list(ends-starts) != [e['frames'] for e in entries]:
            raise ValueError('Stored training trajectory boundaries differ from manifest')
        stores[item] = store
        manifest['items'].append(dict(id=item, label=label, count=25,
            zarr=str(folder/'train_25.zarr'), split_manifest_sha256=sha(folder/'split_manifest.json')))
        for index, (entry, start, end) in enumerate(zip(entries, starts, ends)):
            name = f'{item}_{entry["seed"]:06d}'
            report_path = Path(entry['report'])
            report = json.loads(report_path.read_text())
            if not report.get('verified'):
                raise ValueError('Training source lacks successful replay verification')
            manifest['episodes'].append(dict(id=name, item=item, label=label, ordinal=index+1,
                seed=entry['seed'], frames=entry['frames'], duration=entry['frames']/20,
                start=int(start), end=int(end), source_npz=entry['npz'],
                target_actor=entry['attempt']['target_actor'], env_id=entry['attempt']['env_id'],
                replay_verified=True, ready=False, rgb=f'media/{name}_rgb.mp4',
                mask=f'media/{name}_mask.mp4', poster=f'media/{name}.jpg'))
    save(out/'manifest.json', manifest)
    media = out/'media'; media.mkdir(exist_ok=True)
    # One episode per object first, so all four object tabs become useful early.
    jobs = sorted(manifest['episodes'], key=lambda e: (e['ordinal'], [x[0] for x in ITEMS].index(e['item'])))
    for entry in jobs:
        if (out/'STOP_EXPORT').exists():
            manifest['status']='stopped'; save(out/'manifest.json', manifest); return
        if shutil.disk_usage(out).free < 8*1024**3:
            raise OSError('Disk reserve too small; existing data retained')
        store = stores[entry['item']]['data']; start, end = entry['start'], entry['end']
        head = np.asarray(store['head_rgbm'][start:end])
        wrist = np.asarray(store['wrist_rgb'][start:end])
        state = np.asarray(store['robot_state'][start:end])
        action = np.asarray(store['action'][start:end])
        if head.shape != (entry['frames'],256,256,4) or wrist.shape != (entry['frames'],128,128,3):
            raise ValueError('Unexpected training RGB layout')
        if not np.isin(head[...,3], [0,1]).all() or not np.isfinite(action).all():
            raise ValueError('Invalid training mask or actions')
        partials = [out/entry[k].replace('.mp4', '.partial.mp4') for k in ['rgb','mask']]
        encoders = [encoder(p) for p in partials]
        first = None
        try:
            for h,w in zip(head,wrist):
                left = cv2.cvtColor(h[...,:3], cv2.COLOR_RGB2BGR)
                right = cv2.resize(cv2.cvtColor(w, cv2.COLOR_RGB2BGR), (256,256), interpolation=cv2.INTER_NEAREST)
                rgb = np.concatenate([left,right],axis=1)
                annotated = rgb.copy(); mask=h[...,3].astype(bool)
                overlay=annotated[:,:256]
                overlay[mask]=(overlay[mask].astype(np.float32)*.65+np.array([70,210,80])*.35).astype(np.uint8)
                contours,_=cv2.findContours(h[...,3].copy(),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay,contours,-1,(70,235,95),1)
                if mask.any():
                    ys,xs=np.where(mask);cv2.rectangle(overlay,(int(xs.min()),int(ys.min())),
                        (int(xs.max()),int(ys.max())),(40,220,245),1)
                encoders[0].stdin.write(rgb.tobytes());encoders[1].stdin.write(annotated.tobytes())
                if first is None:
                    first=rgb.copy()
        finally:
            for process in encoders:
                process.stdin.close()
            codes=[process.wait() for process in encoders]
        if any(codes):
            raise RuntimeError('Video encoder failed; partial files preserved')
        verification=[]
        for partial,key in zip(partials,['rgb','mask']):
            cap=cv2.VideoCapture(str(partial));fps=cap.get(cv2.CAP_PROP_FPS)
            frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));ok,_=cap.read()
            cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,frames-1));last,_=cap.read();cap.release()
            if not ok or not last or abs(fps-30)>.001 or abs(frames-entry['frames']*1.5)>2:
                raise ValueError('Export frame rate, duration or final frame verification failed')
            destination=out/entry[key];partial.replace(destination)
            verification.append(dict(path=entry[key],fps=fps,frames=frames,sha256=sha(destination)))
        cv2.imwrite(str(out/entry['poster']),first)
        entry.update(ready=True,video_verification=verification,
                     gripper_action=action[:,-1].round(4).tolist(),
                     gripper_state=state[:,-1].round(4).tolist(),
                     mask_nonempty_frames=int(np.count_nonzero(np.any(head[...,3],axis=(1,2)))))
        manifest['completed']+=1;manifest['updated_at']=time.time();save(out/'manifest.json',manifest)
        print(json.dumps(dict(item=entry['item'],seed=entry['seed'],completed=manifest['completed'])),flush=True)
    manifest.update(status='complete',updated_at=time.time());save(out/'manifest.json',manifest)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        import sys,traceback
        traceback.print_exc()
        if '--output' in sys.argv:
            out=Path(sys.argv[sys.argv.index('--output')+1]);p=out/'manifest.json'
            if p.exists():
                value=json.loads(p.read_text());value.update(status='blocked',error=repr(exc));save(p,value)
        raise

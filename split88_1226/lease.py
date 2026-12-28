"""GPU2 only. While the external job is active let a single Isaac instance run at a time."""
from pathlib import Path
import os,sys,fcntl,shutil,time,contextlib,subprocess
base=Path(__file__).resolve().parent
card_id=os.environ.get('EVAL_GPU_UUID','')
def query(fields):
 return subprocess.check_output(['nvidia-smi','-i','2','--query-gpu='+fields,'--format=csv,noheader,nounits'],text=True).strip()
def busy():
 return True  # reserve exclusive access in the portable configuration
def env():
 if not card_id or query('uuid')!=card_id: raise RuntimeError('Set EVAL_GPU_UUID to the UUID of GPU 2')
 return dict(os.environ,CARD='2',CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=card_id,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
def guard():
 assert not (base/'pause4090').exists()
 assert shutil.disk_usage(base).free > 38*2**30
@contextlib.contextmanager
def lease(role,minimum):
 guard()
 print('REQUEST',role,time.ctime(),flush=True)
 while os.environ.get('EVAL_WAIT_PID','').isdigit() and Path('/proc',os.environ['EVAL_WAIT_PID']).exists():time.sleep(3);guard()
 with open(base/'gpu2.lock','a') as f:
  if busy():fcntl.flock(f,fcntl.LOCK_EX)
  else:fcntl.flock(f,fcntl.LOCK_SH)
  with open(base/'gpu2_start.lock','a') as a:
   fcntl.flock(a,fcntl.LOCK_EX)
   while int(query('memory.free'))<minimum:guard();time.sleep(4)
   guard()
   print('START',role,time.ctime(),query('name,memory.free'),flush=True)
   yield f,a
  print('RELEASE',role,time.ctime(),flush=True)
def ready(a):
 fcntl.flock(a,fcntl.LOCK_UN)

"""Time-compress transit and long waits, retain closure, release, and upright pick at recorded speed."""
import cv2,json,sys,subprocess,itertools,imageio_ffmpeg,hashlib
from pathlib import Path
d=Path(sys.argv[1])
src=d/'order_review.mp4'
dst=d/'order_fast.mp4'
if dst.exists():raise FileExistsError(dst)
ledger=[json.loads(s) for s in (d/'frames.jsonl').read_text().splitlines()]
capture=cv2.VideoCapture(str(src))
fps=capture.get(cv2.CAP_PROP_FPS)
assert fps==20 and int(capture.get(cv2.CAP_PROP_FRAME_COUNT))==len(ledger)
encoder=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1920x960','-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)],stdin=subprocess.PIPE)
kept=[]
try:
    for (index,stage),block in itertools.groupby(ledger,lambda v:(v[1],v[2])):
        group=list(block)
        for t,row in enumerate(group):
            factor={'start':2,'base':3,'back_out':5,'aisle':7,'lift':3,'inspect':7,'standby':4,'home':5,'lower':3,'carry':4,'recover':5}.get(stage,1)
            if stage=='recover' and 385<=t<=605:factor=1
            if stage=='lower' and len(group)-t<=20:factor=1
            if stage=='settle' and t>40:factor=3
            if not capture.grab():raise RuntimeError('decode failed')
            if t%factor and t!=len(group)-1:continue
            ok,im=capture.retrieve()
            if not ok:raise RuntimeError('decode failed')
            cv2.putText(im,f'{factor}x',(25,53),cv2.FONT_HERSHEY_DUPLEX,1.2,(0,0,0),5,cv2.LINE_AA)
            cv2.putText(im,f'{factor}x',(25,53),cv2.FONT_HERSHEY_DUPLEX,1.2,(255,255,255),2,cv2.LINE_AA)
            encoder.stdin.write(im.tobytes())
            kept.append(row[0])
finally:
    capture.release()
    encoder.stdin.close()
    status=encoder.wait()
if status:raise RuntimeError(status)
(d/'fast_frame_ids.json').write_text(json.dumps(kept))
print(len(ledger),len(kept),dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest())

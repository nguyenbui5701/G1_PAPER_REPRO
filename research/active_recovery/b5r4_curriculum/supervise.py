"""Bounded owner runtime, separate process group, no automatic retry."""
import json, os, selectors, shutil, signal, subprocess, sys, time
from pathlib import Path
DEADLINE=7200;CAP=512*1024**2;LOG_CAP=16*1024**2;RESERVE=2*1024**3;GPU_TOTAL=12288

def gpu():
    out=subprocess.check_output(['nvidia-smi','--query-gpu=memory.total,memory.used','--format=csv,noheader,nounits'],text=True,timeout=8)
    rows=[tuple(int(x.strip()) for x in l.split(',')) for l in out.splitlines() if l.strip()]
    if len(rows)!=1 or rows[0][0]!=GPU_TOTAL:raise RuntimeError('GPU_LAYOUT:'+str(rows))
    return rows[0][1]

def size(p):
    n=0
    for x in p.rglob('*'):
        try:
            if x.is_file():n+=x.stat().st_size
        except FileNotFoundError:pass
    return n

def main(work,cmd):
    started=time.monotonic();peak=0;child=None;reason='PRECHECK';rc=1
    log=work/'runtime.log';samples=0
    def check():
        nonlocal peak,samples
        used=gpu();peak=max(peak,used);samples+=1
        if used>=GPU_TOTAL*.95:raise RuntimeError('GPU_MEMORY_CAP')
        if shutil.disk_usage(work).free<RESERVE:raise RuntimeError('DISK_RESERVE')
        if size(work)>CAP:raise RuntimeError('OUTPUT_CAP')
        if log.exists() and log.stat().st_size>LOG_CAP:raise RuntimeError('LOG_CAP')
        if time.monotonic()-started>DEADLINE:raise RuntimeError('WATCHDOG')
    def terminate(*_):raise RuntimeError('OWNER_INTERRUPTED')
    signal.signal(signal.SIGTERM,terminate);signal.signal(signal.SIGINT,terminate)
    try:
        check();child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True,bufsize=0)
        sel=selectors.DefaultSelector();sel.register(child.stdout,selectors.EVENT_READ);last=0.
        with log.open('xb') as f:
            while True:
                if time.monotonic()-last>=1.:check();last=time.monotonic()
                for key,_ in sel.select(timeout=.2):
                    data=os.read(key.fileobj.fileno(),65536)
                    if not data:sel.unregister(key.fileobj);continue
                    if f.tell()+len(data)>LOG_CAP:raise RuntimeError('LOG_CAP')
                    f.write(data);f.flush();sys.stdout.buffer.write(data);sys.stdout.buffer.flush()
                if child.poll() is not None and not sel.get_map():break
        rc=child.wait();check();reason='COMPLETE' if rc==0 else 'WORKER_STOP';
        if rc==0 and not (work/'worker_complete.json').is_file():rc=1;reason='MISSING_WORKER_COMPLETE'
    except BaseException as e:
        reason=type(e).__name__+': '+str(e);rc=1
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        print('B5_R4_SUPERVISOR_STOP',reason,flush=True)
    finally:
        # If partial, never infer zero SGD from absent final training report.
        (work/'terminal.json').write_text(json.dumps(dict(exit_code=rc,reason=reason,elapsed_seconds=time.monotonic()-started,peak_sampled_gpu_mib=peak,gpu_samples=samples,worker_complete=(work/'worker_complete.json').is_file(),training_report_present=(work/'training.json').is_file(),partial_updates_unknown=rc!=0 and (work/'initial.json').is_file() and not (work/'training.json').is_file(),no_auto_retry=True),indent=2)+'\n')
    return rc
if __name__=='__main__':sys.exit(main(Path(sys.argv[1]),sys.argv[2:]))

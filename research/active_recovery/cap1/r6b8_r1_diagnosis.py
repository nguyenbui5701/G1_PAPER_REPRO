"""Held R6B8-R1. Reuses immutable R6B8 diagnostic and original readers; zero native/fit/SGD."""
import argparse
import json
from pathlib import Path
import re
import sys
from . import r6b8_diagnosis as old
from .r6b8_replay import replay_score, RTOL, ATOL
from .r6b8_diagnosis import (require, sha, blob, canonical, git, NoNative,
    clean_native, read_pin, write_once, diagnose, PINS, DENIALS, SCOPE, CAP, RELEASE, ROOT, DOCS)

BASE = '97af1e20051452f41f7823926395c57d4869423b'
ROOT_BLOB = '27b26ecdacb786395d79046b6064e952946f3f44'
ID = 'H4IARL_CAP1_R6B8_R1_DIAG_GO'
OUT = 'm463_runs/m470_h4_m42_cap_r6b8_r1_diagnosis'
LAUNCHER = 'm463_iarl_cap1_r6b8_r1_diagnosis_launcher.sh'
PREFIX = 'research/active_recovery/cap1/'
FILES = {PREFIX+'r6b8_r1_diagnosis.py', PREFIX+'r6b8_replay.py',
         PREFIX+'test_r6b8_replay.py', LAUNCHER}
FAILED_RECEIPT = 'cec103bccbe72932c4f65929c271631c71e5570b1ca8ddadd77d1e3af63f3792'


def closed_root(original):
    require(blob(original)==ROOT_BLOB and original.endswith(b'\n'),'R1_BASE_ROOT')
    token=old.ID.encode()+b': '
    require(original.count(b'\n'+token)==1,'R1_OLD_MARKER')
    closed=original.replace(b'\n'+token,b'\n'+old.ID.removesuffix('_GO').encode()+b'_CONSUMED: ',1)
    require(not re.search(rb'(?m)^[A-Z0-9_]+_GO:',closed),'R1_ACTIVE_MARKER')
    return closed


def marker(source,launcher):
    require(re.fullmatch('[0-9a-f]{40}',source) and re.fullmatch('[0-9a-f]{64}',launcher),'R1_MARKER')
    return dict(id=ID,source_head=source,launcher_sha256=launcher,output=OUT,scope=SCOPE,
                retained_pins=PINS,prior_report_sha256='eea29390f20435e30d0dce80ddd88bcd13fd62887f27df5175d919c85e35a73b',
                failed_receipt_sha256=FAILED_RECEIPT,replay_contract=dict(rtol=RTOL,atol=ATOL),**DENIALS)


def parent(root,head):
    p=git(root,'rev-list','--parents','-n','1',head).decode().split()
    require(len(p)==2 and p[0]==head,'R1_PARENT')
    return p[1]


def admit(root,head,held):
    require(re.fullmatch('[0-9a-f]{40}',head) and git(root,'rev-parse','HEAD').decode().strip()==head
            and git(root,'symbolic-ref','--short','HEAD').decode().strip()=='experiment/b1-hardware-scaled'
            and not git(root,'status','--porcelain','--untracked-files=no')
            and not git(root,'ls-files','--others','--exclude-standard','--','research'),'R1_HEAD')
    source=head if held else parent(root,head)
    prep=parent(root,source)
    require(parent(root,prep)==BASE,'R1_PREP_PARENT')
    original=git(root,'show',BASE+':'+ROOT);closed=closed_root(original)
    require(git(root,'show',prep+':'+ROOT)==original and
            git(root,'show',source+':'+ROOT)==closed and
            git(root,'diff','--name-only',prep,source).decode().splitlines()==[ROOT],'R1_CLOSURE_DELTA')
    auth=None
    if not held:
        require(git(root,'diff','--name-only',source,head).decode().splitlines()==[ROOT],'R1_RELEASE_DELTA')
        auth=marker(source,sha((root/LAUNCHER).read_bytes()))
        require((root/ROOT).read_bytes()==closed+ID.encode()+b': '+canonical(auth),'R1_RELEASE_MARKER')
    else:
        require((root/ROOT).read_bytes()==closed,'R1_HELD_ROOT')
    changes={}
    for line in git(root,'diff','--name-status','--no-renames',BASE,prep).decode().splitlines():
        parts=line.split('\t')
        require(len(parts)==2 and parts[0] in ('A','M') and parts[1] in FILES|DOCS,'R1_INVENTORY')
        changes[parts[1]]=parts[0]
    require(FILES<=changes.keys() and all(changes[k]=='A' for k in FILES),'R1_FILES')
    for name in FILES|{ROOT}:
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                path.read_bytes()==git(root,'show',head+':'+name),'R1_SOURCE_BYTES')
        if name.endswith('.py'): compile(path.read_bytes(),name,'exec')
    return auth,dict(source_head=source,source_delta=sorted(changes),
                     source_blobs={k:blob((root/k).read_bytes()) for k in sorted(FILES)})


def retained(root):
    from . import r6b7_fit as fit, r6b7_predictor as pred
    out=root/fit.OUT
    require(out.is_dir() and not out.is_symlink() and out.resolve()==out and {p.name for p in out.iterdir()}=={'attempt.json','report.json','heads.npz'},'FIT_INVENTORY')
    files={k:(Path(str(out)+k) if k.startswith('_') else out/k) for k in PINS}
    payload={k:read_pin(p,PINS[k],2*1024**2 if k=='heads.npz' else CAP) for k,p in files.items()}
    r=json.loads(payload['report.json']);a=json.loads(payload['attempt.json']);o=json.loads(payload['_outer.receipt.json'])
    require(o['status']=='CAPTURE_COMPLETE' and o['mode']=='fit' and o['outer_rc']==o['tee_rc']==0 and o['release_head']==a['release_head']==r['release_head']==RELEASE
            and o['outer_log_sha256']==PINS['_outer.log'] and o['stored_log_bytes']==len(payload['_outer.log'])
            and o['files']=={**{k:PINS[k] for k in ('attempt.json','report.json','heads.npz')},'stop.json':None}
            and r['attempt_sha256']==PINS['attempt.json'] and r['artifact_sha256']==PINS['heads.npz']
            and a['authorization']==r['authorization'] and r['status']=='DIAGNOSTIC_PAIR_HOLD'
            and r['scope']==fit.SCOPE and all(r[k]==v for k,v in fit.DENIALS.items()),'FIT_RECEIPT')
    lines=payload['_outer.log'].splitlines()
    require(lines.count(b'CAP1_R6B7_HOST_EXIT_OK')==1 and lines.count(('CAP1_R6B7_FIT_RESULT '+PINS['report.json']).encode())==1,'FIT_LOG')
    arrays=fit.read_artifact(files['heads.npz'],PINS['heads.npz'])
    require(r['array_pins']=={k:fit.array_pin(v) for k,v in arrays.items()},'ARRAY_PINS')
    data=fit.prior_inputs(root);require(fit.data_pins(data)==r['data_pins'],'DATA_PINS')
    raw,meta,split,role,scale,target=data
    state,action=fit.unpack_arrays(arrays)
    # Full old score is verification only; no held-out data enters new diagnosis.
    score=pred.score_pair(raw,meta,split,role,arrays['latent'],scale,state[0],action[0])
    replay=replay_score(score,r['comparison'])
    for k,p in files.items(): read_pin(p,PINS[k],2*1024**2 if k=='heads.npz' else CAP)
    clean_native();return data,arrays,replay


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--expected-head',required=True);mode=p.add_mutually_exclusive_group();mode.add_argument('--source-preflight',action='store_true');mode.add_argument('--release-preflight',action='store_true');args=p.parse_args(argv)
    root=Path(__file__).resolve().parents[3];require(Path.cwd().resolve()==root,'CWD')
    clean_native();guard=NoNative();sys.meta_path.insert(0,guard)
    try:
        auth,source=admit(root,args.expected_head,args.source_preflight)
        if args.source_preflight or args.release_preflight:
            tag='CAP1_R6B8_R1_RELEASE_PREFLIGHT ' if args.release_preflight else 'CAP1_R6B8_R1_SOURCE_PREFLIGHT '
            print(tag+json.dumps(dict(source=source,scope=SCOPE,**DENIALS),sort_keys=True),flush=True);return
        out=root/OUT;require(auth is not None and out.parent.is_dir() and not out.parent.is_symlink() and out.parent.resolve()==out.parent,'OUTPUT')
        out.mkdir(exist_ok=False);ap=write_once(out/'attempt.json',dict(authorization=auth,release_head=args.expected_head,source=source))
        try:
            data,arrays,replay=retained(root);pins=[sha(x.tobytes()) for x in data]+[sha(arrays[k].tobytes()) for k in sorted(arrays)]
            result=diagnose(data,arrays);clean_native()
            require(pins==[sha(x.tobytes()) for x in data]+[sha(arrays[k].tobytes()) for k in sorted(arrays)],'MUTATION')
            result.update(score_replay=replay,authorization=auth,release_head=args.expected_head,attempt_sha256=ap,scope=SCOPE,source=source,retained_pins=PINS)
            rp=write_once(out/'report.json',result);require(json.loads((out/'report.json').read_bytes())==result and sha((out/'report.json').read_bytes())==rp,'REPORT_READBACK')
            print('CAP1_R6B8_R1_DIAGNOSTIC_RESULT '+rp,flush=True)
        except BaseException as exc:
            write_once(out/'stop.json',dict(status='STOP',attempt_sha256=ap,error=repr(exc)[:2048],**DENIALS));raise
    finally:sys.meta_path.remove(guard)


if __name__=='__main__':main()

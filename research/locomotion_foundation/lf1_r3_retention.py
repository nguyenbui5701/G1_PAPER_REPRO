"""Owner-invoked R2 duplicate retention; no native, optimizer or marker authority."""
import json,os,stat,subprocess,sys,zipfile
from pathlib import Path
from .lf1_r3_archive import R2Archive,LEAVES,P,need,sha,regular,identity,stream,safe_path,ARCHIVE_BYTES,ARCHIVE_SHA

REVIEW_HEAD='2083329e0421c8fa3ddf4a143d52e9aa9a025ba5'
REVIEW_ZIP='m463_runs/lf1_p1_r3_cpu_research_2083329e0421_hkEFd6rl.zip'
REVIEW_SHA='20459f0e1b112ec1ecc1f350c35f358a4d97cec1a5b2dfd04d02e6ad6f0d68d2'
RECEIPT_SHA='3cdf4c0d3164e7dc83e9695c3a71a0cdb2e0e26638ccb5f08083349232aabd0f'
REPORT_SHA='d2b70e13f6c5d874e5967941dcfbd866b52debe6b50361b3145a95cf189c870e'
LOG_SHA='9e2aa9d7c9c4a95cd572aa21545ddca69d2554c98256baae4701c9ede4d0211a'

def bind_review(root):
    path=safe_path(root,REVIEW_ZIP)
    with regular(path) as (f,s):
        need(s.st_size==6855,'R3 compact archive size')
        raw=f.read()
    need(sha(raw)==REVIEW_SHA,'R3 compact archive pin')
    import io
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=z.namelist()
        pins={'static.receipt':RECEIPT_SHA,'r3.report.txt':REPORT_SHA,'static.log':LOG_SHA}
        need(len(names)==4 and set(names)==set(pins)|{'SHA256SUMS'} and all(x.file_size<=65536 for x in z.infolist()),'review inventory')
        need(z.testzip() is None,'review CRC')
        need(z.read('SHA256SUMS')==''.join(pins[n]+'  '+n+'\n' for n in sorted(pins)).encode(),'review manifest')
        for n,h in pins.items():need(sha(z.read(n))==h,'review member')
        r=json.loads(z.read('static.receipt'));p=json.loads(z.read('r3.report.txt'))
        need(r['status']=='COMPLETE' and r['body_rc']==r['tee_rc']==0 and r['source_head']==REVIEW_HEAD
             and r['focused_expected']==r['focused_unique_pass']==11
             and r['integrated_static_admission'] is False and r['zero_backward'] is True and r['zero_native'] is True
             and r['zero_ppo_sgd'] is True and r['files_deleted']==0,'R3 receipt')
        a=p['archive']
        need(a['archive_sha256']==ARCHIVE_SHA and a['verified_members']==59 and set(a['present_leaf_members'])==LEAVES
             and not a['missing_leaf_members'] and a['duplicate_bytes']==1981736252
             and p['independent_compact_report_match'] is True and p['original_pre_sgd_pass'] is False
             and p['runtime_authorized'] is False and p['production_admission'] is False,'R3 reviewed archive report')
    return dict(review_sha256=REVIEW_SHA,receipt_sha256=RECEIPT_SHA,source=REVIEW_HEAD)

def git(root,*args):
    return subprocess.check_output(['git',*args],cwd=root,text=True).strip()

def checkout(root):
    need(git(root,'symbolic-ref','--short','HEAD')=='research/iarl-foundation-first'
         and not git(root,'status','--porcelain','--untracked-files=no'),'clean retained research checkout')
    need(subprocess.run(['git','merge-base','--is-ancestor',REVIEW_HEAD,'HEAD'],cwd=root).returncode==0,'review ancestry')
    need(not git(root,'ls-files','--',str(root/'m463_runs')),'retention must not delete tracked paths')
    return git(root,'rev-parse','HEAD')

def remove_verified_leaf(a,name):
    """Only a byte-identical duplicate; trusted quiescent lab filesystem."""
    need(a.verified and name in LEAVES,'not an approved duplicate')
    a.check();p=a.local(name);size=a.z.getinfo(name).file_size
    with regular(p) as (f,s):
        need(s.st_size==size and stream(f,size)==(size,a.pins[name]),'duplicate changed')
        before=identity(s)
    a.check()
    need(identity(p.lstat())==before and stat.S_ISREG(p.lstat().st_mode),'duplicate identity drift')
    p.unlink()
    fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)
    need(not p.exists() and not p.is_symlink(),'duplicate still exists')
    return size

def run(root,mode):
    root=Path(root).resolve()
    need(mode in ('plan','apply','restore-all'),'explicit mode')
    head=checkout(root);review=bind_review(root)
    from . import native_qualification as nq
    from .lf1_seed_scope import verify_lf1_seeds
    c=nq.validate_contract(nq.exact_json((root/nq.CONTRACT).read_bytes()))
    with R2Archive(root) as a:
        initial=a.verify();extra=a.seed_metadata()
        verify_lf1_seeds(root,c,extra=extra)
        print('LF1_R3_RETENTION_PLAN '+json.dumps(dict(source=head,review=review,archive=initial,mode=mode),sort_keys=True),flush=True)
        if mode=='plan':return dict(mode=mode,deleted=0,bytes_released=0,archive=initial,runtime_authorized=False)
        if mode=='restore-all':
            for name in initial['missing_leaf_members']:
                a.restore(name)
                print('LF1_R3_RESTORED '+name,flush=True)
            after=a.verify();need(not after['missing_leaf_members'],'restore incomplete')
            verify_lf1_seeds(root,c,extra=a.seed_metadata())
            return dict(mode=mode,deleted=0,archive=after,runtime_authorized=False)
        # No automatic retry or resume after a partial deletion. Explicit
        # restore-all is available for recovery, with exclusive writes.
        need(set(initial['present_leaf_members'])==LEAVES and not initial['missing_leaf_members'],'apply requires all original copies')
        probe=P+'start.leaf'
        remove_verified_leaf(a,probe)
        a.restore(probe)
        print('LF1_R3_ACTUAL_RESTORE_PROBE_PASS '+probe,flush=True)
        need(not a.verify()['missing_leaf_members'],'restore probe verification')
        count=0;total=0
        for name in sorted(LEAVES):
            total+=remove_verified_leaf(a,name);count+=1
            print('LF1_R3_DUPLICATE_REMOVED '+name,flush=True)
        after=a.verify()
        need(count==39 and total==1981736252 and set(after['missing_leaf_members'])==LEAVES and not after['present_leaf_members'],'final retention identity')
        verify_lf1_seeds(root,c,extra=a.seed_metadata())
        a.file.seek(0);need(stream(a.file,ARCHIVE_BYTES)==(ARCHIVE_BYTES,ARCHIVE_SHA),'post retention archive pin')
        a.check();need(checkout(root)==head,'source drift')
        return dict(mode=mode,deleted=count,bytes_released=total,archive=after,
                    restore_probe_pass=True,source=head,review=review,original_status='STOP',
                    zero_native=True,zero_backward=True,zero_sgd=True,runtime_authorized=False)

if __name__=='__main__':
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and 'LF0_NATIVE_ROLE' not in os.environ,'CPU retention only')
    need(len(sys.argv)==2,'plan/apply/restore-all required')
    # No imports of JAX or runtime entrypoints. Owner must ensure no concurrent
    # modification of the retained evidence; filesystem operations are not a
    # transaction across all 39 files. Any failure leaves the archive intact.
    print('LF1_R3_RETENTION_RESULT '+json.dumps(run(Path(__file__).resolve().parents[2],sys.argv[1]),sort_keys=True,allow_nan=False),flush=True)

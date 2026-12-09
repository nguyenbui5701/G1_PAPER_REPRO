"""Exact, private supervisor source projection; never a live dispatcher."""
import ast
import hashlib
try:
    from . import scphc_r4_inventory as inventory, scphc_r4_commit_edges as edges
except ImportError:
    import scphc_r4_inventory as inventory
    import scphc_r4_commit_edges as edges

PIN = '10965d4b15e608dabca9e29fc4264e0e957704d4'
HOLD = "    raise RuntimeError('SCPHC_R4_REPAIR_SUPERVISOR_HELD')\n"
INVENTORY = "        expected={'attempt.json','admission.json','dispatch.sources.json','worker.started.json','dispatch.started.json','attempt_result.json','focused.log','producer.log','reader.log','report.json','m463_brax_ppo_instrumented.py','reader.decision.json',ns['PTR_CLEAR_LAT_POLICY'],ns['PTR_CLEAR_LAT_FULL'],ns['PTR_CLEAR_LAT_MANIFEST']}\n        files=list(out.iterdir());req({p.name for p in files}==expected and all(p.is_file() and not p.is_symlink() for p in files) and sum(p.stat().st_size for p in files)+65536<=OUTPUT_CAP,'FINAL_INVENTORY')"
PRODUCER = "        write_record(out,'attempt_result.json',dict(status='PRODUCER_COMPLETE',authorization=auth,producer_rc=0,report_sha256=file_sha(out/'report.json',REPORT_CAP)))"
PARTIAL = "        try:partial=ns['ptr_clear_lat_read_partial'](out,auth) if ns is not None else dict(status='STOP_BEFORE_ADMISSION')"


def req(ok,label):
    if not ok: raise ValueError('R4_SUPERVISOR_'+label)


def project_body(body):
    """Pure function-body projection; validates a literal entry HOLD."""
    edits = (
        ('def supervisor(root,auth):\n','def supervisor(root,auth):\n'+HOLD),
        ('deadline=time.monotonic()+WATCHDOG;ns=None','deadline=time.monotonic()+WATCHDOG;ns=None;producer_published=False'),
        (PRODUCER,PRODUCER+'\n        producer_published=True'),
        (INVENTORY,'        r4_review_inventory(out,auth,ns)'),
        (PARTIAL,'        try:partial=r4_review_stop(out,auth,ns,producer_published)'),
    )
    for old,new in edits:
        req(body.count(old)==1,'ANCHOR')
        body=body.replace(old,new,1)
    tree=ast.parse(body)
    req(len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef) and tree.body[0].name=='supervisor','SCOPE')
    req(ast.unparse(tree.body[0].body[0])=="raise RuntimeError('SCPHC_R4_REPAIR_SUPERVISOR_HELD')",'HOLD')
    compile(tree,'<R4 supervisor HELD>','exec')
    return body


def project_pinned_dispatcher(raw):
    """Validate original dispatcher blob before extracting supervisor only."""
    req(isinstance(raw,bytes),'BYTES')
    got=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    req(got==PIN,'PIN')
    src=raw.decode('utf-8');tree=ast.parse(src)
    funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='supervisor']
    req(len(funcs)==1,'FUNCTION')
    return project_body(ast.get_source_segment(src,funcs[0]))


def review_inventory(out,auth,ns):
    report=edges.read_json_bounded(out/'report.json',128*inventory.repair.MIB)
    req(report['authorization']==auth,'AUTH')
    return inventory.final_inventory(out,report,final_names=(ns['PTR_CLEAR_LAT_POLICY'],ns['PTR_CLEAR_LAT_FULL'],ns['PTR_CLEAR_LAT_MANIFEST']),verify_prefix=ns['r4_checkpoint_prefix'])


def review_stop(out,auth,ns,producer_published):
    """If producer did not durably complete, do not credit a partial disk report.
    Preserve artifacts for a later independent historical audit; no retry.
    """
    req(type(producer_published) is bool,'PRODUCER_FLAG')
    if ns is None:
        return dict(status='STOP_BEFORE_ADMISSION',credited_chunks=None,promotion_authorized=False)
    if not producer_published:
        return inventory.stop_disposition({},publication_uncertain=True,verify_prefix=None)
    path=out/'report.json'; cap=128*inventory.repair.MIB
    req(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=cap,'REPORT_FILE')
    raw=path.read_bytes(); req(0<len(raw)<=cap,'REPORT_SIZE')
    report=edges.read_json_bounded(path,cap)
    req(raw==path.read_bytes() and report['authorization']==auth,'REPORT_AUTH_OR_CHANGED')
    producer=edges.read_json_bounded(out/'attempt_result.json')
    req(type(producer.get('producer_rc')) is int and producer==dict(status='PRODUCER_COMPLETE',authorization=auth,producer_rc=0,report_sha256=edges.sha256(raw)),'PRODUCER_RESULT')
    return inventory.stop_disposition(report,publication_uncertain=False,verify_prefix=ns['r4_checkpoint_prefix'])

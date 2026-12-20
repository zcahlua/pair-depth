"""Resumable block protocol. Input ID, version and hash bind all per-case evidence."""
import os
import time
import signal
import resource
from server import archive as a
from server.symbolic import require
import inputs as I
import storage
import replay
import host
import release as output

HERE=["setup",None,None]
VERSION="Graph2Edits-PairDepth-E123-v1"


def error(exc):
    # No error messages, absolute paths, model vocabularies or chemical strings.
    stack=[]
    t=exc.__traceback__
    while t is not None:
        f=t.tb_frame.f_code.co_filename.rsplit("/",1)[-1]
        if f.endswith(".py"):
            stack.append(f+"@"+str(t.tb_lineno))
        t=t.tb_next
    print("BLOCKED",HERE[0],"block",HERE[1],"item",HERE[2],type(exc).__name__,
          " ".join(stack[-10:]),flush=True)


def initialize(root,meta):
    storage.private_dir(root)
    storage.private_dir(root/"private")
    for task in I.NAMES:
        storage.private_dir(root/"private"/task)
    storage.write_json(root/"identity.json",meta)


def execution(root,b,training,task,release,lane,workers,pilot=False):
    HERE[:]=[task,None,None]
    runtime=None
    made=skipped=0
    for index,group in I.reference_blocks(b,task,pilot):
        if index%workers!=lane:
            continue
        HERE[:]=[task,index,None]
        source=I.source_id(b,task,index)
        path=storage.paths(root,task,index)
        if path.exists() or path.is_symlink():
            storage.load(root,task,index,release,source)
            skipped+=1
            continue
        require(pilot or task=="ref_train" or index>0,"pilot receipt missing")
        if runtime is None:
            runtime=host.prepare(b,training,task=="free_valid")
        backend,slots=runtime
        start=time.monotonic()
        records=[]
        for item,entry in enumerate(I.sealed_cases(b,task,index,group)):
            HERE[2]=item
            records.append(replay.observe_case(task,entry,backend,training,slots))
        host.check_limits()
        HERE[2]=None
        h=storage.store(root,task,index,release,source,records)
        made+=1
        print("BLOCK",task,index,"rows",len(records),"sha",h[:16],
              "sec",round(time.monotonic()-start,2),"rss_kib",resource.getrusage(0).ru_maxrss,
              flush=True)
        del records,group
    require(made+skipped==len(range(lane,1 if pilot else len(I.blocks(task)),workers)),
            "exhaustion")
    print("LANE_OK",task,lane,"saved",made,"resumed",skipped,flush=True)


def verify(root,b,meta,pilot):
    HERE[:]=["pilot-check" if pilot else "verify",None,None]
    if not pilot:
        check_pilot(root,meta)
    sets,hashes=storage.census(root,b,meta["package"],pilot)
    inventory={k:dict(n=len(values),sha256=a.digest_record(values)) for k,values in hashes.items()}
    receipt=dict(meta,stages=inventory,reference_only_train=True,
                 state="PILOT_ONLY" if pilot else "VERIFIED_FULL",
                 verification="block seals + compact replay for nontrivial graphs + counter reduction",
                 independent_reaction_replay=False,
                 disjoint_train_product_sensitivity=not pilot)
    archive_sha=output.publish(root,sets,receipt,pilot)
    if pilot:
        storage.write_json(root/"pilot_verified.json",dict(meta=meta,blocks=hashes,archive=archive_sha))
    else:
        storage.write_json(root/"verified.json",dict(meta=meta,blocks=inventory,archive=archive_sha))
    print("PILOT_VERIFIED" if pilot else "VERIFIED_FULL",archive_sha,flush=True)


def check_pilot(root,meta):
    seal=a.read_json(root/"pilot_verified.json")
    require(seal["meta"]==meta and seal["archive"]==a.digest_file(root/"PILOT_ONLY.zip"),
            "pilot seal identity")
    for task in ("ref_valid","free_valid"):
        require(seal["blocks"][task]==[a.digest_file(storage.paths(root,task,0))],"pilot seal")


def fork_jobs(root,b,train,task,release,jobs):
    # Linux only. Fork before loading native chemistry or numerical libraries.
    require(1<=jobs<=4 and task in I.NAMES,"parallelism")
    if jobs==1:
        return execution(root,b,train,task,release,0,1)
    kids=set()
    def stop(signum,frame):
        raise InterruptedError("interrupted")
    old={k:signal.signal(k,stop) for k in (signal.SIGTERM,signal.SIGINT)}
    try:
        for lane in range(jobs):
            pid=os.fork()
            if pid==0:
                try:
                    signal.signal(signal.SIGTERM,signal.SIG_DFL)
                    signal.signal(signal.SIGINT,signal.SIG_DFL)
                    execution(root,b,train,task,release,lane,jobs)
                except BaseException as exc:
                    error(exc)
                    os._exit(2)
                os._exit(0)
            kids.add(pid)
        while kids:
            child,status=os.wait()
            kids.remove(child)
            require(os.waitstatus_to_exitcode(status)==0,"one lane failed")
    finally:
        for k,v in old.items():
            signal.signal(k,v)
        for pid in kids:
            try:
                os.kill(pid,signal.SIGTERM)
            except ProcessLookupError:
                pass
        for pid in kids:
            os.waitpid(pid,0)


def stage(mode,release,protocol,jobs):
    import fcntl
    root=I.OUT
    HERE[:]=["archive-metadata",None,None]
    b,training=I.metadata()
    meta=dict(version=VERSION,package=release,protocol=protocol,source_indexes=a.PINS,
              versions={k:b["environment"][k] for k in ("python","numpy","rdkit")})
    if mode=="preflight":
        HERE[0]="preflight"
        host.prepare(b,training,True)
        free=os.statvfs(root.parent)
        print("PREFLIGHT_OK",meta["versions"],"available_GiB",free.f_bavail*free.f_frsize//2**30,
              "no case files opened",flush=True)
        return
    if mode=="pilot":
        storage.private_dir(root)
    else:
        require(root.is_dir(),"pilot must come first")
        storage.private_dir(root)
    fd=os.open(root/"lock",os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=="pilot":
            initialize(root,meta)
            # Each panel runs in an isolated process to avoid module reuse.
            for task in ("ref_valid","free_valid"):
                child=os.fork()
                if child==0:
                    try:
                        execution(root,b,training,task,release,0,1,True)
                    except BaseException as err:
                        error(err)
                        os._exit(2)
                    os._exit(0)
                require(os.waitstatus_to_exitcode(os.waitpid(child,0)[1])==0,"pilot issue")
            print("PILOT_SAVED -- run verify-pilot",flush=True)
        else:
            require(a.read_json(root/"identity.json")==meta,"changed release or inputs")
            if mode in ("verify-pilot","verify"):
                verify(root,b,meta,mode=="verify-pilot")
            else:
                check_pilot(root,meta)
                fork_jobs(root,b,training,mode,release,jobs)
    finally:
        os.close(fd)

"""Server boundary for offline verification and reconstruction; no discovery or installation."""
import sys
import os
import resource
import types
import re
import zipfile
from pathlib import Path

from server import archive as a,bridge,panels
from server.symbolic import require
import inputs as I
import native

LIMIT=8*1024**3
FORBIDDEN={"torch","tensorflow","jax","cupy","models","retroexp","prepare_data","joblib"}
THREADS=("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS",
         "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","RDKIT_NUM_THREADS","GOTO_NUM_THREADS")


def entry(artifact,release):
    require(sys.platform=="linux" and os.uname().nodename.split(".")[0]=="lhu-supgpu02"
            and os.geteuid()!=0 and Path(sys.prefix)==I.ENV,"not the authorized offline host")
    require(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
            and not sys.flags.optimize,"use -I -B -S")
    require(re.fullmatch("[a-f0-9]{64}",release) and a.digest_file(artifact)==release,
            "release code hash")
    with zipfile.ZipFile(artifact) as z:
        require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),"pyz integrity")
        protocol=z.read("protocol.json")
        doc=a.loads(protocol)
    require(doc["project"]=="Graph2Edits-PairDepth-E123-v1" and doc["radius"]==2 and
            doc["legacy_indexes"]==a.PINS and doc["sizes"]==a.SIZES and doc["block"]==64 and
            doc["helpers"]==I.PINS and doc["held_out"] is False and doc["forward"] is False
            and doc["training"] is False,"frozen protocol")
    for name in THREADS:
        os.environ[name]="1"
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    cur,hard=resource.getrlimit(resource.RLIMIT_AS)
    high=min(n for n in (cur,hard,LIMIT) if n>=0)
    resource.setrlimit(resource.RLIMIT_AS,(high,high))
    check_limits()
    require(I.ROOT.resolve(strict=True)==I.ROOT and (I.ROOT/"theory_work").resolve(strict=True)
            ==I.ROOT/"theory_work","existing project directory")
    return a.sha(protocol)


def check_limits():
    require(not {k.split(".")[0] for k in sys.modules}.intersection(FORBIDDEN),"model import")
    require(0<resource.getrlimit(resource.RLIMIT_AS)[0]<=LIMIT and len(os.listdir("/proc/self/task"))==1,
            "library threads or memory limit")


def restrict(artifact,mode):
    r=I.ROOT
    paths={artifact,I.L,I.V/"manifest.json",I.V/"COMPLETE",I.V/"valid_summary.json",
           I.P/"vocab.json",I.Q/"binding.json",I.Q/"group_rules.lock.json",I.J/"identity.json",
           I.J/"references/labels.json",I.P2/"COMPLETE",I.P2/"SHA256SUMS",I.P2/"shards.sha256"}
    for d in (I.Q,I.J):
        paths.update(d/"results"/name for name in ("manifest.json","COMPLETE","SHA256SUMS"))
    if mode not in ("verify","verify-pilot"):
        paths.update(I.HELPERS/(k+".py") for k in I.PINS)
    if mode in ("pilot","preflight","free_valid"):
        paths.add(r/"inputs/epoch_123.pt")
    if mode in I.NAMES or mode=="pilot":
        task="free_valid" if mode=="pilot" else mode
        panel=I.split_of(task)
        paths.add(I.J/"references"/(panel+".jsonl"))
        for i in range(1 if mode=="pilot" else len(I.blocks(task))):
            x,y,u,v=I.segments(task,i)
            paths.update((I.Q/x,I.Q/y,I.J/u,I.J/v))
        if task=="free_valid":
            paths.update(I.part_name(j) for j in range(64 if mode=="pilot" else 4998))
    # Paths from manifests are never treated as commands or new read grants.
    def audit(event,args):
        if event=="import" and args[0].split(".")[0] in FORBIDDEN:
            raise RuntimeError("excluded runtime")
        if event in ("socket.connect","socket.bind","socket.getaddrinfo","os.system","os.exec",
                     "os.posix_spawn","subprocess.Popen"):
            raise RuntimeError("forbidden external action")
        if event=="open" and isinstance(args[0],(str,bytes)):
            p=Path(os.path.abspath(os.fsdecode(args[0])))
            write=bool(args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_APPEND|os.O_TRUNC))
            if write and p!=Path("/dev/null"):
                require(mode!="preflight" and I.OUT in p.parents,"forbidden write")
            if r in p.parents and I.OUT not in p.parents and p!=I.OUT:
                require(p in paths,"not a bound source")
            if p.suffix.lower() in (".pt",".pkl",".pickle",".pth",".ckpt"):
                require(p in paths,"not a bound artifact")
    sys.addaudithook(audit)


def prepare(b,training,need_slots):
    # No unpickling. T3's pinned literal opcode scanner extracts label tables
    # from four tiny legacy headers. Full bytes are only streamed for hashing.
    slots=None
    if need_slots:
        a.physical(I.ROOT/"inputs/epoch_123.pt")
        slots=native.verified_table(I.ROOT,I.C,training)
    sources={}
    for name,pin in I.PINS.items():
        p=I.HELPERS/(name+".py")
        sources[name]=(p,I.pinned(p,pin,1<<20))
    sp=I.ENV/"lib/python3.12/site-packages"
    require(sp.resolve(strict=True)==sp and "utils" not in sys.modules,"runtime binding")
    sys.path.append(str(sp))
    import numpy as np
    from rdkit import Chem,rdBase
    require(all(sp in Path(m.__file__).resolve().parents for m in (np,Chem,rdBase)),
            "unexpected native source")
    rdBase.DisableLog("rdApp.*")
    pkg=types.ModuleType("utils")
    pkg.__path__=[]
    sys.modules["utils"]=pkg
    for name,(path,body) in sources.items():
        m=types.ModuleType("utils."+name)
        m.__file__=str(path)
        m.__package__="utils"
        setattr(pkg,name,m)
        sys.modules[m.__name__]=m
        exec(compile(body,str(path),"exec"),m.__dict__)
    backend=bridge.bind_offline(b,Chem,rdBase,pkg.mol_features,pkg.reaction_actions,pkg.chem,np)
    if need_slots:
        panels.checked_vocabulary(training,slots,backend)
    check_limits()
    return backend,slots

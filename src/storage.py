"""Append-only completed blocks. Equal completed artifacts are checked, never replaced."""
import gzip
import io
import os
import uuid
from server import archive as a
from server.symbolic import require
import inputs
import reduce
import second_pass


def private_dir(path):
    require(not path.is_symlink(),"output directory is a symlink")
    if not path.exists():
        path.mkdir(mode=0o700,exist_ok=True)
    require(path.is_dir() and path.resolve(strict=True)==path and path.stat().st_uid==os.geteuid()
            and (path.stat().st_mode&0o077)==0,"nonprivate directory")


def same_file(path):
    return a.physical(path).stat().st_uid==os.geteuid() and (path.stat().st_mode&0o077)==0


def atomic(path,data):
    """Publish by exclusive link, including on concurrent or resumed runs."""
    require(path.is_absolute() and path.parent.resolve(strict=True)==path.parent,"physical directory")
    require(not path.is_symlink(),"refuse symlink output")
    if path.exists():
        require(same_file(path) and a.digest_file(path)==a.sha(data),"different existing output")
        return a.sha(data)
    tmp=path.with_name("partial_"+uuid.uuid4().hex)
    with tmp.open("xb") as stream:
        os.fchmod(stream.fileno(),0o600)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(tmp,path)
    tmp.unlink()   # Only our own temporary directory entry after an exclusive publish.
    fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return a.sha(data)


def write_json(path,d):
    return atomic(path,a.canonical(d)+b"\n")


def seal(d):
    return a.canonical(dict(sha=a.digest_record(d),data=d))+b"\n"


def unseal(raw):
    d=a.loads(raw)
    require(set(d)=={"sha","data"} and d["sha"]==a.digest_record(d["data"]),"receipt digest")
    return d["data"]


def paths(root,task,i):
    require(type(i) is int and 0<=i<len(inputs.blocks(task)),"block number")
    return root/"private"/task/f"{i:06d}.json.gz"


def store(root,task,i,release,source,rows):
    n=inputs.blocks(task)[i]
    require(len(rows)==n and [v["idx"] for v in rows]==list(range(i*64,i*64+n)),
            "block count or order")
    c=reduce.assemble(rows,task,i*64)
    reduce.check_totals(c,task,n)
    payload=dict(task=task,part=i,release=release,source=source,counters=c,records=rows)
    raw=gzip.compress(seal(payload),compresslevel=4,mtime=0)
    return atomic(paths(root,task,i),raw)


def load(root,task,i,release,source):
    path=paths(root,task,i)
    require(same_file(path) and path.stat().st_size<=256<<20,"private block integrity")
    raw=path.read_bytes()
    with gzip.GzipFile(fileobj=io.BytesIO(raw),mode="rb") as stream:
        text=stream.read((512<<20)+1)
    require(len(text)<=512<<20,"unpacked block resource limit")
    d=unseal(text)
    require(d["task"]==task and d["part"]==i and d["release"]==release and d["source"]==source,
            "block binding")
    n=inputs.blocks(task)[i]
    require(len(d["records"])==n,"block size")
    actual=reduce.assemble(d["records"],task,i*64)
    reduce.check_totals(actual,task,n)
    require(a.canonical(actual)==a.canonical(d["counters"]),"state-to-counter reaggregation")
    return actual,d["records"],a.sha(raw)


def ident(row):
    return row["source"],row["identity"],row["cluster"],row["matched"]


def scan(root,task,binding,release,pilot=False,train=None):
    tables=[]
    overlap=[]
    hashes=[]
    items=[]
    for i in range(1 if pilot else len(inputs.blocks(task))):
        counts,rows,sig=load(root,task,i,release,inputs.source_id(binding,task,i))
        if train is not None:
            overlap.extend(reduce.assemble([r],task,r["idx"]) for r in rows if r["cluster"] in train)
        audited=sum(second_pass.check(f) for r in rows for f in r["frames"])
        require(audited==reduce.get(counts,"all/scope","nontrivial"),"second-pass denominator")
        tables.append(counts)
        hashes.append(sig)
        items.extend(ident(r) for r in rows)
    n=64 if pilot else a.SIZES[inputs.split_of(task)]
    require(len(items)==len({v[1] for v in items})==n and
            all(0<r[0]<=a.RAW[inputs.split_of(task)] for r in items)
            and all(x[0]<y[0] for x,y in zip(items,items[1:])),"identity chain")
    if not pilot:
        require(len({v[2] for v in items})==(39715 if task=="ref_train" else 4990),"products")
    totals=reduce.merged(tables)
    reduce.check_totals(totals,task,n)
    if train is not None:
        require(len(overlap)==63,"known product overlap")
        repeated=reduce.merged(overlap)
        for name,values in list(totals.items()):
            if name.startswith("all/"):
                sub={k:n-reduce.get(repeated,name,k) for k,n in values.items()}
                require(all(n>=0 for n in sub.values()),"overlap accounting")
                totals["unseen_product/"+name[4:]]=sub
        require(totals["unseen_product/reactions"]["n"]==4935,"product-disjoint sensitivity")
    return totals,items,hashes


def census(root,binding,release,pilot=False):
    sets,identities,hashes={},{},{}
    for task in (("ref_valid","free_valid") if pilot else inputs.NAMES):
        prior={v[2] for v in identities["ref_train"]} if "ref_train" in identities else None
        sets[task],identities[task],hashes[task]=scan(root,task,binding,release,pilot,prior)
    require(identities["ref_valid"]==identities["free_valid"],"two valid streams changed")
    reduce.historical(sets,pilot)
    return sets,hashes

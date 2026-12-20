"""No path discovery. Only authenticated train/valid reference blocks and valid parent traces."""
import io
import gzip
import re
from pathlib import Path
from server import archive as a, panels
from server.symbolic import require
import native

ROOT=Path("/home/data/lulei/graph2edit-theory1")
ENV=Path("/home/chenrq/miniforge3/envs/gnn270")
C=ROOT/"p1log.506GXZ/lg_compat"
V=C/"runs"/a.RUN
P=C/"runs"/a.PREP
P2=ROOT/"records/P2/valid_20261219T124108Z"
Q=ROOT/"records/P3/runs"/a.P3
J=ROOT/"records/P3_Audit/jobs"/a.AUDIT
L=J.parents[1]/"audit.lock.json"
HELPERS=C/"records/P0/snapshot/Graph2Edits-b12e973/utils"
BINDINGS=dict(P1=V,prepare=P,P3=Q,audit=J,audit_lock=L)
KEYS="split reaction_id source_row cluster_id n_edits overlong oov".split()
NAMES=("ref_train","ref_valid","free_valid")
BLOCK=64
OUT=ROOT/"theory_work/PairDepth_E123_v1"
PINS=dict(chem="b5b5d5e3acf13e40bb5f35a5320fe8fe34c18e237efb8c25b6a0905a0137724a",
          mol_features="672835415070438a04e74ecd0511e33c41b42c747a936096d7733fbee1d5036f",
          reaction_actions="af0bf6d3636ee558ce744a4ea82af75800730558b3b4c5aabc7827f16ba3a319")


def split_of(task):
    require(task in NAMES,"no such task")
    return task.split("_")[1]


def blocks(task):
    n=a.SIZES[split_of(task)]
    return tuple(min(64,n-start) for start in range(0,n,64))


def part_name(j):
    require(type(j) is int and 0<=j<a.SIZES["valid"],"part out of bounds")
    return V/"parts"/f"{j:06d}.json"


def segments(task,i):
    split=split_of(task)
    require(type(i) is int and 0<=i<len(blocks(task)),"segment out of bounds")
    pa=f"chunks/{split}/{i:06d}/"
    aa=f"segments/{split}/{i:06d}/"
    return (pa+"receipt.json",pa+"cases.jsonl.gz",aa+"index.json",aa+"audit.jsonl.gz")


def pinned(path,signature,limit=128<<20):
    require(type(signature) is str and re.fullmatch("[a-f0-9]{64}",signature) and
            0<a.physical(path).stat().st_size<=limit,"size or pin")
    with path.open("rb") as f:
        data=f.read(limit+1)
    require(len(data)<=limit and a.sha(data)==signature,"source checksum")
    return data


def signatures(body):
    ret={}
    for line in body.decode().splitlines():
        digest,sep,name=line.partition("  ")
        require(re.fullmatch("[a-f0-9]{64}",digest) and sep and name and name not in ret,"index")
        ret[name]=digest
    return ret


def metadata():
    b=a.inventory(BINDINGS)
    require(a.read_json(V/"manifest.json")["identity"]["inputs"]["epoch_123.pt"]==native.CHECKPOINT
            and b["prepared"]["vocab.json"]==native.TRAIN,"artifact identity")
    require(a.physical(P2/"COMPLETE").read_bytes()==(a.PINS["P2"]+"  SHA256SUMS\n").encode(),
            "P2 marker")
    idx=signatures(pinned(P2/"SHA256SUMS",a.PINS["P2"]))
    seals=signatures(pinned(P2/"shards.sha256",idx["shards.sha256"]))
    require(set(seals)=={str(part_name(j)) for j in range(4998)},"P2 shard list")
    b["part_hash"]=[seals[str(part_name(j))] for j in range(4998)]
    training=a.vocabulary(b)
    require(a.loads(pinned(J/"references/labels.json",b["a_index"]["references/labels.json"]))==training,
            "labels vs training")
    for place,idx,key,file in ((Q,"p_index","p_identity","binding.json"),
                               (J,"a_index","a_identity","identity.json")):
        require(a.digest_record(a.loads(pinned(place/file,b[idx][file])))==b[key],"job id")
    # Do not read the checkpoint configuration, any unsealed path or any mixed ledger.
    for split in ("train","valid"):
        require(f"references/{split}.jsonl" in b["a_index"],"reference index")
    for task in NAMES[:2]:
        for i in range(len(blocks(task))):
            x,y,u,v=segments(task,i)
            require(x in b["p_index"] and y in b["p_index"] and
                    u in b["a_index"] and v in b["a_index"],"coverage index")
    return b,training


def source_id(b,task,i):
    n=blocks(task)[i]
    x,y,u,v=segments(task,i)
    return a.digest_record([task,i,n,b["p_index"][x],b["p_index"][y],
                            b["a_index"][u],b["a_index"][v],
                            b["a_index"]["references/"+split_of(task)+".jsonl"],
                            b["part_hash"][i*64:i*64+n] if task=="free_valid" else []])


def reference_blocks(b,task,only_first=False):
    split=split_of(task)
    path=J/"references"/(split+".jsonl")
    if only_first:
        require(split=="valid","wrong pilot")
    else:
        require(a.digest_file(path)==b["a_index"]["references/"+split+".jsonl"],"reference file")
    previous=0
    with a.physical(path).open("rb",buffering=0 if only_first else -1) as f:
        for i,n in enumerate(blocks(task)):
            group=[]
            for j in range(n):
                raw=f.readline(1<<20)
                require(raw.endswith(b"\n"),"incomplete reference")
                item=a.loads(raw)
                ref=item["reference"]
                src=ref["source_row"]
                require(type(src) is int and previous<src<=a.RAW[split] and
                        ref["reaction_id"]==f"uspto_50k@{a.COMMIT}:{split}:{src}" and ref["split"]==split
                        and a.sha(item["product_key"].encode())==ref["cluster_id"] and
                        len(ref["edits"])==ref["n_edits"]==len(ref["edits_atom"])+1
                        and ref["edits"][-1]=="Terminate" and "Terminate" not in ref["edits"][:-1]
                        and ref["overlong"] is (ref["n_edits"]>9),"reference row")
                previous=src
                group.append(item)
            yield i,group
            if only_first:
                return
        require(not f.read(1),"trailing references")


def expand(raw,n):
    with gzip.GzipFile(fileobj=io.BytesIO(raw),mode="rb") as f:
        records=[]
        for _ in range(n):
            line=f.readline(16<<20)
            require(line.endswith(b"\n"),"short data segment")
            records.append(a.loads(line))
        require(not f.read(1),"extra segment record")
    return records


def sealed_cases(b,task,i,group):
    split=split_of(task)
    n=blocks(task)[i]
    require(n==len(group),"block length")
    x,y,u,v=segments(task,i)
    prior=a.loads(pinned(Q/x,b["p_index"][x]))
    audit=a.loads(pinned(J/u,b["a_index"][u]))
    refs=[w["reference"] for w in group]
    require(prior["key"]==dict(run=b["p_identity"],split=split,index=i,length=n,records=a.digest_record(refs))
            and audit["identity"]==dict(job=b["a_identity"],split=split,index=i,rows=n,
                                        source_sha256=a.digest_record(group))
            and prior["rows"]==audit["count"]==n and prior["sha256"]==b["p_index"][y]
            and audit["sha256"]==b["a_index"][v],"two independent block receipts")
    ps=expand(pinned(Q/y,b["p_index"][y]),n)
    qs=expand(pinned(J/v,b["a_index"][v]),n)
    for j,(ref,p,q) in enumerate(zip(refs,ps,qs)):
        for part in (p,q):
            require(all(part["row"][k]==ref[k] for k in KEYS)
                    and part["row"]["product_key"]==group[j]["product_key"]
                    and part["row"]["replayable"] is True
                    and len(part["steps"])==ref["n_edits"],"P3 identity")
        matched=q["row"]["reference_set_match"]
        require(type(matched) is bool and p["row"]["reference_set_match"] is matched,"matched identity")
        if split=="train":
            require("top1" not in q["row"] and "first_error" not in q["row"],"unexpected train prediction")
        else:
            require(type(q["row"]["top1"]) is int and q["row"]["top1"] in (0,1),"valid overlay")
        idx=i*64+j
        data=None
        if task=="free_valid":
            data=validate_parts(ref,q,p,idx,a.loads(pinned(part_name(idx),b["part_hash"][idx])))
        yield idx,ref,p,q,data


def validate_parts(ref, audits, prior, j, outer):
    rid = ref["reaction_id"]
    data = outer["case"]
    require(data["index"]==j and data["reaction_id"]==rid and data["run_id"]==a.RUN and
            a.digest_record(data)==outer["sha256"],"shard join")
    for item in (audits,prior):
        require(all(item["row"][k]==ref[k] for k in KEYS) and item["row"]["replayable"] is True
                and len(item["steps"])==ref["n_edits"],"row identity")
    payload = data["payload"]
    result = {}
    for name in a.STREAMS:
        body = [payload["outcome"]] if name=="outcomes" else payload[name]
        require(type(body) is list and len(body)>0,"empty trace")
        rows = []
        for item in body:
            require(item.get("reaction_id",rid)==rid and item.get("run_id",a.RUN)==a.RUN
                    and ("reaction_id" in item or name=="beam"),"payload ID")
            rows.append(dict(item,reaction_id=rid,run_id=a.RUN))
        seal = audits["streams"][name]
        require(len(rows)==seal["n"] and a.sha(b"".join(a.canonical(v)+b"\n" for v in rows))
                ==seal["sha256"],"audit trace seal")
        result[name] = rows
    outcome,hit = panels._bound_results(ref,prior,audits,result)
    require(outcome["replayable"] is True and len(result["beam"])==10*outcome["search_stats"]["expanded"]
            and len(result["beam"])==outcome["search_stats"]["candidates"],"P1 cardinalities")
    old = []
    for i,(step,pub) in enumerate(zip(prior["steps"],result["reference"])):
        atoms = pub["atom_maps"]
        require(pub["step"]==i+1 and pub["gold_edit"]==ref["edits"][i]
                and pub["edit_atom"]==(ref["edits_atom"][i] if i<len(ref["edits_atom"]) else None)
                and pub["prefix_hash"]==a.history_key(ref["product"],ref["edits"][:i],ref["edits_atom"][:i])
                and atoms[:len(old)]==old and pub["history_indices"]==
                list(range(len(old)))+[None]*(len(atoms)-len(old)), "P1 ordered history")
        require(all(step[k]==pub[k] for k in ("state_key","atom_maps","bond_maps","gold_site"))
                and step["head"]==pub["gold_head"] and step["label"]==pub["gold_label"]
                and pub["scored"] is True and pub["width"]==6*len(pub["bond_maps"])+152*len(atoms)+1,
                "P3 P1 alignment")
        old=atoms
    return outcome,hit,result["beam"]

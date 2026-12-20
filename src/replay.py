"""Reference replay, and integration with the frozen copy-only FREE auditor."""
from itertools import zip_longest
from server import archive, panels, bridge, free
from server.symbolic import require
import observe
from partitions import n_ties,join


def reference(ref,prior,audit,backend,train):
    wrong=None
    row=audit["row"]
    if ref["split"]=="valid" and row["first_error"]=="bond_site" and not row["top1"]:
        require(type(row["first_step"]) is int and type(row["pred_site"]) is int,"P2 overlay")
        require(type(row["predicted_label_matches"]) is bool,"predicted label flag")
        wrong=row["first_step"],row["pred_site"]
    states=[]
    found=False
    it=bridge.reference_frames(backend,ref)
    n=0
    for pos,(entry,p,q) in enumerate(zip_longest(it,prior["steps"],audit["steps"]),1):
        require(None not in (entry,p,q),"history length")
        g,maps,pairs,key=entry
        n+=1
        edit=ref["edits"][pos-1]
        head=("stop" if edit=="Terminate" else
              "bond" if edit[0] in ("Delete Bond","Change Bond") else "atom")
        for step in (p,q):
            panels._aligned(g,maps,pairs,key,step,pos)
            require(step["head"]==head,"reference head")
        if head!="bond":
            wanted=maps.index(ref["edits_atom"][pos-1]) if head=="atom" else None
            label=train["atom"].index(edit) if head=="atom" and edit in train["atom"] else None
            require(all(s["gold_site"]==wanted and s["label"]==label and
                        not s["candidates"] for s in (p,q)),"other head alignment")
            continue
        gold=q["gold_site"]
        label=q["label"]
        require(type(gold) is int and 0<=gold<len(pairs) and p["gold_site"]==gold
                and sorted(pairs[gold])==sorted(ref["edits_atom"][pos-1])
                and type(label) is int and 0<=label<6 and p["label"]==label
                and free.label(train["bond"][label])==free.label(edit),"reference target")
        left=panels._index(p,g,maps,gold)
        right=panels._index(q,g,maps,gold)
        idx=wrong[1] if wrong is not None and wrong[0]==pos else None
        if idx is not None:
            require(idx in right and right[idx]["map_pair"]==row["pred_map"],"actual competition")
            found=True
        record=observe.state(g,reference=(gold,{j:(left[j],right[j]) for j in left},idx))
        if idx is not None:
            record["ref"]["same_label"]=row["predicted_label_matches"]
        record["position"]=pos
        states.append(record)
    require(found==(wrong is not None) and n==ref["n_edits"],"reference exhaustion")
    return dict(steps=n,frames=states,matched=row["reference_set_match"])


def actual(ref,data,backend,vocab):
    outcome,hit,events=data
    frames=[]
    def capture(g,z):
        # Top-10 selected slots are not the universe. g.bonds contains every
        # site before invalid proposals are removed. Six unmasked columns.
        frames.append(observe.state(g,reused=z))
    report=free.assess(ref,outcome,events,backend,vocab,on_frame=capture)
    require(report["hit"] is hit and len(report["prefixes"])==len(frames),"replay counts")
    expected=outcome["search_stats"]["expanded"]
    require(expected>0 and len(events)==10*expected,"parent count")
    for i,(fr,(seq,status)) in enumerate(zip(frames,report["prefixes"]),1):
        require(seq==i,"parent sequence")
        for mode in ("S","M"):
            parent=join(fr["z"],fr["t"],fr["v"][mode+"2"])
            child=join(parent,fr["v"][mode+"J2"])
            changed=n_ties(parent)>n_ties(child)
            require(changed==(status[mode+"2_"+mode+"J2"]["copy"]!="UNSPLIT"),"T3 vs partition change")
        fr["position"]=seq
    if report["failure"] is None:
        require(expected==len(frames),"missing active parent")
    else:
        # Partial prefixes cannot identify a complete trajectory. Exclude
        # all their frames and charge the reaction once to every copy track.
        frames=[]
    return dict(frames=frames,hit=hit,matched=report["matched"],expected=expected,
                failure=report["failure"],events=len(events))


def observe_case(task,entry,backend,train,vocab):
    j,ref,p,q,extra=entry
    if task=="free_valid":
        local=actual(ref,extra,backend,vocab)
    else:
        require(extra is None,"FREE only")
        local=reference(ref,p,q,backend,train)
    # Private only. These identifiers bind the two valid panels locally.
    local.update(idx=j,source=ref["source_row"],cluster=ref["cluster_id"],
                 identity=archive.digest_record(ref))
    return local

"""Verify private per-state partitions and reduce to fixed, aggregate-only outputs."""
from collections import Counter,defaultdict
from math import log
import re
import metrics
from partitions import join,n_ties
from server.symbolic import require

KEYS=("C0","C1","C2","S2_SJ2","M2_MJ2")
HEX=re.compile("[0-9a-f]{64}")


def add(total,item):
    for k,v in item.items():
        total[k].update(v)


def rate(a,b):
    return a/b if b else None


def independent_counts(fr):
    # Direct B x C table independent from all pairwise buckets.
    p={}
    for alg in ("S","M"):
        ctr=defaultdict(Counter)
        for tag,z,s,j in zip(fr["t"],fr["z"],fr["v"][alg+"2"],fr["v"][alg+"J2"]):
            ctr[tag,z,s][j]+=1
        before=sum(sum(c.values())*(sum(c.values())-1)//2 for c in ctr.values())
        after=sum(n*(n-1)//2 for c in ctr.values() for n in c.values())
        p[alg]=before,before-after,int(before>after)
    return p


def assemble(rows,task,offset):
    """Use all eligible reactions. A failed FREE replay contributes no partial states."""
    free=task=="free_valid"
    result=defaultdict(Counter)
    seen=set()
    for seq,row in enumerate(rows,offset):
        require(row["idx"]==seq and type(row["idx"]) is int and
                type(row["matched"]) is bool and type(row["source"]) is int and
                HEX.fullmatch(row["identity"]) and HEX.fullmatch(row["cluster"])
                and row["identity"] not in seen,"case order")
        seen.add(row["identity"])
        local=defaultdict(Counter)
        r=local["reactions"]
        r.update(n=1,match=int(row["matched"]))
        frames=row["frames"]
        require(type(frames) is list,"state list")
        gap=False
        if free:
            failure=row["failure"]
            gap=failure is not None
            require(type(row["hit"]) is bool and row["events"]==10*row["expected"]>0 and
                    type(row["events"]) is int and type(row["expected"]) is int and
                    (not gap or failure in metrics.FREE_REASONS),"frozen outcome")
            require((not gap and len(frames)==row["expected"]) or (gap and not frames),"trace evidence")
            r.update(hits=int(row["hit"]),misses=int(not row["hit"]),
                     events=row["events"],expected=row["expected"],complete=int(not gap),gaps=int(gap))
            if gap:
                r["gap_"+failure]+=1
        else:
            require(type(row["steps"]) is int and row["steps"]>=len(frames)
                    and row["steps"]>0 and "hit" not in row,"reference coverage")
            r.update(steps=row["steps"],with_bond=int(bool(frames)))
        affected=Counter()
        last=0
        for fr in frames:
            require(fr["ref"] is None if free else fr["ref"] is not None,"panel mismatch")
            pos=fr["position"]
            require(type(pos) is int and (pos==last+1 if free else last<pos<=row["steps"]),
                    "state order")
            last=pos
            tables,parent=metrics.result(fr)
            for name,(n,m,has) in independent_counts(fr).items():
                comp=name+"2_"+name+"J2"
                actual=tables["control/"+comp]
                require((actual["tied"],actual["split_pairs"],parent[comp])==(n,m,has),
                        "independent class counts")
            affected.update(parent)
            add(local,tables)
        if not free:
            require(local["WRONG"]["pairs"]<=1 and
                    (task!="ref_train" or not local["WRONG"]["pairs"]),"overcounted first error")
        else:
            for key in KEYS:
                bad=gap or bool(affected[key])
                rowc=local["copy/"+key]
                rowc.update(n=1,misses=int(not row["hit"]),split=int(bool(affected[key])),
                        trace_gap=int(gap),uncertified=int(bad),certified=int(not bad),
                        uncertified_misses=int(bad and not row["hit"]))
        r.update(with_initial_tie=int(local["scope"]["initial_ties"]>0),
                 with_native_tie=int(local["E2/native"]["tied2"]>0),
                 with_increment=int(local["E2/native"]["increment"]>0))
        for cat in metrics.CASES:
            r["with_"+cat]+=int(local["E2/native"][cat]>0)
        for cohort in (("all",) if task=="ref_train" else
                       ("all","matched" if row["matched"] else "anomaly")):
            for name,values in local.items():
                result[cohort+"/"+name].update(values)
    return {k:dict(v) for k,v in sorted(result.items()) if v}


def merged(parts):
    result=defaultdict(Counter)
    for t in parts:
        add(result,t)
    return {k:dict(v) for k,v in sorted(result.items()) if v}


def get(tab,key,field):
    return tab.get(key,{}).get(field,0)


def check_totals(table,task,n):
    require(all(type(x) is int and x>=0 for v in table.values() for x in v.values()),"bad counter")
    require(get(table,"all/reactions","n")==n,"reaction count")
    for key,values in table.items():
        if not key.startswith("all/"):
            continue
        if task!="ref_train":
            for field,x in values.items():
                require(x==sum(get(table,u+key[3:],field) for u in ("matched","anomaly")),
                        "sensitivity accounting")
    for cohort in ("all","matched","anomaly","unseen_product"):
        def q(panel,name):return get(table,cohort+"/"+panel,name)
        total=q("reactions","n")
        if not total:
            continue
        require(q("scope","edge_occurrences")==q("E1","two_denominator"),"all edge coverage")
        for p in ("E2/native","E2/structural","E2/directed","E2/gold","E2/wrong"):
            require(q(p,"increment")==sum(q(p,x) for x in metrics.CASES)
                    <=q(p,"tied2")<=q(p,"tied_initial"),"partition histograms")
        for x in ("tied_initial","tied2","increment",*metrics.CASES):
            require(q("E2/native",x)==sum(q("sym/"+s,x) for s in metrics.SYMS),"symmetry accounting")
        require(sum(q("domain/"+j,"states") for j in ("unknown","in_S","outside_S"))
                ==q("scope","states"),"domain accounting")
        require(q("scope","states")==q("blocks/B","at_least_two_sites")+q("scope","one_edge")+
                q("scope","no_edges"),"two-site count")
        require(q("E2/native","tied2")==q("blocks/B","ties"),"native denominator")
        require(q("E2/native","increment")==sum(q("increment_detail",f"WF{i}_FW{j}")
               for i in (0,1) for j in (0,1)),"two-step placement")
        require(q("E2/native","increment")==q("control/S2_SJ2","split_pairs")==q("E3/C2","split_pairs"),
                "nested accounting")
        if task!="free_valid":
            require(q("REF","pairs")==sum(q("REF_exec_"+j,"pairs") for j in ("yes","no","unknown")),
                    "reference eligibility")
            require(q("WRONG","pairs")==q("WRONG_same","pairs")+q("WRONG_other","pairs"),"wrong labels")
            require(q("gold","states")==q("scope","states") and q("REF","increment")==q("E2/gold","increment"),
                    "gold replay")
            for key in ("REF","WRONG"):
                require(q(key,"pairs")==sum(q(key+"/"+c,"pairs") for c in metrics.CHEM),
                        "chemical stratum")
        else:
            misses=q("reactions","misses")
            require(q("reactions","hits")+misses==total and
                    q("reactions","complete")+q("reactions","gaps")==total and
                    q("reactions","expected")*10==q("reactions","events") and
                    q("scope","states")<=q("reactions","expected") and
                    (q("reactions","gaps")>0 or q("scope","states")==q("reactions","expected")),
                    "FREE coverage")
            for key in KEYS:
                p="copy/"+key
                m=q(p,"uncertified_misses")
                require(q(p,"n")==q(p,"certified")+q(p,"uncertified")==total and
                        q(p,"uncertified")==q(p,"split")+q(p,"trace_gap") and
                        q(p,"misses")==misses and
                        max(0,q(p,"uncertified")-total+misses)<=m<=min(q(p,"uncertified"),misses),
                        "miss arithmetic")
            for name in ("uncertified_misses","uncertified"):
                x=[q("copy/"+k,name) for k in metrics.LEVELS]
                require(x==sorted(x) and x[-1]==q("copy/S2_SJ2",name),"nested audit")


def historical(packs,pilot=False):
    def need(task,kind,wanted,cohort="all"):
        a=packs[task]
        for key,x in wanted.items():
            require(get(a,cohort+"/"+kind,key)==x,"archive control "+task+"/"+kind+"/"+key)
    if pilot:
        for task in ("ref_valid","free_valid"):
            check_totals(packs[task],task,64)
        need("ref_valid","reactions",dict(n=64,match=64,steps=198))
        need("ref_valid","REF",dict(pairs=1733,initial_ties=3,increment=0))
        need("ref_valid","scope",dict(states=70,edge_occurrences=1803,initial_ties=188,nontrivial=49))
        need("ref_valid","E1",dict(anonymous_color=1803,anonymous_capacity=1803,anonymous_cross=1803))
        need("free_valid","reactions",dict(complete=64,hits=40,misses=24,events=20830,expected=2083))
        need("free_valid","scope",dict(states=2083,native_slots=8494693))
        for c in metrics.T3:
            need("free_valid","control/"+c,dict(tied=4812,split_pairs=0))
        return
    for key in ("ref_train","ref_valid","free_valid"):
        check_totals(packs[key],key,39985 if key=="ref_train" else 4998)
    for task,n,steps,edges,ties,pairs,anomalies in (
        ("ref_train",39985,126894,34617,350,944731,261),
        ("ref_valid",4998,15851,4314,41,117730,39)):
        need(task,"reactions",dict(n=n,steps=steps,match=n-anomalies))
        need(task,"scope",dict(states=edges))
        need(task,"REF",dict(pairs=pairs,initial_ties=ties,direct_J1_distinct=pairs-ties,
                             direct_J2_distinct=pairs-ties))
    for task,cohort,targets in (("ref_train","all",(2028,446132,496571)),
                               ("ref_valid","all",(216,55265,62249)),
                               ("ref_valid","matched",(214,54617,61477))):
        for chem,n in zip(("equivalent","distinct","unknown"),targets):
            need(task,"REF/"+chem,dict(pairs=n),cohort)
    need("ref_train","chemistry",dict(prior_audit_disagreement=1))
    need("ref_valid","chemistry",dict(prior_audit_disagreement=0))
    need("ref_valid","WRONG",dict(pairs=853,initial_ties=1))
    need("ref_valid","WRONG_same",dict(pairs=707))
    need("ref_valid","WRONG_other",dict(pairs=146))
    need("ref_valid","WRONG",dict(pairs=839,initial_ties=0),"matched")
    need("ref_valid","REF",dict(pairs=116308,initial_ties=40),"matched")
    need("ref_valid","scope",dict(states=4266),"matched")
    need("free_valid","reactions",dict(n=4998,hits=2812,misses=2186,match=4959,
                                       expected=147457,events=1474570))
    need("free_valid","reactions",dict(n=4959,misses=2147),"matched")


def report(table,task,cohort,pilot=False):
    """Rates are computed only after the relevant population has passed validation."""
    t={k[len(cohort)+1:]:v for k,v in table.items() if k.startswith(cohort+"/")}
    q=lambda group,key:get(t,group,key)
    N=q("reactions","n")
    if not N:
        return None
    e1={}
    for name in ("S8","M8","S17","directed"):
        items=t.get("E1/"+name,{})
        den=items.get("eligible",0)
        extra=items.get("after_two_abstain",0)
        e1[name]={**items,"domain_fraction":rate(den,q("scope","edge_occurrences")),
            "exact_fraction":rate(items.get("exact",0),den),
            "recovery_after_abstention":rate(items.get("recovered_after_abstain",0),extra)}
    e2={}
    for name in ("structural","native","directed","gold","wrong"):
        if task=="free_valid" and name in ("gold","wrong") or task=="ref_train" and name=="wrong":
            continue
        m=t.get("E2/"+name,{})
        n=m.get("increment",0)
        e2[name]={"initial_tied":m.get("tied_initial",0),"tied2":m.get("tied2",0),
            "increment":n,"increment_per_tied":rate(n,m.get("tied2",0)),
            **{key:m.get(key,0) for key in metrics.CASES},
            "depth3_per_increment":rate(m.get("depth3",0),n),
            "paid_per_increment":rate(m.get("paid1",0)+m.get("paid2",0),n)}
    gold={}
    bounds={}
    cumulative=0.0
    for j in metrics.LEVELS:
        if task=="free_valid":
            a=t["copy/"+j]
            bounds[j]={**a,"relative_to":"B","upper_pp":None if pilot else 100*a["uncertified_misses"]/N}
        else:
            r=t.get("gold/"+j,{})
            num=0
            for token,count in r.items():
                before,after=map(int,token.split("_to_"))
                require(before>=after>0,"class cardinality")
                num+=count*log(before/after)
            require(sum(r.values())==q("gold","states"),"loss denominator")
            cumulative+=num
            gold[j]=dict(n=sum(r.values()),relative_to={"C0":"B","C1":"C0","C2":"C1"}[j],
                         delta_nats=rate(num,sum(r.values())),cumulative_from_B_nats=rate(cumulative,sum(r.values())))
    observed=q("reactions","with_increment")
    gaps=q("reactions","gaps")
    coverage=dict(eligible_reactions=N-gaps,positive=observed,
                  fraction_verified_only=rate(observed,N-gaps),
                  minimum_fraction=rate(observed,N),maximum_fraction=rate(observed+gaps,N),
                  missing_parent_count=q("reactions","expected")-q("scope","states")
                  if task=="free_valid" else None)
    return dict(cohort=cohort,n=N,increment_incidence=coverage,reactions=t["reactions"],scope=t.get("scope",{}),
                E1=e1,E2=e2,E3=dict(reference_floor=gold or None,
                    copy_upper=bounds or None,learned_gain=None,score_intervention=None),
                counters=t)

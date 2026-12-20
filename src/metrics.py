"""Reduce private partition records to typed counters. No model or chemical code."""
from collections import Counter,defaultdict
from server.symbolic import require
from partitions import blocked,n_ties,join,first_diff

LEVELS=("C0","C1","C2")
T3=("S2_SJ2","M2_MJ2")
CASES=("depth3","depth_later","paid1","paid2")
SYMS=("automorphism","excluded","unknown")
CHEM=("equivalent","distinct","unknown")
GEO=("H","D","E","small","five","isolated_small","hex_overlap","mixed_hex",
     "shared3","shared4","shared5")
FREE_REASONS=("HISTORY_UNKNOWN","TRANSITION_UNKNOWN","VOCAB_UNKNOWN","MISSING_TABLE",
              "LOOKUP_UNKNOWN","LINEAGE_MISSING","TIE_OR_NUMERIC")


def size(vec,i):
    return vec.count(vec[i])


def subgroups(row):
    geo=row["geom"]
    if geo is None:
        return ["unknown"]
    names=[k for k in GEO if geo[k]]
    names.append("degree_le5" if geo["deg"]<=5 else "degree_ge6")
    names.append("in_S" if geo["five"] or geo["isolated_small"] else "outside_S")
    return names


def profile(hist,a,b):
    weak=first_diff(hist["W"],a,b)
    paid=first_diff(hist["P"],a,b)
    fast=first_diff(hist["F"],a,b)
    require((paid<0)==(fast<0) and (paid==0)==(weak>=0) and
            (paid<0 or paid<=fast),"inconsistent first split")
    return weak,paid,fast


def bucket(stats,pr,pref=""):
    w,b,t=pr
    stats[pref+"tied_initial"]+=1
    for name,num in (("beta",b),("weak",w),("strong",t)):
        stats[pref+name+"_"+("inf" if num<0 else str(num))]+=1
    if w in (0,1,2):
        return None
    stats[pref+"tied2"]+=1
    if t not in (1,2):
        return None
    stats[pref+"increment"]+=1
    if w==3:
        cause="depth3"
    elif w>3:
        cause="depth_later"
    else:
        require(b in (1,2),"impossible extra budget")
        cause="paid"+str(b)
    stats[pref+cause]+=1
    return cause


def result(row):
    """One private state -> additive counters and E3 split flags."""
    B,C0,C1,C=blocked(row)
    m=row["m"]
    z,t,v=row["z"],row["t"],row["v"]
    u,d=row["u"],row["d"]
    sym={}
    for a,b,s in row["sym"]:
        require(type(a) is int and type(b) is int and 0<=a<b<m and z[a]==z[b]
                and (a,b) not in sym and s in SYMS,"symmetry census")
        sym[a,b]=s
    require(len(sym)==n_ties(z),"missing initial pair")
    measures=defaultdict(Counter)
    metadata=measures["scope"]
    metadata.update(states=1,edge_occurrences=m,no_edges=int(m==0),one_edge=int(m==1),
                    native_slots=6*m+152*row["n"]+1,all_site_pairs=m*(m-1)//2,
                    initial_ties=n_ties(z),nontrivial=int(len(set(z))<m),
                    states_tied2=int(n_ties(B)>0),singleton_blocks=sum(x==1 for x in Counter(B).values()))
    geo=row["geom"]
    for prefix,vals in (("Z0",z),("native_initial",join(z,t)),("B",join(z,t,u["W"][2]))):
        sizes0=Counter(vals)
        qq=measures["blocks/"+prefix]
        qq.update(nonsingletons=sum(v>1 for v in sizes0.values()),blocks=len(sizes0),
                  singleton=sum(v==1 for v in sizes0.values()),ties=n_ties(vals),
                  has_tie=int(len(sizes0)<m),at_least_two_sites=int(m>=2))
    if geo is not None:
        metadata["degree_"+str(geo["deg"])]+=1
    for k,n in zip(("color","capacity","cross"),row["dec"]["two"]):
        measures["E1"]["anonymous_"+k]+=n
    measures["E1"]["two_denominator"]+=m
    for test in ("S8","S17","M8","directed"):
        if test in row["dec"]:
            q=measures["E1/"+test]
            q.update(states=1,eligible=m,exact=row["dec"][test],errors=0,unresolved=0)
            if test in ("S8","S17"):
                abstain=m-row["dec"]["two"][2]
                q.update(after_two_abstain=abstain,recovered_after_abstain=abstain)
    for gname in subgroups(row):
        q=measures["domain/"+gname]
        q.update(states=1,edges=m,initial_ties=len(sym),
                 nontrivial=int(len(sym)>0),tied2=n_ties(B),increment=n_ties(B)-n_ties(C))
    for name,h in (("U",u),("D",d)):
        q=measures["support/"+name]
        q["states"]+=1
        q["weak_strict_"+str(h["dw"])]+=1
        q["strong_strict_"+str(h["df"])]+=1
        q["paid_strict_"+str(len(h["P"])-1)]+=1
    # Certificate flags depend on physical action partitions, not pairwise
    # beta. All Cj comparisons hold the same original B masses fixed.
    parent={}
    for name,old,new in zip(LEVELS,(B,)*3,(C0,C1,C)):
        delta=n_ties(old)-n_ties(new)
        require(delta>=0,"negative TC increment")
        parent[name]=int(delta>0)
        measures["E3/"+name].update(states=1,bond_slots=6*m,tied=n_ties(old),split_pairs=delta,
                label_pairs=6*delta,split_states=int(delta>0),
                extra_blocks=len(set(new))-len(set(old)))
    require(parent["C0"]<=parent["C1"]<=parent["C2"],"non-nested state split")
    for name,old,new in (("S2_SJ2",B,C),("M2_MJ2",join(t,z,v["M2"]),v["MJ2"])):
        delta=n_ties(old)-n_ties(join(old,new))
        parent[name]=int(delta>0)
        measures["control/"+name].update(states=1,tied=n_ties(old),split_pairs=delta,
                                         split_states=int(delta>0))
    ref=row["ref"]
    if ref is not None:
        i=ref["gold"]
        wrong=ref["wrong"]
        require(type(i) is int and 0<=i<m and len(ref["chemical"])==m and
                ref["chemical"][i] is None and (wrong is None or
                type(wrong) is int and i!=wrong and 0<=wrong<m),"bad gold descriptor")
        sizes=[size(h,i) for h in (B,C0,C1,C)]
        require(sizes==sorted(sizes,reverse=True),"gold mass ordering")
        measures["gold"].update(states=1,tied2=int(sizes[0]>1),changed=int(sizes[0]!=sizes[3]))
        for level,a,b in zip(LEVELS,sizes,sizes[1:]):
            measures["gold/"+level][f"{a}_to_{b}"]+=1
        for j in range(m):
            if i==j:
                continue
            q=ref["chemical"][j]
            require(q in CHEM,"chemical stratum")
            eligible=ref["executable"][j]
            require((type(eligible) is bool or eligible is None) and type(ref["different"][j]) is bool,
                    "chemical status")
            flag="unknown" if eligible is None else "yes" if eligible else "no"
            groups=["REF","REF_exec_"+flag]
            measures["chemistry"]["prior_audit_disagreement"]+=int(ref["different"][j])
            if j==wrong:
                require(type(ref["same_label"]) is bool,"actual label")
                groups.extend(["WRONG","WRONG_same" if ref["same_label"] else "WRONG_other"])
            for p in groups:
                keys=[p,p+"/"+q]
                for name in keys:
                    measures[name].update(pairs=1,initial_ties=int(z[i]==z[j]),
                            tied2=int(B[i]==B[j]),increment=int(B[i]==B[j] and C[i]!=C[j]),
                            direct_J1_distinct=int(v["J1"][i]!=v["J1"][j]),
                            direct_J2_distinct=int(v["J2"][i]!=v["J2"][j]))
    for (a,b),s in sym.items():
        pu=profile(u,a,b)
        if s=="automorphism":
            require(pu[1]<0,"invariant split symmetric pair")
        bucket(measures["E2/structural"],pu)
        if t[a]!=t[b]:
            continue
        # The ordered readout, full bond column and mask are shared.
        pd=profile(d,a,b)
        require(pu[1]<0 or 0<=pd[1]<=pu[1],"oriented budget order")
        trigger=bucket(measures["E2/native"],pu)
        bucket(measures["E2/directed"],pd)
        bucket(measures["sym/"+s],pu)
        if s=="automorphism":
            # An unordered automorphism may reverse a bond. Directed splits
            # under orientation reversal do not refute equivariance.
            require(trigger is None,"symmetric native split")
        if ref is not None and ref["gold"] in (a,b):
            opp=b if a==ref["gold"] else a
            bucket(measures["E2/gold"],pu)
            bucket(measures["E2/gold/"+ref["chemical"][opp]],pu)
            if ref["wrong"]==opp:
                bucket(measures["E2/wrong"],pu)
                bucket(measures["E2/wrong_same" if ref["same_label"] else "E2/wrong_other"],pu)
        if trigger:
            for gname in subgroups(row):
                measures["domain/"+gname][trigger]+=1
            q=measures["increment_detail"]
            q["total"]+=1
            q["J2_alone"]+=int(v["J2"][a]!=v["J2"][b])
            wf,fw=(int(v[w][a]!=v[w][b]) for w in ("WF","FW"))
            q[f"WF{wf}_FW{fw}"]+=1
            require(pu[1]!=2 or not (wf or fw),"single joint word exceeded budget")
            q["oriented_weak2"]+=int(d["W"][2][a]!=d["W"][2][b])
            q["oriented_weak3"]+=int(d["W"][3][a]!=d["W"][3][b])
            if geo is not None:
                q["ring_eligible"]+=1
                for name,col in zip(("ring2","ring_stable","tag_stable"),(*row["ring"],row["tag"])):
                    q[name]+=int(col[a]!=col[b])
                if geo["five"] or geo["isolated_small"]:
                    require(trigger=="depth3","failed S recovery")
                if geo["small"]:
                    require(d["W"][3][a]!=d["W"][3][b],"failed directional recovery")
            gamma=next(i for i,col in enumerate((C0,C1,C)) if col[a]!=col[b])
            require(gamma>=pu[1],"TC split precedes pair budget")
            measures["E3/TC_vs_beta"][f"beta_{pu[1]}_gamma_{gamma}"]+=1
    primary=measures["E2/native"]
    require(primary["tied2"]==n_ties(B) and primary["increment"]==n_ties(B)-n_ties(C)
            and primary["increment"]==sum(primary[t] for t in CASES),"pair conservation")
    require(parent["S2_SJ2"]==parent["C2"],"inconsistent certificate")
    return dict(measures),parent

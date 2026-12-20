"""E1. State-local evidence. No source files or score tensors are read here."""
from collections import Counter,defaultdict
from itertools import combinations
from server import symbolic as sg, structure, anonymous, transfer
from server.symbolic import require, pair, same_partition, refines
from depth import codes, profiles, project, ring_control
import oriented

CYCLE_BUDGET=100000
SYM_BUDGET=20000


def geometry(g):
    """Use two different short-cycle algorithms. Never silently assert the domain."""
    try:
        geo=sg.geometry(g,budget=CYCLE_BUDGET)
    except TimeoutError:
        return None
    by={e:Counter() for e in g.bonds}
    for cyc in geo["cycles"]:
        for i,u in enumerate(cyc):
            by[pair(u,cyc[i-1])][len(cyc)]+=1
    fuel=6*CYCLE_BUDGET
    for a,b in g.bonds:
        # Independent count of directed simple a-to-b detours avoiding ab.
        found=Counter()
        stack=[(a,)]
        while stack:
            fuel-=1
            if fuel<0:
                return None
            p=stack.pop()
            for w in g.adj[p[-1]]:
                if w==b:
                    if len(p)>1:
                        found[len(p)+1]+=1
                elif w not in p and len(p)<5:
                    stack.append(p+(w,))
        require(found==by[a,b],"cycle counts disagree")
    maxdeg=max(map(len,g.adj))
    geo["deg"]=maxdeg
    geo["small"]=all(sum(c[j] for j in (3,4,5))<=1 for c in by.values())
    geo["five"]=geo["small"] and maxdeg<=5
    geo["hex_overlap"]=any(c[6]>1 for c in by.values())
    geo["mixed_hex"]=any(c[6] and sum(c[j] for j in (3,4,5)) for c in by.values())
    for j in (3,4,5):
        geo["shared"+str(j)]=any(c[j]>0 and sum(c[l] for l in (3,4,5))>1
                                 for c in by.values())
    return geo


def raw(g,reused):
    if reused is not None:
        return reused
    out={}
    for mode in structure.MODES:
        t=g.step(g.base,mode)
        out[mode]=[g.base,t,g.step(t,mode,subset=g.bonds)]
    return out


def blind(g,z,geo,d3,df2):
    """Readouts consume old tuples only. Actual membership is a separate gate."""
    out={}
    cache={}
    records=[]
    # This is a verifier-only path. No observed rows are sent to second().
    for e,initial in g.base.items():
        caps=anonymous.visible_caps(z["S"][1][e],g.incoming,1)
        for group in g.rows(e,g.base).values():
            for a,b in group:
                require(anonymous.allowed(g.c[e[0]],g.c[e[1]],initial,a,b,caps),
                        "removed physical first pairing")
    for e in g.bonds:
        flags=[]
        for name,cap,cross in structure.RULES:
            weak=z["S"][2][e]
            caps=anonymous.visible_caps(weak,g.incoming,2) if cap else {}
            status,value=anonymous.second(weak,caps,capacity=cap,cross=cross,cache=cache)
            require(status!=anonymous.INFEASIBLE,"true comparison infeasible")
            if status==anonymous.UNIQUE:
                require(value==z["SJ"][2][e],"false two-round certificate")
            flags.append(status==anonymous.UNIQUE)
        require(flags==sorted(flags),"lost two-round certificate")
        for group in g.rows(e,z["SJ"][1]).values():
            for a,b in group:
                require(anonymous.compatible(g.c[e[0]],g.c[e[1]],g.base[e],a,b,caps),
                        "removed physical second pairing")
        records.append(flags)
    out["two"]=[sum(f[j] for f in records) for j in range(3)]
    if geo is None:
        return out
    # Fix the set of algorithms before inspecting any decoder's answer.
    rules=[]
    if geo["isolated_small"]:
        rules.extend([("S8","S",False),("M8","M",False)])
    if geo["five"]:
        rules.append(("S17","S",True))
    for mode in ("S","M"):
        active=[t for t in rules if t[1]==mode]
        if not active:
            continue
        full2=g.step(z[mode][1],mode)
        require(all(full2[e]==z[mode][2][e] for e in g.bonds),"raw restricted output")
        third=g.step(full2,mode,subset=g.bonds)
        for name,_,port in active:
            done=0
            for e in g.bonds:
                decoded=transfer.delayed(third[e],mode,port_rule=port)
                require(decoded==z[mode+"J"][2][e],"wrong promoted state "+name)
                done+=1
            out[name]=done
    if geo["small"]:
        n=0
        for e in g.bonds:
            require(oriented.delayed(d3[e])==df2[e],"directed reconstruction")
            n+=1
        out["directed"]=n
    return out


def named_codes(g,z):
    return {m+str(i):project(g,z[m][i]) for m in structure.MODES for i in (1,2)}


def state(g,*,reused=None,reference=None):
    require(g.r==2,"radius")
    geo=geometry(g)
    z=raw(g,reused)
    simple,weak,last=profiles(g,False)
    directed,d3,df2=profiles(g,True)
    views=named_codes(g,z)
    # W then F, F then W. These are actual two-step words, not the closure.
    views["WF"]=project(g,g.step(z["S"][1],"SJ",subset=g.bonds))
    views["FW"]=project(g,g.step(z["SJ"][1],"S",subset=g.bonds))
    require(simple["W"][2]==views["S2"] and simple["F"][2]==views["SJ2"],
            "compressed vs raw")
    # No state ID or atom number is included in the matching key.
    record=dict(n=g.n,m=len(g.bonds),z=project(g,g.base),
                t=codes(g.ordered(e) for e in g.bonds),u=simple,d=directed,v=views,
                dec=blind(g,z,geo,d3,df2),geom=None,ref=None)
    if geo is not None:
        flags=("H","D","E","isolated_small","five","small","hex_overlap","mixed_hex",
               "shared3","shared4","shared5","deg")
        record["geom"]={name:geo[name] for name in flags}
        record["ring"]=ring_control(g,geo)
        _,_,tag=sg.vertex_colors(g,geo)
        record["tag"]=project(g,tag)
        for colors in (weak,last):
            ecols=g.bond_keys(colors)
            require(refines(ecols,tag),"lost stable length")
            if geo["D"]:
                require(same_partition(ecols,tag),"tagged stability")
        if geo["E"]:
            uv,te=sg.port_fixed_point(g,geo)
            for colors in (weak,last):
                require(same_partition(g.bond_keys(colors),te) and
                        same_partition(g.diagonal(colors),uv),"marked turn theorem")
    label_seq=codes(g.edges[e] for e in g.bonds)
    record["private_graph"]=[codes(g.c),[[i,j,t] for (i,j),t in zip(g.bonds,label_seq)]]
    known={}
    if reference is not None:
        gold,lookup,wrong=reference
        e=g.bonds[gold]
        chem=[]
        execution=[]
        discrepancy=[]
        require(len(lookup)==len(g.bonds)-1 and gold not in lookup,"reference comparison")
        for j,f in enumerate(g.bonds):
            if j==gold:
                chem.append(None)
                execution.append(None)
                discrepancy.append(None)
                continue
            prior,audit=lookup[j]
            old=structure.legacy_flags(g,z,e,f)
            for key,value in old.items():
                require(audit[key] is value,"changed audit flag")
                if key not in ("margin_no_endpoints_same","joint_no_endpoints_diff"):
                    require(prior[key] is value,"changed historic flag")
            val=structure.classify_chem(audit)
            chem.append(val)
            execution.append(audit["executable"])
            discrepancy.append(val!=structure.classify_chem(prior))
            if audit.get("image") is not None:
                known[pair(gold,j)]=structure.symmetry(g,e,f,audit["image"])
        record["ref"]=dict(gold=gold,wrong=wrong,chemical=chem,executable=execution,
                           different=discrepancy)
    blocks=defaultdict(list)
    for j,key in enumerate(record["z"]):
        blocks[key].append(j)
    sym=[]
    for block in blocks.values():
        for a,b in combinations(block,2):
            key=(a,b)
            witness=known.get(key)
            if witness is None:
                witness=structure.automorphism_status(g,g.bonds[a],g.bonds[b],budget=SYM_BUDGET)
            sym.append([a,b,witness])
    record["sym"]=sym
    return record

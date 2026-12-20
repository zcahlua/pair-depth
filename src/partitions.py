"""Partition checks only. All IDs in this module are state-local."""
from collections import Counter,defaultdict
from itertools import combinations
from server.symbolic import require
from depth import codes


def refines(child,parent):
    require(len(child)==len(parent),"class lengths")
    back={}
    return all(back.setdefault(a,b)==b for a,b in zip(child,parent))


def join(*views):
    require(len({len(x) for x in views})==1,"view domain")
    return codes(zip(*views))


def coarsen(a,b):
    """Finest common coarsening. Connect representatives of equal values."""
    require(len(a)==len(b),"TC length")
    roots=list(range(len(a)))
    def find(i):
        while i!=roots[i]:
            roots[i]=roots[roots[i]]
            i=roots[i]
        return i
    for col in (a,b):
        seen={}
        for i,x in enumerate(col):
            h,j=find(i),find(seen.setdefault(x,i))
            if h!=j:
                roots[h]=j
    return codes(find(j) for j in range(len(roots)))


def n_ties(seq):
    return sum(n*(n-1)//2 for n in Counter(seq).values())


def within(seq):
    groups=defaultdict(list)
    for i,x in enumerate(seq):
        groups[x].append(i)
    for group in groups.values():
        yield from combinations(group,2)


def first_diff(hist,a,b):
    return next((i for i,v in enumerate(hist) if v[a]!=v[b]),-1)


def blocked(row):
    m=row["m"]
    require(type(m) is int and m>=0 and type(row["n"]) is int and row["n"]>0,"frame size")
    u,d=row["u"],row["d"]
    def checkvec(z):
        require(type(z) is list and len(z)==m and all(type(i) is int and 0<=i<m for i in z)
                and codes(z)==z,"invalid canonical vector")
    for col in (row["z"],row["t"],*row["v"].values()):
        checkvec(col)
    z=row["z"]
    for view in (u,d):
        for typ,min_len in (("W",4),("P",1),("F",3)):
            hist=view[typ]
            require(len(hist)>=min_len,"insufficient history")
            for i,vec in enumerate(hist):
                checkvec(vec)
                if i:
                    require(refines(vec,hist[i-1]),"changed an existing distinction")
        for key,n0,vec in (("dw",3,"W"),("df",2,"F")):
            t=view[key]
            require(type(t) is int and t>=0 and len(view[vec])==max(t,n0)+1 and
                    view[vec][-1]==view[vec][t],"inconsistent stable history")
        p=view["P"]
        require(view["W"][0]==view["F"][0] and view["W"][-1]==p[0] and
                view["F"][-1]==p[-1] and refines(p[min(2,len(p)-1)],view["F"][2]),
                "closure hierarchy")
        for i,f in enumerate(view["F"]):
            require(refines(p[min(i,len(p)-1)],f),"fixed vs paid depth")
    require(z==u["W"][0] and d["W"][0]==join(z,row["t"]),"seed")
    for typ in ("W","F","P"):
        for i,col in enumerate(u[typ]):
            require(refines(d[typ][min(i,len(d[typ])-1)],col),"direction projection")
    v=row["v"]
    for i in (1,2):
        require(u["W"][i]==v[f"S{i}"] and u["F"][i]==v[f"SJ{i}"] and
                refines(v[f"S{i}"],v[f"M{i}"]) and
                refines(v[f"MJ{i}"],v[f"M{i}"]) and
                refines(v[f"SJ{i}"],v[f"J{i}"]) and
                refines(v[f"SJ{i}"],v[f"S{i}"]) and
                refines(v[f"MJ{i}"],v[f"J{i}"]),"raw refinement")
    for name in ("WF","FW"):
        require(refines(v["SJ2"],v[name]) and refines(v[name],v["S2"]) and
                refines(u["P"][min(1,len(u["P"])-1)],v[name]),"hybrid word")
    geo=row["geom"]
    dec=row["dec"]
    expected={"two"}
    require(len(dec["two"])==3 and all(type(t) is int for t in dec["two"])
            and 0<=dec["two"][0]<=dec["two"][1]<=dec["two"][2]<=m,"certificate counts")
    if geo is not None:
        flags={"H","D","E","small","isolated_small","five","shared3","shared4","shared5",
               "hex_overlap","mixed_hex","deg"}
        require(set(geo)==flags and type(geo["deg"]) is int and
                all(type(geo[k]) is bool for k in flags-{"deg"}),"domain fields")
        require(geo["five"]==(geo["small"] and geo["deg"]<=5)
                and geo["small"]==(not any(geo["shared"+str(k)] for k in (3,4,5)))
                and geo["isolated_small"]==(geo["small"] and not geo["mixed_hex"])
                and geo["E"]==(geo["isolated_small"] and not geo["hex_overlap"])
                and (not geo["H"] or geo["D"]) and (not geo["D"] or geo["E"]),"domains")
        for col in (*row["ring"],row["tag"]):
            checkvec(col)
        if geo["small"]:
            expected.add("directed")
            require(refines(d["W"][3],d["F"][2]) and refines(d["W"][3],u["F"][2]),"C")
        if geo["five"]:
            expected.add("S17")
        if geo["isolated_small"]:
            expected.update(["S8","M8"])
        if geo["five"] or geo["isolated_small"]:
            require(refines(u["W"][3],u["F"][2]),"delay")
        if geo["E"]:
            require(u["P"][0]==u["F"][-1],"E2 stable")
        if geo["D"]:
            require(u["W"][-1]==row["tag"] and (u["F"][2]==z)==(u["F"][-1]==z),"D2 test")
    require(set(dec)==expected and all(type(dec[x]) is int and dec[x]==m
                                      for x in expected-{"two"}),"missing reconstruction")
    # Full fixed label, action head and mask are constant within each of
    # the six bond columns. Inter-column pairs are never considered.
    K=row["t"]
    B=join(K,z,u["W"][2])
    C=join(B,u["F"][2])
    C0=coarsen(C,join(B,u["P"][0]))
    C1=coarsen(C,join(B,u["P"][min(1,len(u["P"])-1)]))
    C2=coarsen(C,join(B,u["P"][min(2,len(u["P"])-1)]))
    require(refines(C0,B) and refines(C1,C0) and refines(C2,C1) and C2==C,"TC ordering")
    if geo and (geo["five"] or geo["isolated_small"]):
        require(C0==C,"unexpected unresolved delay")
    return B,C0,C1,C

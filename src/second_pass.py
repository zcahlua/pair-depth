"""Independent beta replay. Only private, anonymized colored incidence is used.
No shared graph engine, support table, feature extractor, or palette.
"""
from collections import Counter
from server.symbolic import require


def renumber(items):
    t={}
    return [t.setdefault(i,len(t)) for i in items]


def incidence(row):
    colors,edges=row["private_graph"]
    vertices=len(colors)
    require(vertices==row["n"] and len(edges)==row["m"] and
            all(type(x) is int for x in colors) and colors==renumber(colors),"vertex evidence")
    adj=[set() for _ in colors]
    labels={}
    for i,j,z in edges:
        require(all(type(x) is int for x in (i,j,z)) and
                0<=i<j<vertices and j not in adj[i] and z>=0,"colored incidence")
        adj[i].add(j)
        adj[j].add(i)
        labels[i,j]=labels[j,i]=z
    require(renumber((colors[i],colors[j]) for i,j,z in edges)==row["t"],"ordered colors")
    zz=renumber((tuple(sorted([colors[i],colors[j]])),z) for i,j,z in edges)
    require(zz==row["z"],"bond labels")
    return colors,edges,adj,labels


def replay(row,ordered,source):
    colors,edges,adj,labels=source
    obs=row["d" if ordered else "u"]
    d=[]
    for i,neighbors in enumerate(adj):
        at2={m for n in neighbors for m in adj[n]}
        d.append({j:0 if i==j else 1 if j in neighbors else 2 for j in at2|neighbors|{i}})
    pts=[(i,j) for i,vals in enumerate(d) for j in sorted(vals) if ordered or i<=j]
    loc={e:k for k,e in enumerate(pts)}
    def addr(i,j):
        return loc[i,j] if ordered or i<=j else loc[j,i]
    initial=renumber((d[i][j], (colors[i],colors[j]) if ordered else tuple(sorted([colors[i],colors[j]])),
                      labels.get((i,j),-1)) for i,j in pts)
    slots=[loc[x,y] for x,y,z in edges]
    def bond(states):
        return renumber(states[k] for k in slots)
    raw=[]
    for i,j in pts:
        raw.append(tuple((p,d[j][w],addr(i,w),addr(w,j)) for w,p in d[i].items() if w in d[j]))
    def one(state,paid):
        def test(k,bag):
            marg=Counter()
            couples=Counter()
            for p,q,i,j in bag:
                x,y=state[i],state[j]
                marg[(0,p,q,x)]+=1
                marg[(1,p,q,y)]+=1
                if paid:
                    key=(p,q,x,y) if ordered else (min(p,q),max(p,q),min(x,y),max(x,y))
                    couples[key]+=1
            view=frozenset(marg.items())
            if not ordered:
                rev=frozenset(((1-b,q,p,w),v) for (b,p,q,w),v in marg.items())
                view=frozenset((view,rev))
            return state[k],view,frozenset(couples.items())
        return renumber(test(k,b) for k,b in enumerate(raw))

    def settle(state,strong=False,history=None):
        strict=0
        for _ in range(len(pts)+1):
            if history is not None:
                history.append(bond(state))
            v=one(state,strong)
            if len(set(v))==len(set(state)):
                return state,strict
            state=v
            strict+=1
        raise ValueError("second-pass convergence")
    weak=[]
    cur,num=settle(initial,history=weak)
    require(num==obs["dw"] and weak==obs["W"][:num+1],"independent weak depth")
    require(bond(cur)==obs["P"][0],"independent beta start")
    j=0
    while True:
        v=one(cur,True)
        if len(set(v))==len(set(cur)):
            break
        cur,_=settle(v)
        j+=1
        require(j<len(obs["P"]) and bond(cur)==obs["P"][j],"independent paid history")
    require(j+1==len(obs["P"]),"independent beta end")
    strong=[]
    full,num=settle(initial,True,strong)
    require(num==obs["df"] and strong==obs["F"][:num+1] and full==cur,"independent strong history")


def check(row):
    source=incidence(row)
    if len(set(row["z"]))==row["m"]:
        # Every edge pair is already different. This is not a claim about
        # histories on auxiliary pairs and does not certify full stability.
        return 0
    for ordered in (False,True):
        replay(row,ordered,source)
    return 1

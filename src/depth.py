"""Exact joint budget and weak-depth profiles for a single physical parent.
IDs are local to this input and stage. No cross-parent lookup is permitted.
"""
from collections import defaultdict
from server.symbolic import bag, pair, require, compress, same_partition, refines


def codes(values):
    index={}
    return [index.setdefault(x,len(index)) for x in values]


def project(g,z):
    return codes(z[e] for e in g.bonds)


def rows(g,directed):
    # Rebuild row locations independently from the distance maps.
    result={}
    for x,dx in enumerate(g.dists):
        for y in dx:
            if not directed and x>y:
                continue
            dy=g.dists[y]
            channels=defaultdict(list)
            for w in dx.keys() & dy.keys():
                a,b=((x,w),(w,y)) if directed else (pair(x,w),pair(w,y))
                channels[dx[w],dy[w]].append((a,b))
            result[x,y]=tuple((p,q,t) for (p,q),t in sorted(channels.items()))
    return result


def seed(g,keys,directed):
    if not directed:
        return g.base
    return {(x,y):(g.dists[x][y],g.c[x],g.c[y],g.edges.get(pair(x,y),0)) for x,y in keys}


def step(inputs,z,strong,directed,subset=None):
    def update(e,groups):
        side=[]
        joined=[]
        for p,q,t in groups:
            side.append((p,q,bag(z[a] for a,b in t),bag(z[b] for a,b in t)))
            if strong:
                if directed:
                    joined.extend((p,q,z[a],z[b]) for a,b in t)
                else:
                    joined.extend((pair(p,q),pair(z[a],z[b])) for a,b in t)
        s=tuple(side)
        if not directed:
            s=min(s,bag((q,p,b,a) for p,q,a,b in side))
        return (z[e],s,bag(joined)) if strong else (z[e],s)
    return {e:update(e,inputs[e]) for e in (inputs if subset is None else subset)}


def raw_directed(g,inputs):
    initial=seed(g,inputs,True)
    def layers(strong):
        states=[initial]
        for depth in (1,2,3) if not strong else (1,2):
            states.append(step(inputs,states[-1],strong,True,g.bonds if (depth==3 or
                               (strong and depth==2)) else None))
        return states
    return layers(False),layers(True)


def profiles(g,directed):
    # First three weak and first two all-strong rounds are retained even
    # if the stable partition was reached earlier.
    inp=rows(g,directed)
    init=compress(seed(g,inp,directed))
    def next_state(z,F):
        n=compress(step(inp,z,F,directed))
        require(refines(n,z),"lost retained state")
        return n
    def fix(z,F,minimum=0):
        history=[project(g,z)]
        second=None
        for r in range(1,len(z)+2):
            new=next_state(z,F)
            if r==2:
                second=new
            if new==z:
                while len(history)<=minimum:
                    history.append(history[-1])
                return new,history,second if second is not None else new,r-1
            history.append(project(g,new))
            z=new
        raise AssertionError("support failed to stabilize")

    p,W,_,dw=fix(init,False,3)
    full,F,f2,df=fix(init,True,2)
    # Only strict support changes advance the paid frontier. The edge
    # partitions alone are not a stopping condition.
    P=[project(g,p)]
    p0=p
    for _ in range(len(init)+1):
        if p==full:
            break
        n=next_state(p,True)
        require(n!=p,"unexpected mixed fixed point")
        p,_,_,_=fix(n,False)
        require(refines(full,p),"closure exceeded strong fixed point")
        P.append(project(g,p))
        if len(P)==3:
            require(refines(p,f2),"second closure lost F2")
    require(p==full,"mixed and strong differ")
    require(len(P)-1<=len(set(full.values()))-len(set(p0.values())),"budget")
    for i in range(min(len(P),len(F))):
        require(refines(dict(enumerate(P[i])),dict(enumerate(F[i]))),"closure vs F")
    output=dict(W=W,F=F,P=P,dw=dw,df=df)
    if directed:
        d,w=raw_directed(g,inp)
        require(project(g,d[2])==W[2] and project(g,d[3])==W[3] and
                project(g,w[2])==F[2],"oriented raw/compressed")
        return output,d[3],w[2]
    return output,p0,full


def ring_control(g,geo):
    label={e:[] for e in g.bonds}
    for path in geo["cycles"]:
        for i,x in enumerate(path):
            label[pair(x,path[i-1])].append(len(path))
    counts={e:tuple(z.count(n) for n in range(3,7)) for e,z in label.items()}
    z=dict(enumerate(g.c))
    history=[]
    for _ in range(max(g.n+1,2)):
        v=compress({x:(z[x],bag((tag,counts[pair(x,y)],z[y]) for y,tag in row.items()))
                    for x,row in enumerate(g.adj)})
        history.append(codes((g.edges[e],counts[e],pair(v[e[0]],v[e[1]])) for e in g.bonds))
        if same_partition(v,z):
            break
        z=v
    return history[min(1,len(history)-1)],history[-1]

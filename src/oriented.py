"""Strictly tuple-only D3 -> (D+joint)^2 reconstruction.
No graph, target IDs, witness IDs, neighbor lists, palette, or live scores.
Directed seed = (distance, left_color, right_color, bond_or_zero).
"""
from collections import Counter, defaultdict
from server.symbolic import bag, require


def reverse0(a):
    return (a[0],a[2],a[1],a[3])


def reverse1(a):
    return reverse0(a[0]), bag((q,p,bag(reverse0(v) for v in r),
                                 bag(reverse0(v) for v in l)) for p,q,l,r in a[1])


def single(items):
    require(len(items)==1,"directed singleton")
    return items[0]


def table(a):
    return {(p,q):(left,right) for p,q,left,right in a[1]}


def first(weak,known=None):
    # Recreate the complete first ordered update. In a square one actual
    # center pair is supplied from the already decoded root context.
    old,channels=weak
    rows=[]
    for p,q,l,r in channels:
        require(len(l)==len(r),"directed balance")
        if len(l)==1:
            recovered=[(l[0],r[0])]
        elif old[0]==0:
            recovered=[(t,reverse0(t)) for t in l]
        elif p==q==1:
            require(known is not None and len(l)==2,"directed two centers")
            a,b=known
            u,v=list(l),list(r)
            u.remove(a)
            v.remove(b)
            recovered=[known,(single(u),single(v))]
        elif q==2:
            recovered=[(t,(2,t[2],old[2],0)) for t in l]
        else:
            require(p==2,"missing nonedge")
            recovered=[((2,old[1],t[1],0),t) for t in r]
        require(Counter(x for x,y in recovered)==Counter(l) and
                Counter(y for x,y in recovered)==Counter(r) and
                all(x[2]==y[1] for x,y in recovered),"directed first row")
        rows.extend((p,q,a,b) for a,b in recovered)
    return old,channels,bag(rows)


def delayed(weak3):
    """Use only an oriented weak depth-three tuple. Requires the C3-C5 promise."""
    root2,groups=weak3
    root1=root2[0]
    root=root1[0]
    require(root[0]==1,"expected edge")
    out=[]
    for p,q,l,r in groups:
        require(len(l)==len(r)>0,"directed size")
        if p==0 or q==0 or p==q==1:
            out.append((p,q,first(single(l)[0]),first(single(r)[0])))
        elif (p,q) in ((1,2),(2,1)):
            longs,shorts=(l,r) if p==2 else (r,l)
            remaining=[v[0] for v in shorts]
            special=[]
            for far2 in longs:
                left,right=table(far2)[1,1]
                require(len(left)==len(right) and len(left) in (1,2),"centers")
                if len(left)==2:
                    special.append(far2)
                    continue
                other=reverse1(single(right if p==2 else left))
                require(single(left if p==2 else right)==root1,"root in center")
                remaining.remove(other)
                long_plus,short_plus=first(far2[0]),first(other)
                a,b=(long_plus,short_plus) if p==2 else (short_plus,long_plus)
                out.append((p,q,a,b))
            if special:
                far2=single(special)
                near=single(remaining)
                known=(root,reverse0(near[0])) if p==2 else (reverse0(near[0]),root)
                long_plus,short_plus=first(far2[0],known),first(near)
                a,b=(long_plus,short_plus) if p==2 else (short_plus,long_plus)
                out.append((p,q,a,b))
            else:
                require(not remaining,"incomplete directed subtraction")
        else:
            require((p,q)==(2,2),"bad root channel")
            if len(l)==1:
                out.append((p,q,first(l[0][0]),first(r[0][0])))
            else:
                rights=[v[0] for v in r]
                for far2 in l:
                    a0,b0=table(far2)[1,2]
                    require(single(a0)==root1,"triangle root")
                    pos=reverse1(single(b0))
                    rights.remove(pos)
                    out.append((p,q,first(far2[0]),first(pos)))
                require(not rights,"incomplete triangle bag")
    sides=defaultdict(lambda:([],[]))
    for p,q,a,b in out:
        sides[p,q][0].append(a)
        sides[p,q][1].append(b)
    return (first(root1),bag((p,q,bag(l),bag(r)) for (p,q),(l,r) in sides.items()),bag(out))

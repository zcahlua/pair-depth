"""Constructive R1.5, R2.8, R2.15 and R2.23–24 decoders. No graph, palette lookup or witness IDs.

The delayed function requires the structural promise for its selected rule.
Its separate depth budget has no role in the primary two-layer coverage.
"""
from collections import Counter
from fractions import Fraction
from math import isqrt

from .symbolic import bag, pair, merged, require, flip
from . import anonymous as anon


class Unresolved(Exception):
    """The invoked sufficient rule is incomplete here."""


def minus(values, *removed):
    out = list(values)
    for value in removed:
        require(value in out, "impossible bag subtraction")
        out.remove(value)
    return tuple(out)


def only(values):
    require(len(values) == 1, "singleton expected")
    return values[0]


def base(state, depth):
    for _ in range(depth):
        state = state[0]
    return state


def nonedge(c, d):
    return 2, pair(c, d), 0, ()


def integral(x):
    n = int(x)
    require(n == x and n >= 0, "non-integral observed multiplicity")
    return n


def intersecting_colors(left, right, old):
    counts = Counter(left[1]) + Counter(right[1])
    counts.subtract(old[1])
    require(all(t >= 0 and t % 2 == 0 for t in counts.values()), "invalid joint")
    return only([k for k, n in counts.items() for _ in range(n//2)])


def entries(hist):
    return bag(j for j, val in hist.items() for _ in range(integral(val)))


def factor(masses):
    """Invert a symmetric product without comparing any opaque token by magnitude."""
    n = integral(sum(masses.values()))
    if n == 0:
        return (), ()
    pooled = Counter()
    for (a, b), m in masses.items():
        pooled[a] += m
        pooled[b] += m
    total = {a: integral(v) for a, v in pooled.items()}
    piv, root = None, 0
    for a, t in total.items():
        square = integral(t*t - 4*n*masses.get((a,a), 0))
        if square:
            piv, root = a, isqrt(square)
            require(root*root == square, "nonlinear product")
            break
    side = Counter()
    for a, t in total.items():
        if piv is None:
            difference = 0
        elif a == piv:
            difference = root
        else:
            difference = Fraction(total[piv]*t-2*n*masses.get(pair(a,piv), 0), root)
        side[a] = integral(Fraction(t+difference, 2))
    other = Counter(total)
    other.subtract(side)
    left, right = entries(side), entries(other)
    require(len(left) == len(right) == n, "wrong factor mass")
    rebuilt = Counter()
    for a, x in side.items():
        for b, y in other.items():
            if x*y:
                rebuilt[pair(a,b)] += Fraction(x*y, n)
    require(dict(rebuilt) == dict(masses), "invalid factors")
    return pair(left, right)


class View:
    def __init__(self, state, mode, depth):
        require(mode in ("S","M") and depth >= 1, "observation type")
        self.state, self.mode, self.depth = state, mode, depth
        self.root = base(state, depth)
        self.k = self.root[0]

    def cross(self, p, q):
        dist = bag((p, q, self.k))
        result = Counter()
        if self.mode == "M":
            for (kind, legs), num, den in self.state[1]:
                if kind == dist:
                    result[legs] += Fraction(num, den)
        else:
            for a, b, left, right in self.state[1]:
                if pair(a,b) == pair(p,q):
                    for i, ni in Counter(left).items():
                        for j, nj in Counter(right).items():
                            result[pair(i,j)] += Fraction(ni*nj, len(left))
        return result

    def sides(self, d):
        if self.mode == "S":
            return next((pair(l,r) for p,q,l,r in self.state[1] if p == q == d), ((),()))
        return factor(self.cross(d,d))

    def pool(self, d, other=None):
        result = Counter()
        if self.mode == "S":
            for p,q,left,right in self.state[1]:
                if p == d and other in (None,q):
                    result.update(left)
                if q == d and other in (None,p):
                    result.update(right)
        else:
            for ((a,b,c), (x,y)), num, den in self.state[1]:
                if other is not None and (a,b,c) != bag((d,other,self.k)):
                    continue
                for leg in (x,y):
                    if base(leg, self.depth-1)[0] == d:
                        result[leg] += Fraction(num, den)
        return entries(result)


def _mixed(view):
    # True 12/21 histogram from a first cross observation, R1.5.
    c,d = view.root[1]
    h, edge_counts, columns = Counter(), Counter(), Counter()
    special = set()
    for (a,b), amount in view.cross(1,2).items():
        edge, far = (a,b) if a[0] == 1 else (b,a)
        require(edge[0] == 1 and far[0] == 2, "mixed")
        edge_counts[edge] += amount
        columns[far] += amount
    for edge, count in edge_counts.items():
        if c != d and edge[1] == pair(c,d):
            special.add(edge)
            continue
        endpoint, other = (c,d) if c in edge[1] else (d,c)
        u = only(minus(edge[1],endpoint))
        h[merged(view.k,1,2,edge,nonedge(other,u))] += integral(count)
    masses = view.cross(1,2)
    if c != d:
        for y in (c,d):
            far = nonedge(y,y)
            n = integral(columns[far])
            if n:
                total = sum(masses[pair(e,far)] for e in special)
                require(total > 0, "empty exceptional column")
                for e in special:
                    h[merged(view.k,1,2,e,far)] += integral(n*masses[pair(e,far)]/total)
    require(sum(h.values()) == sum(masses.values()), "wrong mixed mass")
    return h


def first_joint(weak, mode, caps=None, center_pair=None):
    """Exact first J, or Unresolved for an ambiguous 11 relaxation.

    center_pair optionally specifies one of two true center pairs, recovered
    from the outer weak tuple. No such option is used for the standalone test.
    """
    v = View(weak, mode, 1)
    k, colors = v.root[:2]
    x,y = colors
    hist = Counter()
    if k == 0:
        for d in (0,1,2):
            for a in v.sides(d)[0]:
                hist[merged(k,d,d,a,a)] += 1
        return entries(hist)
    for u in v.pool(0,k):
        hist[merged(k,0,k,u,v.root)] += 1
    hist.update(_mixed(v))
    count = Counter()
    far = v.pool(2,2)
    n = integral(Fraction(len(far),2))
    for leg in far:
        count.update(leg[1])
    count[x] -= n
    count[y] -= n
    for u,mass in count.items():
        hist[merged(k,2,2,nonedge(x,u),nonedge(y,u))] += integral(Fraction(mass,2))
    left,right = v.sides(1)
    if center_pair is not None:
        require(len(left) == 2 and len(center_pair) == 2, "square expected")
        rem = minus(left+right,*center_pair)
        for a,b in (center_pair, rem):
            hist[merged(k,1,1,a,b)] += 1
    elif len(left) == 1:
        hist[merged(k,1,1,left[0],right[0])] += 1
    elif left:
        choices = set()
        for a,b in dict.fromkeys(((x,y),(y,x))):
            matrix = [[merged(k,1,1,i,j) if anon.allowed(a,b,v.root,i,j,caps or {}) else None
                       for j in right] for i in left]
            tag, h = anon.certify(matrix)
            if tag == anon.AMBIGUOUS:
                raise Unresolved("capacity")
            if tag == anon.UNIQUE:
                choices.add(entries(h))
        if len(choices) != 1:
            raise Unresolved("orientation or infeasible capacity")
        hist.update(choices.pop())
    return entries(hist)


def _star(v1, mode):
    """Return V for a self color, or the two-end sum for an edge color."""
    v = View(v1, mode, 1)
    require(v.k in (0,1), "star")
    result = Counter((0,c) for c in v.root[1])
    result.update((1,e) for e in v.pool(1))
    if v.k == 0:
        result = Counter({k: integral(Fraction(n,2)) for k,n in result.items()})
    return result


def _endpoint_sum(diagonal, mode):
    v = View(diagonal,mode,2)
    a,b = v.pool(0,2)
    return _star(a,mode)+_star(b,mode)


def _locate_square(old3, mode, diagonals, other, resolved, port_rule):
    """Associate two diagonal W2 legs to their W1 near legs, modulo harmless swaps."""
    v = View(old3, mode, 3)
    a = old3[0][0]
    e,f = other
    p,q = diagonals
    if e == f:
        return [(p,e),(q,f)]
    if mode == "S":
        # Alternative proof below works on S as well as M. Use global directions
        # here as an independent check on the merged derivation.
        result = []
        for i,j,left,right in old3[1]:
            if pair(i,j) != (1,2):
                continue
            short,long = (left,right) if i == 1 else (right,left)
            unused = [w[0] for w in short]
            target = []
            for w in long:
                centers = View(w,mode,2).pool(1,1)
                if len(centers) == 2:
                    unused.remove(only(minus(centers,a)))
                else:
                    target.append(w)
            result.append((only(target), only(unused)))
        require(len(result) == 2, "square orientation")
        return result
    qp = View(p,mode,2).sides(1)
    qq = View(q,mode,2).sides(1)
    d = only(minus(qp[0]+qp[1],a,e,f))
    if qp != qq:
        target = pair(pair(a,f),pair(e,d))
        require(target in (qp,qq), "diagonal factors")
        return [(p,e),(q,f)] if qp == target else [(p,f),(q,e)]
    require(a == d, "opposite edges must tie")
    if port_rule:
        if p == q:
            return [(p,e),(q,f)]  # Equal diagonal inputs, a=d
        assigned = _assign_columns(v, p, q, e, f, port_rule)
        if assigned is not None:
            return assigned
    total = _star(a,mode)
    incidences = []
    for self2 in v.pool(0,1):
        vertex = _star(self2[0],mode)
        others = minus(View(self2,mode,2).sides(1)[0],a)
        incidences.extend((vertex,s) for s in others)
    for far,near in resolved:
        twice = total + _star(near,mode)
        twice.subtract(_endpoint_sum(far,mode))
        center = Counter({k:integral(Fraction(n,2)) for k,n in twice.items() if n})
        incidences.remove((center,near))
    require(len(incidences) == 2, "unassigned ports")
    x = only([t for t,c in incidences if c == e])
    wanted = total + _star(e,mode)
    wanted.subtract(x)
    wanted.subtract(x)
    require(all(v >= 0 for v in wanted.values()), "negative star sum")
    wanted = +wanted
    sp, sq = _endpoint_sum(p,mode), _endpoint_sum(q,mode)
    require(wanted in (sp,sq), "missing star sum")
    if sp == sq and p[0] != q[0]:
        if port_rule == "square_vote":
            return _square_vote(v, p, q, e, f, resolved)
        if port_rule == "square_two":
            return _square_two(v, p, q, e, f, resolved)
    return [(p,e),(q,f)] if sp == wanted else [(p,f),(q,e)]


def _square_vote(view, p, q, e, f, resolved):
    """R2.23. All operands are weak states or their projections."""
    A = view.root[2]
    if f[0][2] == A:
        e, f = f, e
    G = f[0][2]
    require(G != A and G != e[0][2], "ambiguous labels")
    degrees = {len(View(h[0],"M",1).sides(1)[0]) for h in view.pool(0,1)}
    degree = only(tuple(degrees))
    def centers(w1):
        return View(w1,"M",1).pool(1,1)
    ports = sum(base(u,2)[2] == G and
                any(len(centers(s)) == 4 for s in View(u,"M",2).pool(2,1))
                for u in view.pool(1,2))
    require(ports >= 2 and ports % 2 == 0, "square port counts")
    votes = Counter()
    for leg,near in resolved:
        if near[0][2] != G:
            continue
        if sum(Fraction(n,d) for _,n,d in leg[0][1]) != degree+1:
            continue
        sides = View(leg,"M",2).sides(2)
        diags = [[s for s in side if len(centers(s)) == 4] for side in sides]
        if any(len(entries) != 1 for entries in diags):
            continue
        def aa(side):
            return any(tuple(t[2] for t in centers(s)) == (A,A) for s in side)
        vote = only([ds[0] for ds,side in zip(diags,sides) if aa(side)])
        require(vote in (p[0],q[0]), "unmatched voted diagonal")
        votes[vote] += 1
    require(sorted([votes[p[0]],votes[q[0]]]) == [ports//2-1,ports//2],
            "square voting premise")
    return [(p,e),(q,f)] if votes[p[0]] > votes[q[0]] else [(p,f),(q,e)]


def _square_two(view, p, q, e, f, resolved):
    """R2.24. The degree and cycle assumptions must be checked externally."""
    A = view.root[2]
    if f[0][2] == A:
        e,f = f,e
    F,G = e[0][2], f[0][2]
    require(G != A and G != F, "orientation")
    degree = only(tuple({len(View(h[0],"M",1).sides(1)[0]) for h in view.pool(0,1)}))
    require(degree in (4,5), "double-square degree")
    def identify(diag, first):
        require(diag in (p[0],q[0]), "unknown diagonal")
        return [(p,e),(q,f)] if (diag == p[0]) == first else [(p,f),(q,e)]
    def candidates(label, extra):
        for leg,near in resolved:
            if near[0][2] != label:
                continue
            if sum(Fraction(n,d) for _,n,d in leg[0][1]) != degree+1+extra:
                continue
            out = []
            for side in View(leg,"M",2).sides(2):
                marked, raw = [], Counter()
                for leg1 in side:
                    ctr = View(leg1,"M",1).pool(1,1)
                    if len(ctr) == 4:
                        marked.append(leg1)
                    else:
                        require(len(ctr) == 2, "bad inner turn")
                        raw[bag(k[2] for k in ctr)] += 1
                if len(marked) == 1:
                    out.append((marked[0],raw))
            if len(out) == 2:
                yield out
    for label in ((G,) if F == A else (G,F)):
        clean = list(candidates(label,0))
        if clean:
            sides = only(clean)
            voted = only([d for d,raw in sides if raw[A,A]])
            return identify(voted,label==G)
    if F != A:
        for label in (G,F):
            sides = only(list(candidates(label,1)))
            possible = [v for (v,raw),(_,other) in (sides,sides[::-1])
                        if raw[A,A] and other[pair(F,G)]]
            require(possible, "unclean turn orientation")
            if len(set(possible)) == 1:
                return identify(possible[0],label==G)
        raise Unresolved("inconsistent single cross hexagon")
    votes = Counter()
    for sides in candidates(A,0):
        sides.sort(key=lambda item:item[1][A,A])
        require(sides[1][1][A,A] == sides[0][1][A,A]+1, "AA turn")
        votes[sides[1][0]] += 1
    require(sum(votes.values()) in (2,3) and set(votes) <= {p[0],q[0]}, "A votes")
    if votes[p[0]] != votes[q[0]]:
        return identify(max(votes,key=votes.get),False)
    sides = only(list(candidates(G,1)))
    require(sides[0][0] == sides[1][0], "split A vote")
    return identify(sides[0][0],True)


def _assign_columns(view, p, q, e, f, port_rule):
    """R2.15. The two distinct diagonal columns contain the exact direction laws."""
    columns = {}
    for (i,j), amount in view.cross(1,2).items():
        near,far = (i,j) if base(i,2)[0] == 1 else (j,i)
        columns.setdefault(far,Counter())[near] += amount
    first,second = columns[p], columns[q]
    require(sum(first.values()) == sum(second.values()) == 1, "diagonal occurrence")
    if first == second:
        if port_rule in ("square_vote","square_two"):
            return None
        forms = set()
        for row in first:
            if any(len(View(leg,"M",1).pool(1,1)) == 4
                   for leg in View(row,"M",2).pool(2,1)):
                forms.add(row[0])
        if len(forms) > 1:
            raise Unresolved("two multi-square ends")
        require(e == f, "inconsistent square labels")
        return [(p,e),(q,f)]
    choice = next(k for k in set(first)|set(second) if first[k] != second[k])
    size = [0,0]
    used = [[],[]]
    a = view.state[0][0]
    for far, law in columns.items():
        count = integral(sum(law.values()))
        one = integral((law[choice]-count*second[choice])/(first[choice]-second[choice]))
        require(0 <= one <= count, "invalid directional coefficient")
        require(all(law[k] == one*first[k]+(count-one)*second[k]
                    for k in set(law)|set(first)|set(second)), "mixture check")
        for d,n in enumerate((one,count-one)):
            size[d] += n
            if far not in (p,q):
                near = only(minus(View(far,"M",2).pool(1,1),a))
                used[d].extend([near]*n)
    assigned = []
    for d,(far, law) in enumerate(((p,first),(q,second))):
        short = tuple(u[0] for u,m in law.items() for _ in range(integral(size[d]*m)))
        assigned.append((far,only(minus(short,*used[d]))))
    require(pair(assigned[0][1],assigned[1][1]) == pair(e,f), "port choice")
    return assigned


def _paired_triangle(left, right, mode, root1, upgrade):
    """Mixed rows survive extra six-cycle witnesses. Only one rival pair allowed."""
    choices = []
    for row in left:
        pairs = View(row,mode,2).cross(1,2)
        values = []
        for i,j in entries(pairs):
            near,far = (i,j) if i[0][0] == 1 else (j,i)
            if near == root1:
                values.append(far)
        require(len(values) in (1,2), "triangle substitution")
        choices.append(values)
    ambiguous = [i for i, options in enumerate(choices) if len(options) == 2]
    if ambiguous:
        if len(ambiguous) != 2:
            raise Unresolved("triangle partners")
        i,j = ambiguous
        choices[i].remove(left[j][0])
        choices[j].remove(left[i][0])
    endpoints = {}
    for value in right:
        endpoints.setdefault(value[0], []).append(upgrade(value))
    require(Counter(only(o) for o in choices) == Counter(x[0] for x in right), "mixed residuals")
    return [(upgrade(row),endpoints[only(possibilities)].pop())
            for row, possibilities in zip(left,choices)]


def _descriptor(weak1, mode, anchor, triangle_leg, root, opposite):
    """Triangle substitution signature after removing the known side."""
    v = View(weak1,mode,1)
    witness = only(minus(v.root[1],anchor))
    stem = only(minus(v.pool(1,1),triangle_leg))
    j = first_joint(weak1,mode)
    mixed = [legs for kind,legs in j if kind == (1,2,2)]
    extra = minus(mixed,pair(root,nonedge(opposite,witness)))
    require(len(extra) <= 1, "multiple extra triangles")
    add = tuple(a for row in extra for a in row if a[0] == 1)
    beyond = bag(intersecting_colors(a,b,v.root) for ds,(a,b) in j if ds == (2,2,2))
    return witness, stem, add, beyond


def _double_rows(v3, mode, upgrade, port_rule):
    left,right = v3.sides(2)
    if not left:
        return []
    if len(left) == 1:
        return [(upgrade(left[0]),upgrade(right[0]))]
    near = [t[0][0] for t in v3.pool(1,1)]
    require(len(near) in (0,2), "multiple triangles")
    x,y = v3.root[1]
    if near and port_rule:
        return _paired_triangle(left,right,mode,v3.state[0][0],upgrade)
    if near:
        p,q = near
        hub = intersecting_colors(p,q,v3.root)
        if only(minus(p[1],hub)) != x:
            p,q = q,p
    if x != y:
        if not all(x in entry[0][0][1] for entry in left) or not all(
                y in entry[0][0][1] for entry in right):
            left,right = right,left
    elif near and p != q:
        def occurrences(side):
            return sum(View(item[0],mode,1).pool(1,1).count(p) for item in side)
        delta = occurrences(left) - occurrences(right)
        require(abs(delta) == len(left), "triangle orientation")
        if delta < 0:
            left,right = right,left
    if near:
        first = [_descriptor(l[0],mode,x,p,v3.root,y) for l in left]
        second = [_descriptor(r[0],mode,y,q,v3.root,x) for r in right]
    else:
        first = [only(minus(l[0][0][1],x)) for l in left]
        second = [only(minus(r[0][0][1],y)) for r in right]
        for c in set(first):
            a = {item[0] for item, group in zip(left,first) if group == c}
            b = {item[0] for item, group in zip(right,second) if group == c}
            if min(len(a),len(b)) > 1:
                raise Unresolved("pentagon group")
    groups = {}
    for r,d in zip(right,second):
        groups.setdefault(d,[]).append(upgrade(r))
    require(Counter(first) == Counter(second), "inconsistent double-distance bags")
    if near:
        for items in groups.values():
            require(len(set(items)) == 1, "inadequate descriptor")
    return [(upgrade(l),groups[d].pop()) for l,d in zip(left,first)]


def delayed(weak3, mode, *, port_rule=False):
    """Return the entire W_XJ^2 on an edge under a stated structural promise.

    False selects R2.8, True selects R2.15, "square_vote" selects R2.23,
    and "square_two" selects R2.24.

    All arguments are from one raw W_X^3. The graph-class promise is external
    and must be checked separately before accepting a certificate.
    """
    require(port_rule is False or port_rule is True or port_rule in ("square_vote","square_two"),
            "unrecognized promise")
    v = View(weak3,mode,3)
    require(v.k == 1, "edge only")
    root1 = weak3[0][0]
    j2 = []
    assignments = {}
    cache = {}

    def upgrade(leg):
        if leg not in cache:
            first = leg[0]
            cache[leg] = (*first, first_joint(first,mode,center_pair=assignments.get(leg)))
        return cache[leg]

    root_plus = upgrade(weak3[0])
    selves = v.pool(0,1)
    require(len(selves) == 2, "endpoints required")
    for w in selves:
        j2.append(merged(1,0,1,upgrade(w),root_plus))
    common = v.pool(1,1)
    if common:
        a,b = common
        j2.append(merged(1,1,1,upgrade(a),upgrade(b)))
    hi = v.pool(2,1)
    low = [w[0] for w in v.pool(1,2)]
    ordinary,diagonals = [], []
    for far in hi:
        centers = View(far,mode,2).pool(1,1)
        if len(centers) == 2:
            short = only(minus(centers,root1))
            low.remove(short)
            ordinary.append((far,short))
        else:
            require(len(centers) == 4, "unsupported center multiplicity")
            diagonals.append(far)
    square = []
    if diagonals:
        require(len(diagonals) == len(low) == 2, "overlapping square roots")
        square = _locate_square(weak3,mode,diagonals,low,ordinary,port_rule)
        for far,short in square:
            center_pair = v.root,short[0]
            if far in assignments:
                require(first_joint(far[0],mode,center_pair=center_pair) ==
                        first_joint(far[0],mode,center_pair=assignments[far]), "ambiguous pushforward")
            assignments[far] = center_pair
    else:
        require(not low, "unassigned near legs")
    for far,near in ordinary+square:
        near_plus = (*near, first_joint(near,mode))
        j2.append(merged(1,1,2,near_plus,upgrade(far)))
    j2.extend(merged(1,2,2,l,r) for l,r in _double_rows(v,mode,upgrade,port_rule))
    if mode == "S":
        table = bag((p,q,bag(upgrade(a) for a in left),bag(upgrade(b) for b in right))
                    for p,q,left,right in weak3[1])
        weakpart = min(table, flip(table))
    else:
        measure = Counter()
        for (kind,(a,b)),num,den in weak3[1]:
            measure[kind,pair(upgrade(a),upgrade(b))] += Fraction(num,den)
        weakpart = bag((key,z.numerator,z.denominator) for key,z in measure.items())
    return root_plus, weakpart, bag(j2)

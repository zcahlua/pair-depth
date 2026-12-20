"""Independent exact symbolic engine on verified discrete frames.

A single arena gives structural tuple equality on a common domain, including
the caller's verified previous colors. Token numbers have no geometric meaning.
The caller binds attributes, order and history to a verified source. No IO.
"""
from collections import Counter, defaultdict, deque
from fractions import Fraction


def pair(a, b):
    return (a, b) if a <= b else (b, a)


def bag(it):
    return tuple(sorted(it))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def discrete(x):
    """Serialize typed discrete values, rejecting nested missing/float values."""
    if type(x) is int:
        return ("i", x)
    if type(x) is str:
        return ("s", x)
    if type(x) is tuple or type(x) is list:
        return ("v", tuple(map(discrete, x)))
    raise ValueError("discrete token must be int, str or a sequence of them")


class Arena:
    def __init__(self):
        self.codes = {}

    def token(self, tag, value):
        return self.codes.setdefault((tag, value), len(self.codes) + 1)


def compress(values):
    table = {}
    return {k: table.setdefault(v, len(table)) for k, v in values.items()}


def refines(a, b):
    require(a.keys() == b.keys(), "different domains")
    seen = {}
    return all(seen.setdefault(v, b[k]) == b[k] for k, v in a.items())


def same_partition(a, b):
    return refines(a, b) and refines(b, a)


def t2(x, adjacency, history, arena):
    # Work from incoming bags, deleting one reverse occurrence each iteration.
    seeds = {(i, j): arena.token("seed", (x[i], label))
             for i, star in enumerate(adjacency) for j, label in star.items()}
    messages = seeds
    for depth in range(10):
        incoming = [bag(messages[j, i] for j in star)
                    for i, star in enumerate(adjacency)]
        if depth == 9:
            break
        next_messages = {}
        for (i, j), seed in seeds.items():
            others = list(incoming[i])
            others.remove(messages[j, i])
            next_messages[i, j] = arena.token(("arc", depth + 1), (seed, tuple(others)))
        messages = next_messages
    atoms = tuple(arena.token("atom", (x[i], inc, old))
                  for i, (inc, old) in enumerate(zip(incoming, history)))
    return atoms, messages, {a: inc for a, inc in zip(atoms, incoming)}


def ball(adjacency, source, r):
    queue = deque([source])
    dist = {source: 0}
    while queue:
        v = queue.popleft()
        if dist[v] < r:
            for w in adjacency[v]:
                if w not in dist:
                    dist[w] = dist[v] + 1
                    queue.append(w)
    return dist


def flip(table):
    return bag((q, p, right, left) for p, q, left, right in table)


def margins(groups):
    table = bag((p, q, bag(a for a, _ in rows), bag(b for _, b in rows))
                for (p, q), rows in groups.items() if rows)
    return min(table, flip(table))


def merged(k, p, q, a, b):
    return bag((p, q, k)), pair(a, b)


def joint(k, groups):
    return bag(merged(k, p, q, a, b)
               for (p, q), rows in groups.items() for a, b in rows)


def crossed(k, groups):
    # Accumulate in each EXACT channel first, never pooling orientations here.
    measure = defaultdict(Fraction)
    for (p, q), rows in groups.items():
        left = Counter(a for a, _ in rows)
        right = Counter(b for _, b in rows)
        for a, count in left.items():
            for b, mult in right.items():
                measure[merged(k, p, q, a, b)] += Fraction(count * mult, len(rows))
    return bag((key, val.numerator, val.denominator) for key, val in measure.items())


def update(k, old, groups, mode):
    if mode == "J":
        return old, joint(k, groups)
    require(mode in {"S", "SJ", "M", "MJ"}, "scheme")
    weak = margins(groups) if mode[0] == "S" else crossed(k, groups)
    if len(mode) == 1:
        return old, weak
    return old, weak, joint(k, groups)


class Frame:
    """Edges are in native bond order, endpoints in increasing atom row order."""

    def __init__(self, atoms, edges, history, arena=None, radius=2, *, raw_colors=False):
        require(type(radius) is int and radius >= 2, "radius")
        n = len(atoms)
        require(n > 0 and len(history) == n and
                all(type(i) is int and i >= 0 for i in history), "history")
        self.r, self.n = radius, n
        self.arena = arena or Arena()
        self.x = tuple(self.arena.token("x", discrete(a)) for a in atoms)
        self.history = tuple(history)
        self.adj = [{} for _ in atoms]
        self.edges = {}
        for i, j, label in edges:
            require(type(i) is type(j) is int and 0 <= i < j < n and
                    (i, j) not in self.edges, "invalid or repeated edge")
            value = self.arena.token("edge", discrete(label))
            self.edges[i, j] = self.adj[i][j] = self.adj[j][i] = value
        self.bonds = tuple(self.edges)
        self.raw_colors = raw_colors
        if raw_colors:
            require(all(h == 0 for h in history), "raw color has no history")
            self.c, self.messages, self.incoming = self.x, {}, {}
        else:
            self.c, self.messages, self.incoming = t2(self.x, self.adj, self.history, self.arena)
        self.dists = [ball(self.adj, i, radius) for i in range(n)]
        self.base = {}
        self.witnesses = {}
        for i, di in enumerate(self.dists):
            for j, d in di.items():
                if j < i:
                    continue
                inc = ()
                if d == 1 and not raw_colors:
                    # Additional order is a deterministic projection from R1.1.
                    # Lower endpoint color first. Incoming at the opposite end.
                    m, rev = self.messages[i, j], self.messages[j, i]
                    if self.c[i] == self.c[j]:
                        require(m == rev, "R1.1 symmetry")
                    inc = (m, rev) if self.c[i] <= self.c[j] else (rev, m)
                self.base[i, j] = (d, pair(self.c[i], self.c[j]), self.edges.get((i, j), 0), inc)
                dj = self.dists[j]
                self.witnesses[i, j] = tuple(
                    (di[w], dj[w], pair(i, w), pair(j, w)) for w in di if w in dj)

    def rows(self, root, states, endpoints=True):
        result = defaultdict(list)
        for p, q, left, right in self.witnesses[root]:
            if endpoints or min(p, q):
                result[p, q].append((states[left], states[right]))
        return result

    def step(self, states, mode, endpoints=True, subset=None):
        require(states.keys() == self.base.keys(), "incomplete leg support")
        domain = self.base if subset is None else subset
        return {e: update(self.base[e][0], states[e], self.rows(e, states, endpoints), mode)
                for e in domain}

    def layers(self, mode, rounds=2, endpoints=True):
        """Exact raw tuples. Expand only two levels to avoid deep tuple hashing."""
        require(type(rounds) is int and 0 <= rounds <= 2, "raw depth")
        states = [self.base]
        for _ in range(rounds):
            states.append(self.step(states[-1], mode, endpoints))
        return states

    def stable(self, mode, cap=None):
        """Colors re-interned per round within this domain. No edge-only stopping."""
        initial = compress(self.base)
        result = [initial]
        limit = len(initial) + 1 if cap is None else min(len(initial) + 1, cap)
        for _ in range(limit):
            old = result[-1]
            new = compress(self.step(old, mode))
            require(refines(new, old), "non-monotone")
            result.append(new)
            if same_partition(new, old):
                return result
        raise TimeoutError("pair iteration cap")

    def bond_keys(self, colors):
        return {e: colors[e] for e in self.edges}

    def diagonal(self, colors):
        return {i: colors[i, i] for i in range(self.n)}

    def ordered(self, edge):
        i, j = edge
        return self.c[i], self.c[j]


def simple_cycles(graph, *, budget=100000):
    """Every simple cycle through length 3r once, including chorded cycles."""
    limit = 3 * graph.r
    found = []
    for source in range(graph.n):
        stack = [(source,)]
        while stack:
            budget -= 1
            if budget < 0:
                raise TimeoutError("cycle traversal cap")
            path = stack.pop()
            for nxt in graph.adj[path[-1]]:
                if nxt == source and len(path) >= 3 and path[1] < path[-1]:
                    found.append(path)
                if nxt > source and nxt not in path and len(path) < limit:
                    stack.append(path + (nxt,))
    return tuple(found)


def geometry(graph, budget=100000):
    cycles = simple_cycles(graph, budget=budget)
    edge_lengths = {e: [] for e in graph.edges}
    vertex_lengths = [[] for _ in graph.c]
    through = [[] for _ in graph.c]
    for path in cycles:
        for j, x in enumerate(path):
            first = pair(path[j - 1], x)
            second = pair(x, path[(j + 1) % len(path)])
            edge_lengths[first].append(len(path))
            vertex_lengths[x].append(len(path))
            through[x].append((len(path), first, second))
    tau = {e: min(seq, default=0) for e, seq in edge_lengths.items()}
    mu = {e: seq.count(tau[e]) for e, seq in edge_lengths.items()}
    edge_ok = all(len(seq) <= 1 for seq in edge_lengths.values())
    return dict(cycles=cycles, turns=through, tau=tau, mu=mu,
                H=all(len(seq) <= 1 for seq in vertex_lengths),
                D=edge_ok and all(len(seq) == len(set(seq)) for seq in vertex_lengths),
                E=edge_ok,
                isolated_small=all(len(s) <= 1 or min(s) >= 6
                                   for s in edge_lengths.values()))


def vertex_colors(graph, geom):
    tau = geom["tau"]
    initial = dict(enumerate(graph.c))

    def step(old, tagged):
        return compress({i: (old[i], bag((label, tau[pair(i, j)] if tagged else 0, old[j])
                                         for j, label in adj.items()))
                         for i, adj in enumerate(graph.adj)})

    v = step(initial, False)
    old = initial
    for _ in range(len(old) + 1):
        new = step(old, True)
        if same_partition(old, new):
            return v, new, {e: (label, tau[e], pair(new[e[0]], new[e[1]]))
                            for e, label in graph.edges.items()}
        old = new
    raise AssertionError("vertex refinement bound")


def port_data(graph, geom, vertices, edges):
    """Turns and two endpoint continuations on the edge-disjoint class."""
    require(geom["E"], "turn equivalence outside domain")
    partners = {e: [] for e in graph.edges}
    groups = {}
    for x, turns in enumerate(geom["turns"]):
        groups[x] = bag((length, pair(edges[e], edges[f])) for length, e, f in turns)
        for _, e, f in turns:
            partners[e].append((vertices[x], edges[f]))
            partners[f].append((vertices[x], edges[e]))
    return groups, {e: bag(v) for e, v in partners.items()}


def port_fixed_point(graph, geom):
    u = dict(enumerate(graph.c))
    s = {e: (label, geom["tau"][e]) for e, label in graph.edges.items()}
    for _ in range(graph.n + len(graph.edges) + 2):
        groups, partners = port_data(graph, geom, u, s)
        v = compress({x: (u[x], bag(s[pair(x, z)] for z in graph.adj[x]), groups[x])
                      for x in u})
        t = compress({e: (s[e], pair(u[e[0]], u[e[1]]), partners[e]) for e in s})
        if same_partition(v, u) and same_partition(t, s):
            return v, t
        u, s = v, t
    raise AssertionError("turn refinement bound")


def port_condition(graph, geom, s):
    """Criterion (2). Caller checks the sandwich premise."""
    groups, _ = port_data(graph, geom, dict(enumerate(graph.c)), s)
    w = compress({x: (c, bag(s[pair(x, z)] for z in graph.adj[x]), groups[x])
                  for x, c in enumerate(graph.c)})
    _, partners = port_data(graph, geom, w, s)
    return refines(s, {e: (geom["tau"][e], pair(w[e[0]], w[e[1]]), partners[e]) for e in s})


def first_change_budget(graph, current):
    """R2.19. Uses only endpoint and directed shortest-path-extension slots.

    Applied on a common graph or union. Returns a number of further rounds
    sufficient to test any future split of current edge classes. Does not
    claim a bound on stabilization after a split.
    """
    require(current.keys() == graph.base.keys(), "complete support")
    if not graph.bonds:
        return 0
    physical = defaultdict(set)
    first = {}
    for e in graph.bonds:
        s = current[e]
        visible = set()
        for p,q,a,b in graph.witnesses[e]:
            if min(p,q) == 0:
                visible.add(a if p == 0 else b)
            elif abs(p-q) == 1:
                visible.add(a if p > q else b)
        bins = Counter(current[p] for p in visible)
        if s in first and first[s] != bins:
            return 1
        first[s] = bins
        for p in visible:
            physical[p].add(s)
    classes = defaultdict(list)
    for p in graph.base:
        if p not in graph.edges and graph.adj[p[0]]:
            require(physical[p], "uncovered auxiliary pair")
            classes[current[p]].append(p)
    slots = sum(first.values(), Counter())
    bound = 2
    for value, pairs in classes.items():
        exposure = min(len(physical[p]) for p in pairs)
        capacity = min(len(pairs), slots[value]//exposure)
        require(capacity >= 1, "budget")
        bound += capacity-1
    return bound

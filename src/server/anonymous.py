"""ID-free certificates. No graph, incidence list, aligned rows or scores here.

The occurrence matrix is local to a channel. None means forbidden. The
supported-cell algorithm uses one matching and path reachability, followed
by additive row/column potentials on a bipartite graph.
"""
from collections import Counter, deque
from .symbolic import bag, pair, merged, require

UNIQUE, AMBIGUOUS, INFEASIBLE = "UNIQUE", "AMBIGUOUS", "INFEASIBLE"


def _one_matching(neighbors):
    n = len(neighbors)
    free = -1
    left, right = [free] * n, [free] * n
    for start in range(n):
        previous = {}
        stack = [start]
        end = free
        while stack and end == free:
            row = stack.pop()
            for column in neighbors[row]:
                if column in previous:
                    continue
                previous[column] = row
                if right[column] == free:
                    end = column
                    break
                stack.append(right[column])
        if end == free:
            return None
        while end != free:
            row = previous[end]
            old = left[row]
            left[row] = end
            right[end] = row
            end = old
    return left, right


def certify(matrix):
    require(isinstance(matrix, (list, tuple)), "matrix")
    n = len(matrix)
    require(all(isinstance(row, (tuple, list)) and len(row) == n for row in matrix),
            "non-square")
    links = [[j for j, val in enumerate(row) if val is not None] for row in matrix]
    for i, row in enumerate(links):
        for j in row:
            hash(matrix[i][j])
    match = _one_matching(links)
    if match is None:
        return INFEASIBLE, None
    left, right = match
    # Reachability on the contracted graph. No permutation enumeration.
    reach = []
    for i in range(n):
        seen = {i}
        todo = [i]
        while todo:
            for j in links[todo.pop()]:
                k = right[j]
                if k not in seen:
                    todo.append(k)
                    seen.add(k)
        reach.append(seen)
    edges = [[] for _ in range(2 * n)]
    for i in range(n):
        for j in links[i]:
            if i in reach[right[j]]:
                edges[i].append((j + n, matrix[i][j]))
                edges[j + n].append((i, matrix[i][j]))
    # Sum of endpoint potentials must be the cell's unit vector.
    potentials = {}
    for start in range(2 * n):
        if start in potentials:
            continue
        potentials[start] = {}
        todo = deque([start])
        while todo:
            i = todo.popleft()
            for j, label in edges[i]:
                other = {k: -v for k, v in potentials[i].items()}
                other[label] = other.get(label, 0) + 1
                if not other[label]:
                    del other[label]
                if j in potentials:
                    if potentials[j] != other:
                        return AMBIGUOUS, None
                else:
                    potentials[j] = other
                    todo.append(j)
    return UNIQUE, dict(Counter(matrix[i][j] for i, j in enumerate(left)))


def remaining(colors, c):
    if c == colors[0]:
        return colors[1]
    if c == colors[1]:
        return colors[0]
    return None


def incoming_type(z, source):
    d, ends, _, directions = z
    require(d == 1 and source in ends and len(directions) == 2, "edge directions unavailable")
    return directions[0 if source == ends[0] else 1]


def endpoint_options(old, table, depth):
    base = old if depth == 1 else old[0]
    k, colors = base[:2]
    options = []
    for x, y in dict.fromkeys((colors, colors[::-1])):
        good = True
        for p, q, left, right in table:
            if not left or len(left) != len(right):
                return []
            for group, dist, anchor in ((left, p, x), (right, q, y)):
                for leg in group:
                    z = leg if depth == 1 else leg[0]
                    if z[0] != dist or anchor not in z[1]:
                        good = False
                    if dist == 0 and z[1] != (anchor, anchor):
                        good = False
            if p == 0 and (len(right) != 1 or right[0] != old):
                good = False
            if q == 0 and (len(left) != 1 or left[0] != old):
                good = False
        if good and (k != 0 or x == y):
            options.append((x, y))
    return options


def allowed(x, y, target, a, b, caps, *, capacity=True):
    k = target[0]
    p, q = a[0], b[0]
    if k == 0:
        return x == y and a == b and remaining(a[1], x) is not None
    if p == 0:
        return a[1] == (x, x) and b == target
    if q == 0:
        return b[1] == (y, y) and a == target
    c = remaining(a[1], x)
    if c is None or c != remaining(b[1], y):
        return False
    # When T2 capacity is not exposed, relax before looking up any direction.
    if p == q == 1 and capacity and c in caps:
        demand = Counter((incoming_type(a, x), incoming_type(b, y)))
        return not (demand - Counter(caps[c]))
    return True


def compatible(x, y, target, a, b, caps, *, capacity=True, cross=True):
    """a,b are independently upgraded first states, only their visible data are used."""
    za, zb = a[0], b[0]
    if not allowed(x, y, target, za, zb, caps, capacity=capacity):
        return False
    k, p, q = target[0], za[0], zb[0]
    if k == 0:
        return a == b
    if not cross or min(p, q) == 0:
        return True
    # This path is only used when the previous recursion included endpoints.
    return (merged(p, k, q, target, zb) in a[2] and
            merged(q, p, k, za, target) in b[2])


def _channel(k, p, q, left, right, condition):
    matrix = [[merged(k, p, q, a, b) if condition(a, b) else None
               for b in right] for a in left]
    return certify(matrix)


def _resolve(old, table, depth, caps, upgraded, capacity, cross):
    target = old if depth == 1 else old[0]
    k = target[0]
    answers = set()
    for x, y in endpoint_options(old, table, depth):
        output = Counter()
        feasible = True
        uncertain = False
        for p, q, left, right in table:
            if depth == 1:
                def check(a, b):
                    return allowed(x, y, target, a, b, caps, capacity=capacity)
            else:
                left = [upgraded[a] for a in left]
                right = [upgraded[b] for b in right]

                def check(a, b):
                    return compatible(x, y, target, a, b, caps, capacity=capacity, cross=cross)
            status, counts = _channel(k, p, q, left, right, check)
            if status == INFEASIBLE:
                feasible = False
                break
            if status == AMBIGUOUS:
                uncertain = True
            else:
                output.update(counts)
        if feasible and uncertain:
            return AMBIGUOUS, None
        if feasible:
            answers.add(bag(output.elements()))
    if not answers:
        return INFEASIBLE, None
    if len(answers) != 1:
        return AMBIGUOUS, None
    return UNIQUE, answers.pop()


def first(weak, caps, *, capacity=True):
    """Input (Z0, S table). Works with or without first-round endpoint rows."""
    old, table = weak
    return _resolve(old, table, 1, caps, None, capacity, False)


def second(weak, caps, *, capacity=True, cross=True, cache=None):
    """Input (S1, S table of S1). No ground-truth J has entered this API.

    Requires zero-leg rows at both depths. Cache, if any, is local to this
    arena/rule only. Missing first dependencies propagate as abstentions.
    """
    old, table = weak
    if cache is None:
        cache = {}
    inputs = {old}
    for p, q, left, right in table:
        inputs.update(left)
        inputs.update(right)
    if (not any(p == 0 for p, q, l, r in table) or
            not any(q == 0 for p, q, l, r in table) or
            any(not any(p == 0 for p, q, l, r in item[1]) or
                not any(q == 0 for p, q, l, r in item[1]) for item in inputs)):
        return "ENDPOINTS_UNKNOWN", None
    upgraded = {}
    for entry in inputs:
        local = visible_caps(entry, caps, 1) if capacity else {}
        key = capacity, entry, bag((color, bag(values)) for color, values in local.items())
        if key not in cache:
            cache[key] = first(entry, local, capacity=capacity)
        status, hist = cache[key]
        if status == INFEASIBLE:
            return INFEASIBLE, None
        if status != UNIQUE:
            continue
        upgraded[entry] = (*entry, hist)
    if len(upgraded) != len(inputs):
        return "DEPENDENCY_UNKNOWN", None
    outcome, hist = _resolve(old, table, 2, caps, upgraded, capacity, cross)
    if outcome != UNIQUE:
        return outcome, None
    # Rebuild the strengthened margins too, without the physical pairing.
    from .symbolic import flip
    strong_table = bag((p, q, bag(upgraded[a] for a in left),
                        bag(upgraded[b] for b in right)) for p, q, left, right in table)
    return UNIQUE, (upgraded[old], min(strong_table, flip(strong_table)), hist)


def visible_caps(weak, caps, depth):
    """Export I^9 just for exposed atom colors. No graph-level inventory."""
    colors = set()

    def visit(value, d):
        if d == 0:
            colors.update(value[1])
            return
        visit(value[0], d - 1)
        for _, _, left, right in value[1]:
            for z in left + right:
                visit(z, d - 1)

    visit(weak, depth)
    return {c: caps[c] for c in colors if c in caps}

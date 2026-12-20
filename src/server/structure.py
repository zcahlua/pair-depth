"""Diagnosis A. Analyze an independently reconstructed discrete scoring frame.

No molecular execution or files here. The anonymous functions receive only a
weak tuple and a dictionary restricted to the exposed c colors. Oracle rows
are constructed and checked separately. An inconsistency is a hard failure.
"""
from collections import Counter, defaultdict
from itertools import combinations

from . import anonymous as anon
from . import symbolic as sg

MODES = ("S", "M", "J", "SJ", "MJ")
RULES = (("color", False, False), ("capacity", True, False), ("cross", True, True))
RELATIONS = ("automorphism", "excluded", "unknown")
CHEM = ("equivalent", "distinct", "unknown")
SCREEN = ("two", "repeat", "vary", "mixed")


class Contradiction(RuntimeError):
    """Do not publish the affected metric. Investigate locally on the server."""


def check(ok, detail):
    if not ok:
        raise Contradiction(detail)


def corners(graph, root):
    x, y = root
    common = graph.adj[x].keys() & graph.adj[y].keys()
    groups = defaultdict(list)
    for w in common:
        groups[graph.c[w]].append(w)
    mixed, varying, mixed_varying = False, False, False
    for ws in groups.values():
        local = min(len({graph.adj[v][w] for w in ws}) for v in root) >= 2
        varying |= local
        for w in ws:
            for a, b, c in ((x, y, w), (y, x, w), (w, x, y)):
                if len(graph.adj[a]) >= 4 and graph.adj[a][b] != graph.adj[a][c]:
                    mixed = True
                    mixed_varying |= local
    return dict(two=len(common) >= 2, repeat=any(len(ws) > 1 for ws in groups.values()),
                vary=varying, mixed=mixed, mixed_varying=mixed_varying)


def fresh_layers(graph):
    # Independent recursion including residuals and all auxiliary positions.
    return {mode: graph.layers(mode) for mode in MODES}


def verify_anonymous(graph, layers):
    """Return per-root certificates, no state-local color IDs in exported counts."""
    sg.require(not graph.raw_colors and graph.r == 2, "capacity requires T2 at radius two")
    one, two = {}, {}
    cache = {}
    for e, z in graph.base.items():
        x, y = (graph.c[i] for i in e)
        for keep in (True, False):
            actual = graph.rows(e, graph.base, keep)
            weak = layers["S"][1][e] if keep else (z, sg.margins(actual))
            caps = anon.visible_caps(weak, graph.incoming, 1)
            for name, enabled in (("color", False), ("capacity", True)):
                status, hist = anon.first(weak, caps, capacity=enabled)
                check(status != anon.INFEASIBLE, "impossible first matrix")
                if status == anon.UNIQUE:
                    check(hist == sg.joint(z[0], actual), "incorrect first certificate")
                one[e, keep, name] = status
            # Strongest first rule should admit all true cells. Check even on abstention.
            for rows in actual.values():
                for a, b in rows:
                    check(anon.allowed(x, y, z, a, b, caps), "true first row rejected")
            if one[e, keep, "color"] == anon.UNIQUE:
                check(one[e, keep, "capacity"] == anon.UNIQUE, "lost color certificate")
    for e in graph.bonds:
        x, y = (graph.c[i] for i in e)
        weak = layers["S"][2][e]
        caps = anon.visible_caps(weak, graph.incoming, 2)
        for name, cap, cross in RULES:
            status, output = anon.second(weak, caps, capacity=cap, cross=cross, cache=cache)
            check(status != anon.INFEASIBLE, "impossible second matrix")
            if status == anon.UNIQUE:
                check(output == layers["SJ"][2][e], "incorrect second certificate")
            two[e, name] = status
        # Validation-only path: conditional true-leg test even if a dependency is unknown.
        for rows in graph.rows(e, layers["SJ"][1]).values():
            for a, b in rows:
                check(anon.compatible(x, y, graph.base[e], a, b, caps), "true second row rejected")
        for a, b in zip(RULES, RULES[1:]):
            if two[e, a[0]] == anon.UNIQUE:
                check(two[e, b[0]] == anon.UNIQUE, "lost second certificate")
    return one, two


def pair_screen(graph, layers, e, f, endpoints):
    if endpoints:
        rows = [graph.rows(edge, graph.base) for edge in (e, f)]
    else:
        rows = [graph.rows(edge, graph.base, False) for edge in (e, f)]
    tied = sg.margins(rows[0]) == sg.margins(rows[1])
    changed = sg.joint(1, rows[0]) != sg.joint(1, rows[1])
    u, v = corners(graph, e), corners(graph, f)
    checks = {key: (u[key] or v[key]) if key == "mixed" else (u[key] and v[key])
              for key in SCREEN}
    check(not (tied and changed) or (all(checks.values()) and
          (u["mixed_varying"] or v["mixed_varying"])), "R1 necessary condition")
    same = graph.base[e] == graph.base[f]
    flags = dict(margin=tied, joint_changed=changed, bare_split=tied and changed,
                 same_initial=same, margin_with_old=tied and same, split_with_old=tied and changed and same)
    prefix = tied
    for key in SCREEN:
        flags["alone_" + key] = checks[key]
        flags["without_" + key] = tied and all(checks[q] for q in SCREEN if q != key)
        prefix = prefix and checks[key]
        flags["through_" + key] = prefix
    if endpoints:
        old = [graph.rows(k, layers["J"][1]) for k in (e, f)]
        flags["conditional_S2"] = sg.margins(old[0]) == sg.margins(old[1])
        flags["conditional_J2_change"] = sg.joint(1, old[0]) != sg.joint(1, old[1])
        flags["ordered_T2"] = graph.ordered(e) == graph.ordered(f)
        for k in (1, 2):
            for mode in MODES:
                flags[f"{mode}{k}_equal"] = layers[mode][k][e] == layers[mode][k][f]
            for mode in ("M", "S"):
                w, strong = flags[f"{mode}{k}_equal"], flags[f"{mode}J{k}_equal"]
                check(not strong or w, "retained scheme did not refine")
                flags[f"{mode}{k}_increment"] = w and not strong
                flags[f"{mode}{k}_increment_ordered"] = w and not strong and flags["ordered_T2"]
            flags[f"J_only{k}"] = flags[f"M{k}_equal"] and not flags[f"J{k}_equal"]
            flags[f"M_only{k}"] = flags[f"J{k}_equal"] and not flags[f"M{k}_equal"]
        flags["first_split_1"] = same and not flags["J1_equal"]
        flags["first_split_2"] = flags["J1_equal"] and not flags["J2_equal"]
    return flags


def stable_flags(graph, *, cap=None, cycle_budget=100000):
    try:
        geo = sg.geometry(graph, budget=cycle_budget)
        v, bi, b = sg.vertex_colors(graph, geo)
        turn_v, turn_e = sg.port_fixed_point(graph, geo) if geo["E"] else (None, None)
        conditions = {e: (geo["tau"][e], sg.pair(v[e[0]], v[e[1]])) for e in graph.edges}
        s0 = graph.bond_keys(graph.base)
        initial = sg.refines(s0, conditions)
        out = {k: geo[k] for k in ("H", "D", "E", "isolated_small")}
        out.update(equitable=sg.refines(dict(enumerate(graph.c)), v), initial=initial,
                   empty=not graph.edges, vertex_classes=len(set(bi.values())),
                   b_classes=len(set(b.values())), cycles=len(geo["cycles"]))
        for mode in MODES:
            seq = graph.stable(mode, cap=cap)
            z = graph.bond_keys(seq[-1])
            second = graph.bond_keys(seq[min(2, len(seq) - 1)])
            halt, stable = sg.refines(s0, second), sg.refines(s0, z)
            tau_readout = sg.refines(second, geo["tau"])
            if graph.r == 2:
                check(tau_readout, "R2.5")
            check(sg.refines(z, b), "stable shorter than tagged vertex refinement")
            if geo["D"]:
                check(initial == halt == stable and sg.same_partition(z, b), "R2.3")
            if geo["E"]:
                check(sg.same_partition(z, turn_e) and
                      sg.same_partition(graph.diagonal(seq[-1]), turn_v), "R2.1")
                for key in (b, s0):
                    check(sg.port_condition(graph, geo, key) == sg.refines(key, z), "R2.2")
            aux = [e for e in graph.base if graph.base[e][0] != 1]
            nonedge = [e for e in aux if e[0] != e[1]]
            def changed(keys):
                return not sg.refines({e: seq[0][e] for e in keys},
                                      {e: seq[-1][e] for e in keys})
            out[mode] = dict(halt=halt, stable=stable, W_to_B=sg.refines(z, b),
                             B_to_W=sg.refines(b, z), tau2=tau_readout,
                             late=not sg.refines(second, z), classes=len(set(z.values())),
                             diagonal_change=changed([(i, i) for i in range(graph.n)]),
                             nonedge_change=changed(nonedge), first_fixed_check=len(seq) - 1)
        return out
    except TimeoutError:
        return {"unresolved": "TRAVERSAL_OR_REFINEMENT_CAP"}


def classify_chem(record):
    ok, eq = record["executable"], record["equivalent"]
    sg.require((ok is None or type(ok) is bool) and (eq is None or type(eq) is bool),
               "chemical ternary")
    return ("equivalent" if eq else "distinct") if ok is True and eq is not None else "unknown"


def symmetry(graph, e, f, image):
    """Check the raw x,h,lambda permutation. No chemistry inference from it."""
    if image is None:
        return "unknown"
    sg.require(len(image) == graph.n and all(type(i) is int for i in image) and
               set(image) == set(range(graph.n)), "invalid symmetry permutation")
    check(sg.pair(image[e[0]], image[e[1]]) == f, "wrong rooted image")
    check(all((graph.x[i], graph.history[i]) == (graph.x[j], graph.history[j])
              for i, j in enumerate(image)), "vertex evidence invalid")
    check(all(graph.edges.get(sg.pair(image[i], image[j])) == label
              for (i, j), label in graph.edges.items()), "edge evidence invalid")
    return "automorphism"


def automorphism_status(graph, e, f, *, budget=20000):
    """Bounded exact rooted search. Returned exclusion requires exhaustion."""
    sg.require(type(budget) is int and budget >= 0, "symmetry cap")
    if graph.base[e] != graph.base[f]:
        return "excluded"
    domains = []
    for x in range(graph.n):
        domains.append(tuple(y for y in range(graph.n) if (x in e) == (y in f) and
                             graph.c[x] == graph.c[y]))
    if any(not d for d in domains):
        return "excluded"
    order = sorted(range(graph.n), key=lambda x: (x not in e, len(domains[x]), -len(graph.adj[x])))
    image = [-1] * graph.n
    used = set()
    stack = [iter(domains[order[0]])]
    while stack:
        d = len(stack) - 1
        x = order[d]
        if image[x] != -1:
            used.remove(image[x])
            image[x] = -1
        y = next(stack[-1], None)
        if y is None:
            stack.pop()
            continue
        budget -= 1
        if budget < 0:
            return "unknown"
        if y in used or any(image[z] != -1 and graph.adj[y].get(image[z]) != lab
                            for z, lab in graph.adj[x].items()):
            continue
        image[x] = y
        used.add(y)
        if len(stack) == graph.n:
            return symmetry(graph, e, f, image)
        stack.append(iter(domains[order[len(stack)]]))
    return "excluded"


def legacy_flags(g, z, e, f):
    """Recompute each frozen symbolic predicate, keeping raw and global orientation separate."""
    groups = [g.rows(k, g.base) for k in (e, f)]
    other = [g.rows(k, g.base, False) for k in (e, f)]
    stage2 = [g.rows(k, z["J"][1]) for k in (e, f)]

    def same_margin(ls, reverse=False):
        def ordered(group):
            return sg.bag((p, q, sg.bag(x for x, y in rows), sg.bag(y for x, y in rows))
                          for (p, q), rows in group.items())
        a, b = map(ordered, ls)
        return a == (sg.flip(b) if reverse else b)

    def counts(ls, exact):
        def key(d):
            return sg.bag(((p, q) if exact else sg.pair(p, q))
                          for (p, q), rows in d.items() for _ in rows)
        return key(ls[0]) != key(ls[1])

    def exact_joint(d):
        return sg.bag((p, q, sg.pair(u, v)) for (p, q), rows in d.items() for u, v in rows)

    def one_hop(k):
        def endpoint(i, j):
            return g.x[i], sg.bag((g.x[v], c) for v, c in g.adj[i].items() if v != j)
        i, j = k
        return sg.pair(endpoint(i, j), endpoint(j, i))

    def different_joint(ls):
        return sg.joint(1, ls[0]) != sg.joint(1, ls[1])

    def same(ls):
        return sg.margins(ls[0]) == sg.margins(ls[1])

    return dict(same_t2=g.ordered(e) == g.ordered(f), same_t2_swapped=g.ordered(e) == g.ordered(f)[::-1],
                same_bond=g.edges[e] == g.edges[f], same_onehop=one_hop(e) == one_hop(f),
                directed_diff=sg.bag(g.base[e][3]) != sg.bag(g.base[f][3]),
                initial_diff=g.base[e] != g.base[f],
                common_count_diff=len(groups[0].get((1, 1), ())) != len(groups[1].get((1, 1), ())),
                count_exact_diff=counts(groups, True), count_diff=counts(groups, False),
                marginal_same_ordered=same_margin(groups), marginal_same_swapped=same_margin(groups, True),
                marginal_same=same(groups), joint_exact_diff=exact_joint(groups[0]) != exact_joint(groups[1]),
                joint_diff=different_joint(groups), joint_nonendpoint_diff=different_joint(other),
                margin_no_endpoints_same=same(other), joint_no_endpoints_diff=different_joint(other),
                layer1_diff=z["J"][1][e] != z["J"][1][f],
                layer2_diff=z["J"][2][e] != z["J"][2][f],
                layer2_marginal_same=same(stage2), layer2_message_diff=different_joint(stage2))


def _both(e, f, first, second):
    out = {}
    for name, cap, cross in RULES:
        out["match2_" + name] = all(second[k, name] == anon.UNIQUE for k in (e, f))
        if not cross:
            out["match1_" + name] = all(first[k, True, name] == anon.UNIQUE for k in (e, f))
    for which in ("match1", "match2"):
        out[which+"_gain_capacity"] = out[which+"_capacity"] and not out[which+"_color"]
    out["match2_gain_cross"] = out["match2_cross"] and not out["match2_capacity"]
    return out


class Tally:
    """Counters have explicit units and panels. No identifiers in output rows."""

    def __init__(self):
        self.data = defaultdict(Counter)

    def emit(self, key, **flags):
        row = self.data[key]
        row["denominator"] += 1
        for name, value in flags.items():
            sg.require(type(value) is bool and name != "denominator", "invalid indicator")
            row[name] += int(value)

    def add(self, other):
        for key, row in other.data.items():
            self.data[key].update(row)

    def export(self):
        return [{"panel": key[0], "split": key[1], "cohort": key[2], "unit": key[3],
                 "eligibility": key[4], "symmetry": key[5], "endpoints": key[6],
                 "counts": dict(sorted(values.items()))}
                for key, values in sorted(self.data.items())]


def tally_frame(tally, g, split, cohort, *, labels=None, gold=None,
                wrong=None, layers=None, symmetry_budget=20000, cycle_budget=100000,
                iteration_cap=None):
    """A single ALL or FREE state, and the matching REF comparison set if supplied.

    labels maps native competitor index -> (old predicate record, audit record).
    Chemistry and wrong-site annotations never participate in grouping.
    """
    sg.require(split in ("train", "valid") and cohort in ("full", "matched", "anomalous"),
               "unrecognized scope")
    panel = "FREE" if labels is None else "ALL"
    sg.require(panel != "FREE" or (split == "valid" and gold is None and wrong is None), "FREE")
    base = (panel, split, cohort)
    z = fresh_layers(g) if layers is None else layers
    first, second = verify_anonymous(g, z)
    geometry = stable_flags(g, cycle_budget=cycle_budget, cap=iteration_cap)
    grouped = defaultdict(list)
    for edge in g.bonds:
        grouped[g.base[edge]].append(edge)
    flags = dict(nontrivial=any(len(block) > 1 for block in grouped.values()), empty=not g.bonds,
                 geometry_unknown="unresolved" in geometry)
    if "unresolved" not in geometry:
        flags.update({k: geometry[k] for k in ("H", "D", "E", "equitable", "isolated_small", "initial")})
        for mode in MODES:
            for k, v in geometry[mode].items():
                if type(v) is bool:
                    flags[mode + "_" + k] = v
    tally.emit(base+("state", "all", "all", "kept"), **flags)
    if flags["nontrivial"]:
        tally.emit(base+("state_nontrivial", "all", "all", "kept"), **flags)
    for block in grouped.values():
        tally.emit(base+("initial_class", "all", "all", "kept"), singleton=len(block) == 1,
                   split_S2=len({z["S"][2][e] for e in block}) > 1,
                   split_SJ2=len({z["SJ"][2][e] for e in block}) > 1,
                   split_J2=len({z["J"][2][e] for e in block}) > 1)
    for e in g.base:
        d = g.base[e][0]
        unit = ("self", "edge", "distance2")[d]
        for keep in (True, False):
            info = {"unique_" + rule: first[e, keep, rule] == anon.UNIQUE
                    for rule in ("color", "capacity")}
            info["gain_capacity"] = info["unique_capacity"] and not info["unique_color"]
            if d == 1:
                info.update(corners(g, e))
                if keep:
                    for name, _, _ in RULES:
                        info["match2_"+name] = second[e, name] == anon.UNIQUE
                        info["dependency_"+name] = second[e, name] == "DEPENDENCY_UNKNOWN"
                    info["match2_gain_capacity"] = info["match2_capacity"] and not info["match2_color"]
                    info["match2_gain_cross"] = info["match2_cross"] and not info["match2_capacity"]
            tally.emit(base+(unit, "all", "all", "kept" if keep else "removed"), **info)
    cache = {}

    def emit_pair(name, e, f, chem, image):
        pairkey = sg.pair(e, f)
        if pairkey not in cache:
            status = symmetry(g, e, f, image) if image is not None else automorphism_status(
                g, e, f, budget=symmetry_budget)
            cache[pairkey] = status
        status = cache[pairkey]
        if image is not None:
            status = symmetry(g, e, f, image)
            cache[pairkey] = status
        for keep in (True, False):
            values = pair_screen(g, z, e, f, keep)
            if keep:
                values.update(_both(e, f, first, second))
                for criterion in ("color", "capacity", "cross"):
                    criterion_passed = values["match2_" + criterion]
                    values["S2_tie_match_" + criterion] = values["S2_equal"] and criterion_passed
                    values["S2_tie_ordered_match_" + criterion] = (
                        values["S2_equal"] and values["ordered_T2"] and criterion_passed)
                values["S2_tie_no_witness"] = values["S2_equal"] and status != "automorphism"
                values["S2_tie_match_no_witness"] = (
                    values["S2_tie_no_witness"] and values["match2_cross"])
                values["geometry_unknown"] = "unresolved" in geometry
                values["match2_geometry_unknown"] = values["match2_cross"] and "unresolved" in geometry
                if "unresolved" not in geometry:
                    values.update(H=geometry["H"], E=geometry["E"],
                                  stable_global=geometry["J"]["stable"])
                values["match2_outside_E"] = (values["match2_cross"] and
                                              "unresolved" not in geometry and not geometry["E"])
                if status == "automorphism":
                    check(all(values[mode+"2_equal"] for mode in MODES), "automorphism split")
            endpoint = "kept" if keep else "removed"
            units = (["within_initial_class_pair"] if name in ("ALL", "FREE")
                     else ["pair", "initial_tie"] if values["same_initial"] else ["pair"])
            for unit in units:
                for eligibility in ("all", chem) if chem != "all" else ("all",):
                    for symmetry_group in ("all", status):
                        tally.emit((name, split, cohort, unit, eligibility, symmetry_group, endpoint), **values)

    if labels is not None:
        sg.require(type(gold) is int and 0 <= gold < len(g.bonds) and
                   set(labels) == set(range(len(g.bonds))) - {gold}, "changed candidate universe")
        sg.require(wrong is None or type(wrong) is int and wrong in labels, "wrong-site key")
        e = g.bonds[gold]
        for idx, (prior, audit) in labels.items():
            f = g.bonds[idx]
            got = legacy_flags(g, z, e, f)
            for k, result in got.items():
                check(audit[k] is result, "frozen audit predicate changed")
                if k not in ("margin_no_endpoints_same", "joint_no_endpoints_diff"):
                    check(prior[k] is result, "frozen P3 predicate changed")
            chem = classify_chem(audit)
            image = audit.get("image")
            emit_pair("REF", e, f, chem, image)
            if idx == wrong:
                emit_pair("WRONG", e, f, chem, image)
    for block in grouped.values():
        for e, f in combinations(block, 2):
            emit_pair(panel, e, f, "all", None)
    return flags

"""Diagnosis B. Per-reaction P1 ledger and conditional block certificates.

An authenticated P1 event is the baseline choice when the probability vector
is copied. No re-sorting of that local tie is inferred from selected values.
An exact optional sidecar applies only to the rational comparator. All graph
and native replay functions are provided by a future verified server host.
"""
from collections import Counter
from fractions import Fraction
from math import isfinite

from .archive import RUN, canonical, history_key
from .bridge import Missing, Transition, make_frame, prefix_rows
from .structure import MODES
from .symbolic import Arena, require

COMPARISONS = ("T2_Z0", "Z0_S1", "Z0_S2", "S1_SJ1", "S2_SJ2", "M1_MJ1", "M2_MJ2")
TRACKS = ("copy", "strict_real", "lookup_real")
PASSED = {"UNSPLIT", "STRICT_BOUND", "ROBUST_EQUALITY", "COPY_FIXED_SUPPORT"}


def agree(ok, reason="LINEAGE_MISSING"):
    if not ok:
        raise Missing(reason)


def fields(row, expected, reason="LINEAGE_MISSING"):
    for key, value in expected.items():
        agree(key in row and type(row[key]) is type(value) and row[key] == value, reason)


def label(action):
    return canonical(action).decode("utf8")


class Layout:
    def __init__(self, graph, maps, vocab, width):
        self.graph, self.maps = graph, tuple(maps)
        self.bond = tuple(map(label, vocab["bond"]))
        self.atom = tuple(map(label, vocab["atom"]))
        self.edges = [tuple(sorted((maps[i], maps[j]))) for i, j in graph.bonds]
        self.cut = len(self.edges) * len(self.bond)
        self.size = self.cut + len(maps) * len(self.atom) + 1
        self.k = width
        agree(self.cut > 0 and self.atom and len(set(self.bond)) == len(self.bond)
              and len(set(self.atom)) == len(self.atom) and self.size >= width
              and len(maps) == graph.n, "MISSING_TABLE")
        agree(all(a[0] in ("Change Bond", "Delete Bond") for a in vocab["bond"])
              and all(a[0] in ("Change Atom", "Attaching LG") for a in vocab["atom"]),
              "VOCAB_UNKNOWN")

    def head(self, i):
        agree(type(i) is int and 0 <= i < self.size, "MISSING_TABLE")
        return "bond" if i < self.cut else "stop" if i == self.size - 1 else "atom"

    def effective_index(self, action, site):
        if action == "Terminate":
            agree(site == [], "MISSING_TABLE")
            return self.size - 1
        agree(type(action) in (list, tuple) and len(action) == 2, "VOCAB_UNKNOWN")
        name = label(action)
        if name in self.bond:
            agree(type(site) in (list, tuple) and len(site) == 2 and
                  all(type(i) is int for i in site) and tuple(site) in self.edges, "MISSING_TABLE")
            return self.edges.index(tuple(site)) * len(self.bond) + self.bond.index(name)
        agree(name in self.atom, "VOCAB_UNKNOWN")
        agree(type(site) is int and site in self.maps, "MISSING_TABLE")
        return self.cut + self.maps.index(site) * len(self.atom) + self.atom.index(name)

    def compare_slots(self, chunk, scores):
        """Necessary reverse-lookup conditions without claiming a full top-k vector."""
        selected = {}
        effective = {}
        for e in chunk:
            i, val = e["flat_idx"], e["raw_prob"]
            head = self.head(i)
            j = self.effective_index(e["action"], e["edit_atom"])
            agree(self.head(j) == head and i <= j and i not in selected, "LOOKUP_UNKNOWN")
            agree(effective.setdefault((head, val), j) == j, "LOOKUP_UNKNOWN")
            selected[i] = val
        threshold = chunk[-1]["raw_prob"]
        for (head, val), j in effective.items():
            agree((selected[j] == val) if j in selected else val == threshold, "LOOKUP_UNKNOWN")
            if val == 0:
                # At a zero cutoff all positive coordinates were selected. A
                # later positive member of this head is not an equal zero.
                last_zero = max(i for i in range(self.size)
                                if self.head(i) == head and selected.get(i, 0) == 0)
                agree(last_zero == j, "LOOKUP_UNKNOWN")
        if scores is not None:
            agree(type(scores) in (list, tuple) and len(scores) == self.size and
                  all(type(s) in (Fraction, int) and 0 <= s <= 1
                                                    for s in scores) and sum(scores) > 0, "TIE_OR_NUMERIC")
            agree(all(scores[i] == Fraction(v) for i, v in selected.items()), "TIE_OR_NUMERIC")
            agree(sorted(scores, reverse=True)[:self.k] == [Fraction(e["raw_prob"]) for e in chunk],
                  "TIE_OR_NUMERIC")
            for (head, val), j in effective.items():
                agree(j == max(i for i, w in enumerate(scores) if w == val and self.head(i) == head),
                      "LOOKUP_UNKNOWN")

    def site_descriptors(self, layers, comparison):
        """One descriptor per bond, repeated over the full label span by keys()."""
        require(comparison in COMPARISONS, "comparison")
        for root in self.graph.bonds:
            native = self.graph.ordered(root)
            z = self.graph.base[root]
            if comparison == "T2_Z0":
                yield native, z
            elif comparison.startswith("Z0_"):
                yield (native, z), layers["S"][int(comparison[-1])][root]
            else:
                mode, depth = comparison[0], int(comparison[1])
                yield (native, z, layers[mode][depth][root]), layers[mode+"J"][depth][root]

    def keys(self, sites):
        """The pinned softmax has every column present. Post-step failure is irrelevant."""
        old, extra, heads = [], [], []
        for before, after in sites:
            for j, name in enumerate(self.bond):
                old.append(("bond", j, name, "unmasked", before))
                extra.append(after)
                heads.append("bond")
        for site in range(len(self.maps)):
            for j, name in enumerate(self.atom):
                old.append(("atom", site, j, name, "unmasked"))
                extra.append(0)
                heads.append("atom")
        old.append(("stop",))
        extra.append(0)
        heads.append("stop")
        agree(len(old) == self.size, "MISSING_TABLE")
        return old, extra, heads


def split_sites(sites):
    observed = {}
    return any(observed.setdefault(a, b) != b for a, b in sites)


def prefix(layout, layers, scores):
    """Only local diagnostics. Lineage and final replay are still mandatory."""
    statuses = {}
    for comparison in COMPARISONS:
        sites = list(layout.site_descriptors(layers, comparison))
        # Every bond has every label and each unmodified action is a singleton.
        # Thus one site comparison is exactly equivalent to checking all columns.
        split = split_sites(sites)
        status = {"copy": "STRUCTURAL_SPLIT_UNEXCLUDED" if split else "UNSPLIT"}
        require(scores is None, "T3 has no score sidecar")
        status.update(strict_real="MISSING_SCORES" if split else "UNSPLIT",
                      lookup_real="MISSING_SCORES" if split else "UNSPLIT",
                      uniform_eligible=None)
        statuses[comparison] = status
    return statuses


def baseline(ref, outcome):
    """A missing baseline or changed reaction identity blocks the entire panel."""
    require(ref["split"] == "valid" and outcome["reaction_id"] == ref["reaction_id"]
            and outcome["cluster_id"] == ref["cluster_id"] and outcome["run_id"] == RUN
            and outcome["model"] == "Bpub" and outcome["done"] is True
            and outcome["seed"] is None and type(outcome["reference_set_match"]) is bool,
            "baseline identity")
    rank = outcome["first_correct_rank"]
    require(type(outcome["paths"]) is list and len(outcome["paths"]) <= 10 and
            (rank is None or type(rank) is int and 1 <= rank <= len(outcome["paths"])),
            "baseline rank")
    for k in (1, 3, 5, 10):
        require(type(outcome[f"top{k}"]) is int and
                outcome[f"top{k}"] == int(rank is not None and rank <= k), "baseline hit flags")
    return rank == 1


def components(smi):
    require(type(smi) is str, "baseline output type")
    if smi in ("", "final_smi_unmapped"):
        return None
    parts = frozenset(smi.split("."))
    require("" not in parts, "invalid baseline components")
    return parts


def verify_paths(ref, outcome, backend):
    gold = backend.truth(ref["reactants"])
    require(gold, "missing baseline truth")
    labels = [components(path["final_smi"]) for path in outcome["paths"]]
    first = next((k for k, v in enumerate(labels, 1) if v == gold), None)
    require(outcome["first_correct_rank"] == first, "baseline first hit changed")
    valid = [v for v in labels if v is not None]
    duplicates = len(valid) - len(set(valid))
    reason = None if valid else ("all_invalid" if labels else "no_finished_path")
    require(outcome["invalid"] == labels.count(None) and outcome["returned"] == len(labels)
            and outcome["duplicates"] == duplicates and outcome["failure_reason"] == reason and
            outcome["duplicate_rate"] == (duplicates / len(labels) if labels else 0.0),
            "terminal summary changed")


def _proposal(event, parent, parent_order, pid, step, rank, digest, mass, rid):
    fields(event, dict(reaction_id=rid, run_id=RUN, step=step, parent_id=parent,
                       parent_order=parent_order, path_id=pid, topk_rank=rank,
                       history_key=digest, selected_before_validation=True))
    raw = event["raw_prob"]
    agree(type(raw) is float and isfinite(raw) and 0 <= raw <= 1, "TIE_OR_NUMERIC")
    factor = round(raw, 4)
    stop = event["action"] == "Terminate"
    fields(event, dict(step_prob=factor, score=mass*factor, finished=stop), "TIE_OR_NUMERIC")
    prune = event["pruned_at_step"]
    agree(prune is None or (type(prune) is int and step <= prune <= 9 and
                             (stop or prune == step)))
    agree(all(type(event[key]) is bool for key in ("legal", "retained", "attachment_fallback")))
    agree(type(event["replay_attachment_fallbacks"]) is int and event["replay_attachment_fallbacks"] >= 0)
    agree(not stop or (event["legal"] and event["edit_atom"] == [] and not event["attachment_fallback"]))
    if stop and prune is not None:
        agree(event["exception_type"] is None, "TRANSITION_UNKNOWN")
    agree((event["retained_rank"] is not None) == event["retained"] and
          event["retained"] == (event["legal"] and event["pruned_at_step"] != step))
    if not event["legal"]:
        agree(prune is None and event["failure_reason"] in ("copy", "edit", "graph")
              and event["exception_type"] is not None)
    elif prune is not None:
        agree(event["failure_reason"] == "pruned")
    elif not stop:
        agree(event["failure_reason"] == ("max_steps" if step == 9 else None))
    if not (stop and event["retained"] and prune is None):
        fields(event, dict(final_rank=None, final_set_key=None, replay_attachment_fallbacks=0))
    return factor


def _rank_pool(pool, events, backend, step, width):
    scores = [events[pid-1]["score"] for pid in pool]
    indices = tuple(backend.select(scores, width))
    agree(all(type(j) is int and 0 <= j < len(pool) for j in indices)
          and len(set(indices)) == len(indices) == min(width, len(pool)), "TIE_OR_NUMERIC")
    agree([scores[j] for j in indices] == sorted(scores, reverse=True)[:width], "TIE_OR_NUMERIC")
    selected = [pool[j] for j in indices]
    ranks = {v: i for i, v in enumerate(selected, 1)}
    for pid in pool:
        e = events[pid-1]
        if pid in ranks:
            agree(e["pruned_at_step"] is None or e["pruned_at_step"] > step, "TIE_OR_NUMERIC")
            if e["step"] == step:
                fields(e, dict(retained=True, retained_rank=ranks[pid]), "TIE_OR_NUMERIC")
        else:
            agree(e["pruned_at_step"] == step, "TIE_OR_NUMERIC")
    return selected


def _replay(ref, outcome, events, backend, vocab, sidecars, width, record, on_frame):
    root = backend.start(ref["product"])
    live = [0]
    # Distinct path keys persist even if actions and textual histories coincide.
    nodes = {0: (root, (), (), [], [], [], 1.0)}
    arena = Arena()
    cursor, n = 0, 0
    for step in range(1, 10):
        active = [pid for pid in live if not pid or not events[pid-1]["finished"]]
        if not active:
            break
        pool = [pid for pid in live if pid and events[pid-1]["finished"]]
        children = {pid: nodes[pid] for pid in pool}
        for parent in active:
            n += 1
            mol, old_maps, colors, edits, sites, probs, mass = nodes[parent]
            graph, maps = make_frame(backend, mol, arena, old_maps, colors)
            layout = Layout(graph, maps, vocab, width)
            scores = sidecars.get(n)
            chunk = events[cursor:cursor+width]
            agree(len(chunk) == width)
            key = history_key(ref["product"], edits, sites)
            previous = 1.0
            for rank, event in enumerate(chunk, 1):
                cursor += 1
                factor = _proposal(event, parent, n, cursor, step, rank, key, mass, ref["reaction_id"])
                agree(event["raw_prob"] <= previous, "TIE_OR_NUMERIC")
                previous = event["raw_prob"]
                if event["finished"]:
                    child = Transition(mol)
                else:
                    child = backend.advance(mol, event["action"], event["edit_atom"])
                agree(event["legal"] == (child.failure is None) and
                      event["attachment_fallback"] == child.fallback, "TRANSITION_UNKNOWN")
                if not event["finished"]:
                    agree(event["exception_type"] == child.exception, "TRANSITION_UNKNOWN")
                if not event["legal"]:
                    agree(child.failure == event["failure_reason"], "TRANSITION_UNKNOWN")
                    continue
                agree(child.molecule is not None, "TRANSITION_UNKNOWN")
                if not event["finished"]:
                    _, _, new = backend.read(child.molecule)
                    prefix_rows(maps, new)
                pool.append(cursor)
                children[cursor] = (child.molecule, maps, graph.c, edits+[event["action"]],
                                    sites+([] if event["finished"] else [event["edit_atom"]]),
                                    probs+[factor], mass*factor)
            layout.compare_slots(chunk, None)
            # Full first support, then exactly the bond rows queried by the old action blocks.
            layers = {}
            for mode in MODES:
                first_layer = graph.step(graph.base, mode)
                layers[mode] = [graph.base, first_layer, graph.step(first_layer, mode, subset=graph.bonds)]
            error = None
            if scores is not None:
                try:
                    layout.compare_slots(chunk, scores)
                except Missing as exc:
                    # This optional score artifact cannot invalidate a sealed copy-only trace.
                    error, scores = exc.reason, None
            status = prefix(layout, layers, scores)
            if error:
                for data in status.values():
                    if data["copy"] != "UNSPLIT":
                        data.update(strict_real=error, lookup_real=error)
            record.append((n, status))
            if on_frame is not None:
                on_frame(graph, layers)
        live = _rank_pool(pool, events, backend, step, width)
        nodes = {pid: children[pid] for pid in live}
    agree(cursor == len(events) and n and not set(sidecars).difference(range(1, n+1)))
    stops = [pid for pid in live if events[pid-1]["finished"]]
    agree(len(stops) == len(outcome["paths"]))
    for rank, (pid, path) in enumerate(zip(stops, outcome["paths"]), 1):
        e = events[pid-1]
        _, _, _, edits, sites, factors, score = nodes[pid]
        fields(path, dict(steps=len(edits), edits=edits, edits_atom=sites, edits_prob=factors, prob=score))
        smi, fallbacks, error = backend.terminal_record(root, edits, sites)
        agree(smi == path["final_smi"], "TRANSITION_UNKNOWN")
        parts = components(smi)
        fields(e, dict(final_rank=rank, final_set_key=".".join(sorted(parts)) if parts else None,
                       replay_attachment_fallbacks=fallbacks, pruned_at_step=None, exception_type=error,
                       failure_reason=None if parts else (smi or "empty_final_smi")),
               "TRANSITION_UNKNOWN")
    stats = dict(expanded=n, candidates=cursor, returned=len(stops), unfinished=len(live)-len(stops),
                 rejected=sum(not e["legal"] for e in events),
                 pruned=sum(e["pruned_at_step"] is not None for e in events),
                 attachment_fallbacks=sum(e["attachment_fallback"] for e in events),
                 replay_attachment_fallbacks=sum(e["replay_attachment_fallbacks"] for e in events))
    fields(outcome["search_stats"], stats)
    agree(outcome["truncated"] is bool(stats["unfinished"]))


def assess(ref, outcome, events, backend, vocab, *, sidecars=None, width=10, on_frame=None):
    """Only a synthetic caller may set a nonnative k. Real driver fixes 10."""
    require(not sidecars, "T3 copy-only")
    hit = baseline(ref, outcome)
    record, missing = [], None
    # Missing or corrupt baseline truth is a panel error, not a local gap.
    verify_paths(ref, outcome, backend)
    try:
        _replay(ref, outcome, events, backend, vocab, sidecars or {}, width, record, on_frame)
    except Missing as exc:
        missing = exc.reason
    results = {}
    for comparison in COMPARISONS:
        uniform = [d[comparison]["uniform_eligible"] for _, d in record]
        for track in TRACKS:
            reasons = [d[comparison][track] for _, d in record if d[comparison][track] not in PASSED]
            if missing:
                reasons.append(missing)
            elif not record:
                reasons.append("LINEAGE_MISSING")
            results[comparison, track] = dict(
                first=reasons[0] if reasons else None, reasons=sorted(set(reasons) |
                    ({"STRUCTURAL_SPLIT_UNEXCLUDED"} if any(
                        d[comparison]["copy"] != "UNSPLIT" and d[comparison][track] not in PASSED
                        for _, d in record) else set())),
                expanded_checked=len(record), valid_trace=missing is None and bool(record),
                uniform_eligible=False if False in uniform else
                None if missing or not record or None in uniform else True)
    return dict(hit=hit, reaction_id=ref["reaction_id"], run_id=outcome["run_id"],
                matched=outcome["reference_set_match"], results=results,
                prefixes=record, failure=missing)


def aggregate(ids, hits, reports, comparison, track, *, uniform=False):
    """Retain the entire denominator. Only call with reports produced by assess."""
    ids = tuple(ids)
    domain = set(ids)
    require(ids and len(domain) == len(ids) and all(type(i) is str and i for i in ids)
            and set(hits) == domain and all(type(v) is bool for v in hits.values())
            and set(reports) <= domain, "missing or damaged baseline")
    require(comparison in COMPARISONS and track in TRACKS, "unknown track")
    n, successes = len(ids), sum(hits.values())
    counts = Counter()
    first, all_reasons = Counter(), Counter()
    eligibility = Counter()
    for i in ids:
        item = reports.get(i)
        if item is None:
            reasons, reason, eligible = ["MISSING_TABLE"], "MISSING_TABLE", None
        else:
            require(item.get("reaction_id") == i and item.get("run_id") == RUN and
                    item["hit"] is hits[i], "misbound certificate or conflicting hit")
            result = item["results"][comparison, track]
            reasons, reason, eligible = result["reasons"], result["first"], result["uniform_eligible"]
            require((reason in reasons if reasons else reason is None) and
                    (eligible is None or type(eligible) is bool) and
                    (bool(reasons) or (result["valid_trace"] is True and
                     type(result["expanded_checked"]) is int and result["expanded_checked"] > 0)),
                    "empty or broken certificate")
        eligibility["unknown" if eligible is None else "yes" if eligible else "no"] += 1
        if reasons:
            counts["uncertified"] += 1
            first[reason] += 1
            all_reasons.update(set(reasons))
            if not hits[i]:
                counts["uncertified_misses"] += 1
                counts["missing_miss"] += int(any(r in {"MISSING_TABLE", "MISSING_SCORES",
                    "LINEAGE_MISSING", "TRANSITION_UNKNOWN", "HISTORY_UNKNOWN", "VOCAB_UNKNOWN"}
                    for r in reasons))
                counts["numeric_miss"] += int(any(r in {"TIE_OR_NUMERIC","LOOKUP_UNKNOWN"} for r in reasons))
                counts["structural_miss"] += int("STRUCTURAL_SPLIT_UNEXCLUDED" in reasons)
        else:
            counts["certified_unchanged"] += 1
    require(counts["certified_unchanged"] + counts["uncertified"] == n and
            counts["uncertified_misses"] <= n - successes, "bad bound")
    rate = Fraction(100 * counts["uncertified_misses"], n)
    publishable = not uniform or eligibility["yes"] == n
    return dict(n=n, hits=successes, misses=n-successes, comparison=comparison, track=track,
                policy="uniform" if uniform else "proportional",
                eligibility=dict(eligibility), eligible_for_bound=publishable,
                bound_pp=[rate.numerator, rate.denominator] if publishable else None,
                first_reason=dict(first), all_reasons=dict(all_reasons),
                **{k: counts[k] for k in ("certified_unchanged", "uncertified",
                                          "uncertified_misses", "missing_miss",
                                          "numeric_miss", "structural_miss")})


def private_evidence(item):
    """Normalize one private receipt. Never send this per-item payload off host."""
    prefixes = []
    for ordinal, entry in item["prefixes"]:
        for comparison in COMPARISONS:
            data = entry[comparison]
            for track in TRACKS:
                status = data[track]
                reasons = [] if status in PASSED else [status]
                if reasons and data["copy"] != "UNSPLIT" and status != data["copy"]:
                    reasons.append(data["copy"])
                prefixes.append(dict(parent_order=ordinal, comparison=comparison, track=track,
                                     result=status, first=reasons[0] if reasons else None,
                                     reasons=reasons, uniform_eligible=data["uniform_eligible"]))
    return dict(run_id=item["run_id"], reaction_id=item["reaction_id"], matched=item["matched"],
                hit=item["hit"], trace_failure=item["failure"], prefixes=prefixes,
                incomplete_or_replay_unknown=item["failure"] is not None,
                reaction=[dict(comparison=key,track=track,**item["results"][key,track])
                          for key in COMPARISONS for track in TRACKS])

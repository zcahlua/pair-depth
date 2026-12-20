"""In-memory pipeline for the two proposed diagnoses. No launch or file writes.

Only an authorized server host may bind real snapshots or call the archive
functions. Synthetic integration tests exercise the record-level interfaces.
"""
from itertools import zip_longest

from . import archive, bridge, free, structure
from .symbolic import require, same_partition


def _index(step, graph, maps, gold):
    result = {}
    for item in step["candidates"]:
        i = item["site"]
        require(type(i) is int and 0 <= i < len(graph.bonds) and i != gold and i not in result,
                "competitor index order")
        edge = graph.bonds[i]
        require(item["map_pair"] == sorted(maps[x] for x in edge) and
                item["before"] == step["state_key"], "competitor binding")
        result[i] = item
    require(set(result) == set(range(len(graph.bonds))) - {gold}, "competitor set")
    return result


def _aligned(graph, maps, pairs, key, step, pos):
    require(step["step"] == pos and step["state_key"] == key and step["atom_maps"] == list(maps)
            and step["bond_maps"] == pairs, "state key or layout drift")
    for field, values in (("atom_colors", graph.c), ("history", graph.history)):
        require(same_partition(dict(enumerate(step[field])), dict(enumerate(values))),
                "symbol or history partition drift")
        if field == "history":
            require(all((x == 0) == (y == 0) for x, y in zip(values, step[field])), "new-row mask")


def structure_case(ref, prior, audit, backend, vocab, *, symmetry_budget=20000, cycle_budget=100000):
    split = ref["split"]
    require(split in archive.SIZES, "split")
    matched = audit["row"]["reference_set_match"]
    require(type(matched) is bool and prior["row"]["reference_set_match"] is matched,
            "reference anomaly panel")
    wrong = None
    if split == "valid":
        row = audit["row"]
        require(row["top1"] in (0, 1), "missing P2 overlay")
        if row["first_error"] == "bond_site" and not row["top1"]:
            require(type(row["first_step"]) is int and type(row["pred_site"]) is int,
                    "incomplete P2 overlay")
            wrong = row["first_step"], row["pred_site"]
    tally = structure.Tally()
    states = 0
    wrong_seen = False
    nontrivial = False
    iterator = bridge.reference_frames(backend, ref)
    for pos, (frame, p, a) in enumerate(zip_longest(iterator, prior["steps"], audit["steps"]), 1):
        require(frame is not None and p is not None and a is not None, "reference length")
        graph, maps, pairs, key = frame
        edit = ref["edits"][pos-1]
        head = ("stop" if edit == "Terminate" else "bond" if edit[0] in
                ("Delete Bond", "Change Bond") else "atom")
        for step in (p, a):
            _aligned(graph, maps, pairs, key, step, pos)
            require(step["head"] == head, "reference head")
        if head != "bond":
            expected = (maps.index(ref["edits_atom"][pos-1]) if head == "atom" else None)
            code = vocab["atom"].index(edit) if head=="atom" and edit in vocab["atom"] else None
            require(all(step["gold_site"] == expected and step["label"] == code
                        and not step["candidates"] for step in (p,a)), "atom/stop binding")
            continue
        gold = a["gold_site"]
        require(type(gold) is int and gold == p["gold_site"] and 0 <= gold < len(pairs) and
                sorted(pairs[gold]) == sorted(ref["edits_atom"][pos-1]), "reference target")
        label = a["label"]
        require(type(label) is int and p["label"] == label and 0 <= label < len(vocab["bond"])
                and free.label(vocab["bond"][label]) == free.label(edit), "reference label")
        left, right = _index(p, graph, maps, gold), _index(a, graph, maps, gold)
        labels = {k: (left[k], right[k]) for k in left}
        site = wrong[1] if wrong is not None and wrong[0] == pos else None
        if site is not None:
            require(site in right and right[site]["map_pair"] == audit["row"]["pred_map"], "wrong-site map")
            wrong_seen = True
        flags = structure.tally_frame(tally, graph, split, "full", labels=labels, gold=gold,
                                      wrong=site, symmetry_budget=symmetry_budget, cycle_budget=cycle_budget)
        nontrivial |= flags["nontrivial"]
        states += 1
    require((wrong is not None) == wrong_seen, "wrong-site record lost")
    tally.emit(("REF", split, "full", "reaction", "all", "all", "kept"),
               has_bond=states > 0, has_nontrivial=nontrivial, reference_anomaly=not matched)
    return tally, matched


def add_case(total, partial, split, matched):
    total.add(partial)
    if split == "valid":
        for key, values in partial.data.items():
            alt = key[:2] + ("matched" if matched else "anomalous",) + key[3:]
            total.data[alt].update(values)


def _bound_results(ref, prior, audit, traces):
    outcome, = traces["outcomes"]
    hit = free.baseline(ref, outcome)
    require(all(row["row"]["reference_set_match"] is outcome["reference_set_match"]
                for row in (prior, audit)) and audit["row"]["top1"] == int(hit), "frozen hit drift")
    require(len(audit["steps"]) == len(traces["reference"]) == ref["n_edits"],
            "changed reference length")
    for step, public in zip(audit["steps"], traces["reference"]):
        for key in ("state_key", "atom_maps", "bond_maps", "gold_site"):
            require(step[key] == public[key], "reference join")
        require(step["head"] == public["gold_head"] and step["label"] == public["gold_label"],
                "reference label join")
    return outcome, hit


def checked_vocabulary(training, native, backend):
    """Native slots must be independently bound to the original checkpoint order.

    Require the in-memory pinned static readout including nine P1 aliases.
    """
    require(native is not None and training["bond"] == native["bond"] and
            len(native["atom"]) == len(training["atom"]) == 152 and len(native["bond"]) == 6,
            "missing or changed native vocabulary")
    changed = []
    for k, (a, b) in enumerate(zip(training["atom"], native["atom"])):
        if a != b:
            require(a[0] == b[0] == "Attaching LG" and
                    backend.C.MolToSmiles(backend.C.MolFromSmiles(b[1]), isomericSmiles=True) == a[1],
                    "P1 vocabulary alias")
            changed.append(k)
    require(changed == [37,42,51,56,70,75,99,116,127], "P1 alias slots")
    return native


def verify_panel_identities(index):
    """Cross-unit checks independent of the absolute P7 denominators."""
    for key, counts in index.items():
        panel, split, cohort, unit, chem, symmetry, ep = key
        require(not (cohort != "full" and split != "valid"), "illegal subcohort")
        if split == "valid" and unit != "product_cluster":
            def group(name):
                return index.get(key[:2] + (name,) + key[3:], {})
            full, matched, odd = group("full"), group("matched"), group("anomalous")
            require(all(full.get(k,0) == matched.get(k,0)+odd.get(k,0) for k in
                        set(full)|set(matched)|set(odd)), "full versus sensitivity")
        if unit == "pair":
            tie_key = key[:3]+("initial_tie",)+key[4:]
            ties = index.get(tie_key, {}).get("denominator", 0)
            require(ties == counts["same_initial"], "lost initial-tie population")
        if unit == "initial_tie":
            parent = key[:3]+("pair",)+key[4:]
            require(parent in index and counts["denominator"] == counts["same_initial"],
                    "spurious initial-tie group")
        if panel == "ALL" and unit == "state":
            def n(group_name, unit_name, direction="kept"):
                k = (group_name,split,cohort,unit_name,"all","all",direction)
                return index.get(k,{}).get("denominator",0)
            states = counts["denominator"]
            require(n("ALL","state_nontrivial") == counts["nontrivial"], "nontrivial states")
            classes = n("ALL","initial_class")
            require(classes > 0, "missing classes")
            info = index["ALL",split,cohort,"initial_class","all","all","kept"]
            nontrivial = classes - info["singleton"]
            for ending in ("kept","removed"):
                bonds = n("ALL","edge",ending)
                require(bonds == n("REF","pair",ending)+states and
                        n("ALL","self",ending) >= 2*states, "missing auxiliary or bond rows")
                pairs = n("ALL","within_initial_class_pair",ending)
                require(0 <= nontrivial <= bonds-classes <= pairs and
                        (pairs == 0) == (bonds == classes) and
                        (nontrivial == 0) == (pairs == 0), "invalid class-pair count")
                if pairs:
                    summary = index["ALL",split,cohort,"within_initial_class_pair","all","all",ending]
                    require(pairs == summary["same_initial"], "outside-class pair")
                    require(sum(index.get(("ALL",split,cohort,"within_initial_class_pair",
                                          "all",status,ending),{}).get("denominator",0)
                                for status in structure.RELATIONS) == pairs, "missing symmetry stratum")



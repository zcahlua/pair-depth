"""Server-side bridge with injected, independently pinned native chemistry modules.

This module imports no molecular or model runtime. It opens no files. The host
must bind the exact archive version, code, vocabulary and numerical backend.
Unknown technical failures propagate. No native transition is executed locally.
"""
from dataclasses import dataclass

from .archive import history_key, sha
from .symbolic import Arena, Frame, require
import json


class Missing(Exception):
    """A local evidence gap on an otherwise authenticated baseline item."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def state_key(smiles, maps, pairs, prefix):
    return sha(json.dumps([smiles, maps, pairs, prefix], separators=(",", ":"),
                          allow_nan=False).encode())


def prefix_rows(previous, current):
    if (not current or any(type(x) is not int or x <= 0 for x in current) or
            len(set(current)) != len(current) or list(current[:len(previous)]) != list(previous)):
        raise Missing("HISTORY_UNKNOWN")
    return tuple(current)


class ContractError(RuntimeError):
    """A replay implementation fault cannot be a rejected proposal."""


def _bits(values, expected):
    if len(values) != expected or any(v not in (0, 1) for v in values):
        raise ContractError("feature drift")
    return tuple(map(int, values))


def _known_transition(exc):
    return (isinstance(exc, (KeyError, ValueError, IndexError)) or
            (type(exc) is RuntimeError and str(exc).lstrip().startswith(
                ("Range Error", "Pre-condition Violation", "Post-condition Violation",
                 "Invariant Violation"))) or
            (type(exc).__name__ in ("AttributeError", "ArgumentError") and
             "NoneType" in str(exc)))


@dataclass(frozen=True)
class Transition:
    molecule: object
    fallback: bool = False
    failure: object = None
    exception: object = None


class NativeReplay:
    """Offline attempt to reproduce CPU chemistry, never a forward pass.

    Authoritative records must also match. Unsupported behavior abstains.
    No argument here attests host authorization, model equality or runtime pins.
    """

    def __init__(self, Chem, features, actions, chem_utils, np):
        self.C, self.features, self.actions = Chem, features, actions
        self.chem, self.np = chem_utils, np

    def start(self, product):
        root = self.C.MolFromSmiles(product)
        if root is None:
            raise Missing("TRANSITION_UNKNOWN")
        self.C.Kekulize(root)
        return root

    def read(self, molecule):
        mol = self.C.Mol(molecule)
        atoms = list(mol.GetAtoms())
        maps = tuple(a.GetAtomMapNum() for a in atoms)
        prefix_rows((), maps)
        x = [_bits(self.features.get_atom_features(a, use_rxn_class=False), 85) for a in atoms]
        edges = []
        for j, bond in enumerate(mol.GetBonds()):
            if j != bond.GetIdx():
                raise ContractError("bond order")
            i, k = sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
            edges.append((i, k, _bits(self.features.get_bond_features(bond), 12)))
        return x, edges, maps

    def mapped(self, molecule):
        return self.C.MolToSmiles(self.C.Mol(molecule))

    def action(self, mol, edit, site, fallback_errors):
        kind, params = edit
        if kind in ("Change Bond", "Delete Bond"):
            return self.actions.BondEditAction(*site, *params, action_vocab=kind).apply(mol)
        if kind == "Change Atom":
            return self.actions.AtomEditAction(site, *params, action_vocab=kind).apply(mol)
        if kind != "Attaching LG":
            raise Missing("VOCAB_UNKNOWN")
        group = self.C.MolFromSmiles(params)
        self.C.Kekulize(group)
        try:
            result = self.chem.attach_lg(main_mol=mol, lg_mol=group, attach_atom_map=site)
        except Exception as exc:
            if not _known_transition(exc):
                raise
            result = mol
            # The observer records a fallback even if the following correction fails.
            fallback_errors.append(type(exc).__name__)
        return self.chem.fix_Hs_Charge(result)

    def advance(self, mol, edit, site):
        stage, errors = "copy", []
        try:
            arg = self.C.Mol(mol)
            stage = "edit"
            child = self.action(arg, edit, site, errors)
            stage = "copy"
            probe = self.C.Mol(child)
            stage = "graph"
            self.read(probe)
            return Transition(child, bool(errors), None, errors[-1] if errors else None)
        except Exception as exc:
            if not _known_transition(exc):
                raise
            return Transition(None, bool(errors), stage, type(exc).__name__)

    def truth(self, reactants):
        mol = self.C.MolFromSmiles(reactants)
        if mol is None:
            raise ValueError("invalid reference")
        for atom in mol.GetAtoms():
            atom.ClearProp("molAtomMapNumber")
        mol = self.C.MolFromSmiles(self.C.MolToSmiles(mol))
        if mol is None:
            raise ValueError("invalid reference roundtrip")
        return frozenset(self.C.MolToSmiles(mol, isomericSmiles=True).split("."))

    def terminal_record(self, shared_product, edits, sites):
        # P0 reuses its original product for the next terminal, even after a fallback.
        require(edits and edits[-1] == "Terminate" and len(sites)+1 == len(edits),
                "invalid terminal script")
        mol, errors = shared_product, []
        try:
            for edit, site in zip(edits[:-1], sites):
                mol = self.action(mol, edit, site, errors)
                if mol is None:
                    raise Missing("TRANSITION_UNKNOWN")
            mol = self.actions.Termination(action_vocab="Terminate").apply(mol)
            for atom in mol.GetAtoms():
                atom.ClearProp("molAtomMapNumber")
            mol = self.C.MolFromSmiles(self.C.MolToSmiles(mol))
            return self.C.MolToSmiles(mol), len(errors), errors[-1] if errors else None
        except Exception as exc:
            if not _known_transition(exc):
                raise
            return "final_smi_unmapped", len(errors), type(exc).__name__

    def select(self, scores, width):
        # Preserve the exact native negative-list argsort and its default kind.
        return tuple(int(i) for i in self.np.argsort([-s for s in scores])[:width])


def make_frame(backend, mol, arena, old_maps=(), old_colors=()):
    x, edges, maps = backend.read(mol)
    maps = prefix_rows(old_maps, maps)
    require(len(x) == len(maps) and len(old_colors) == len(old_maps), "row history")
    history = tuple(old_colors) + (0,) * (len(x) - len(old_colors))
    return Frame(x, edges, history, arena), maps


def reference_frames(backend, ref):
    """Replay every step. Never skip an atom step in the T2 history chain."""
    edits, sites = ref["edits"], ref["edits_atom"]
    require(len(edits) == len(sites) + 1 == ref["n_edits"] and edits[-1] == "Terminate"
            and "Terminate" not in edits[:-1], "reference script")
    arena = Arena()
    product = ref["product"]
    mol = backend.start(product)
    previous, old = (), ()
    for index, action in enumerate(edits):
        mapped = backend.mapped(mol)
        graph, maps = make_frame(backend, mol, arena, previous, old)
        pairs = [[maps[i], maps[j]] for i, j in graph.bonds]
        prefix = history_key(product, edits[:index], sites[:index])
        key = state_key(mapped, list(maps), pairs, prefix)
        yield graph, maps, pairs, key
        if action != "Terminate":
            child = backend.advance(mol, action, sites[index])
            require(child.failure is None and child.molecule is not None and not child.fallback,
                    "reference transition discrepancy")
            if action[0] == "Attaching LG":
                require(child.molecule.GetNumAtoms() > len(maps), "reference attachment growth")
            mol = child.molecule
            previous, old = maps, graph.c


def bind_offline(bound, Chem, rdBase, features, actions, chem_utils, np):
    """Version and file identity checks after trusted host preflight and imports.

    A host must check trusted source paths *before* importing native code too.
    This comparison does not authorize host access or execute a model.
    """
    import platform
    import sys
    from .archive import digest_file
    expected = bound["environment"]
    require(expected["numpy"] == np.__version__ and expected["rdkit"] == rdBase.rdkitVersion
            and expected["python"] == platform.python_version(), "replay runtime differs from P1")
    require(not any(m.split(".")[0] in {"models", "torch", "prepare_data", "retroexp"}
                    for m in sys.modules), "model modules not allowed in offline bridge")
    for module,name,pin in (
            (chem_utils,"utils.chem","b5b5d5e3acf13e40bb5f35a5320fe8fe34c18e237efb8c25b6a0905a0137724a"),
            (features,"utils.mol_features","672835415070438a04e74ecd0511e33c41b42c747a936096d7733fbee1d5036f"),
            (actions,"utils.reaction_actions","af0bf6d3636ee558ce744a4ea82af75800730558b3b4c5aabc7827f16ba3a319")):
        require(module.__name__ == name and digest_file(module.__file__) == pin and
                module.Chem is Chem, "unverified native module")
    require(actions.attach_lg is chem_utils.attach_lg and
            actions.fix_Hs_Charge is chem_utils.fix_Hs_Charge, "native alias binding")
    return NativeReplay(Chem, features, actions, chem_utils, np)

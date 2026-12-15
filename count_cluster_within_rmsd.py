"""count_cluster_within_rmsd.py

For each row in a CSV of (PDB ID, PyMOL-style residue selection) pairs,
assign every member of the protein's RCSB sequence-identity cluster (40 % by
default) deposited on or before a configurable cutoff to either altloc A or
altloc B of the reference, by argmax of a per-segment score:

  --metric lddt  (default): per-residue LDDT over the full aligned chain
                 (``biotite.structure.lddt`` with ``aggregation='residue'``,
                 ``inclusion_radius=15``, ``distance_bins=(0.5, 1, 2, 4)``,
                 ``exclude_same_residue=True``), then ``np.mean`` over the
                 segment's residues. Mirrors sampleworks'
                 ``AllAtomLDDT.compute(selection=...)`` plus the aggregation
                 idiom in ``scripts/eval/lddt_evaluation_script.py`` (lines
                 81–96). Single-residue segments score against the
                 residue's contacts to other residues in the chain. Higher
                 wins.
  --metric rmsd: per-segment RMSD after a global Kabsch backbone fit. Lower
                 wins.

Each evaluable member is counted in exactly one of ``n_assigned_to_A`` /
``n_assigned_to_B``. ``--threshold`` optionally gates the assignment (LDDT
requires winner >= threshold; RMSD requires winner <= threshold); members
that fail the gate stay in ``n_cluster_evaluated`` but are not assigned.

Cluster members are loaded with one altloc per residue, controlled by
``--member-altloc {occupancy, first}``. The reference protein itself is
included in the count when its deposit_date <= cutoff (it appears in its
own RCSB cluster by convention).

Output: an export folder (``--output-dir``) that follows the sampleworks
evaluation data contract (RFC 0001, ``scripts/eval/DATA_CONTRACT.md``):
  - training_cluster.csv: one row per selection part, with ``status`` and
    ``reason`` and the values
      - n_assigned  (JSON dictionary from altloc to members assigned to it)
      - n_cluster_evaluated  (denominator: cluster members actually scored)
      - n_unassigned  (scored members that failed the ``--threshold`` gate)
      - n_selected_resids_missing_in_reference  (CSV resids not in RCSB ref)
  - selections.csv, files.csv: the selection parts and the RCSB reference
    mmCIF files they are made on
  - evaluations.jsonl: the settings of the run, including the cutoff date
  - manifest.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from Bio.Align import PairwiseAligner
from Bio.PDB.Polypeptide import index_to_one, three_to_index

import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from get_RT_structures_from_cluster import PDBClusterAnalyzer  # noqa: E402

BACKBONE_ATOMS = ("N", "CA", "C", "O")
# Same as sampleworks, so a selection gets the same altloc_ids there and here.
BLANK_ALTLOC_IDS = {"", ".", " ", "?"}

SELECTION_PART = re.compile(
    r"^\s*chain\s+(\S+)\s+and\s+resi\s+(-?\d+)\s*-\s*(-?\d+)\s*$",
    re.IGNORECASE,
)


# ----------------------------- selection parsing ----------------------------


def parse_selection(
    s: str,
) -> Tuple[str, List[Tuple[str, Tuple[int, ...]]]]:
    """Parse 'chain A and resi 1-1;chain A and resi 318-320' into a chain ID
    and an ordered list of `(canonical_text, resid_tuple)` parts.

    The canonical text uses the form ``"chain X and resi LO-HI"`` so cache
    keys are stable across whitespace variations in the input CSV.
    """
    chains: Set[str] = set()
    parts: List[Tuple[str, Tuple[int, ...]]] = []
    for raw in s.split(";"):
        if not raw.strip():
            continue
        m = SELECTION_PART.match(raw)
        if not m:
            raise ValueError(f"Cannot parse selection part: {raw!r}")
        chain, lo, hi = m.group(1), int(m.group(2)), int(m.group(3))
        if hi < lo:
            raise ValueError(f"resi {lo}-{hi} has end < start in part: {raw!r}")
        chains.add(chain)
        canonical = f"chain {chain} and resi {lo}-{hi}"
        parts.append((canonical, tuple(range(lo, hi + 1))))
    if len(chains) != 1:
        raise ValueError(f"Selection spans multiple chains {chains}: {s!r}")
    return chains.pop(), parts


# ----------------------------- cluster lookup -------------------------------


def find_cluster_for_entity(
    clusters: Sequence[Set[str]], entity_id: str
) -> Optional[Set[str]]:
    for cluster in clusters:
        if entity_id in cluster:
            return cluster
    return None


# ----------------------------- structure loading ----------------------------


def _chain_polymer_atoms(struct: "struc.AtomArray", chain_id: str) -> "struc.AtomArray":
    """Restrict to ATOM records (hetero=False) on a chain, drop hydrogens."""
    mask = (struct.chain_id == chain_id) & (~struct.hetero) & (struct.element != "H")
    return struct[mask]


def _chain_sequence(chain_struct: "struc.AtomArray") -> Tuple[str, List[int]]:
    """Build one-letter sequence and resid list from a single-chain polymer AtomArray."""
    starts = struc.get_residue_starts(chain_struct)
    seq_chars = []
    resids: List[int] = []
    for i in starts:
        rname = str(chain_struct.res_name[i])
        try:
            one = index_to_one(three_to_index(rname))
        except Exception:
            one = "X"
        seq_chars.append(one)
        resids.append(int(chain_struct.res_id[i]))
    return "".join(seq_chars), resids


def _altloc_letters_per_residue(
    chain_atoms: "struc.AtomArray",
) -> Dict[int, Set[str]]:
    """Per-residue set of altloc IDs present (including shared markers)."""
    out: Dict[int, Set[str]] = {}
    starts = struc.get_residue_starts(chain_atoms, add_exclusive_stop=True)
    altlocs = chain_atoms.altloc_id
    res_ids = chain_atoms.res_id
    for s, e in zip(starts[:-1], starts[1:]):
        out[int(res_ids[s])] = {str(x) for x in altlocs[s:e]}
    return out


def load_reference(
    cif_path: str, chain_id: str
) -> Tuple[
    "struc.AtomArray",
    "struc.AtomArray",
    str,
    str,
    List[int],
    Dict[int, Set[str]],
]:
    """Returns (struct_altloc_A, struct_altloc_B, entity_id, sequence, resids,
    altloc_letters_per_resid).

    Both altloc structures contain shared atoms (altloc '.' or ' ') plus their
    respective altloc atoms. Hydrogens and HETATM ligands are dropped. The
    altloc_letters map gives the set of altloc IDs present per residue (used
    by the caller to decide whether the residue carries both A and B
    alternatives).
    """
    cif = pdbx.CIFFile.read(cif_path)
    full = pdbx.get_structure(
        cif, model=1, altloc="all", extra_fields=["label_entity_id"]
    )
    chain_atoms = _chain_polymer_atoms(full, chain_id)
    if len(chain_atoms) == 0:
        raise ValueError(f"No polymer atoms on chain {chain_id} in {cif_path}")

    entity_ids = sorted(set(str(e) for e in chain_atoms.label_entity_id))
    if len(entity_ids) > 1:
        # Pick the entity with the most atoms (the polymer).
        counts = {e: int((chain_atoms.label_entity_id == e).sum()) for e in entity_ids}
        entity_id = max(counts, key=counts.get)
    else:
        entity_id = entity_ids[0]

    # Shared atoms use '.' in RCSB mmCIF; ' ' (space) in some non-RCSB writers.
    shared = (chain_atoms.altloc_id == ".") | (chain_atoms.altloc_id == " ")
    mask_a = shared | (chain_atoms.altloc_id == "A")
    mask_b = shared | (chain_atoms.altloc_id == "B")
    struct_a = chain_atoms[mask_a]
    struct_b = chain_atoms[mask_b]

    # Sequence comes from the full chain (altloc='all'); get_residue_starts collapses
    # duplicate altloc atoms into one start per residue.
    seq, resids = _chain_sequence(chain_atoms)
    altloc_letters = _altloc_letters_per_residue(chain_atoms)
    return struct_a, struct_b, entity_id, seq, resids, altloc_letters


def load_member(
    cif_path: str,
    altloc: str = "occupancy",
) -> "struc.AtomArray":
    """Load a cluster-member structure with one altloc per residue, no H, no HETATM.

    ``altloc`` is forwarded to ``pdbx.get_structure``; valid values include
    ``"occupancy"`` (highest-occupancy altloc per residue, AF3 training-prep
    convention) and ``"first"`` (first altloc encountered).
    """
    cif = pdbx.CIFFile.read(cif_path)
    full = pdbx.get_structure(
        cif, model=1, altloc=altloc, extra_fields=["label_entity_id"]
    )
    return full[(~full.hetero) & (full.element != "H")]


def find_member_chain(
    member_polymer: "struc.AtomArray", target_entity_id: str, ref_seq: str
) -> Optional[str]:
    """Return chain_id of the member chain matching the target entity.

    Prefer label_entity_id match; fall back to best pairwise-alignment score
    against the reference sequence if no chain has the target entity (e.g. when
    entity numbering changed between the cluster file and the current mmCIF).
    """
    entity_match = member_polymer.label_entity_id == target_entity_id
    if entity_match.any():
        chain_ids = sorted(set(str(c) for c in member_polymer.chain_id[entity_match]))
        return chain_ids[0]

    aligner = PairwiseAligner()
    aligner.mode = "global"
    best_score = -float("inf")
    best_chain: Optional[str] = None
    for cid in sorted(set(str(c) for c in member_polymer.chain_id)):
        chain_struct = member_polymer[member_polymer.chain_id == cid]
        if len(chain_struct) == 0:
            continue
        seq, _ = _chain_sequence(chain_struct)
        if len(seq) < 10:
            continue
        try:
            score = float(aligner.score(ref_seq, seq))
        except Exception:
            continue
        if score > best_score:
            best_score = score
            best_chain = cid
    return best_chain


# ------------------------- residue mapping & RMSD ---------------------------


def align_residues(
    ref_seq: str,
    mob_seq: str,
    ref_resids: Sequence[int],
    mob_resids: Sequence[int],
) -> Dict[int, int]:
    """Return ref_resid -> mob_resid for non-gap aligned positions."""
    if not ref_seq or not mob_seq:
        return {}
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -1
    alignments = aligner.align(ref_seq, mob_seq)
    if not alignments:
        return {}
    aln = alignments[0]
    ref_blocks, mob_blocks = aln.aligned
    res_map: Dict[int, int] = {}
    for (rs, re_), (ms, me_) in zip(ref_blocks, mob_blocks):
        for offset in range(re_ - rs):
            res_map[ref_resids[rs + offset]] = mob_resids[ms + offset]
    return res_map


def _residue_atoms(chain_struct: "struc.AtomArray", res_id: int) -> "struc.AtomArray":
    return chain_struct[chain_struct.res_id == res_id]


def _stack_matched_atoms(
    ref_chain: "struc.AtomArray",
    mob_chain: "struc.AtomArray",
    ref_resid: int,
    mob_resid: int,
    atom_name_filter: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (ref_coords, mob_coords) matched by atom name within one residue pair.

    If atom_name_filter is None, match every atom name common to both residues
    (e.g. "all heavy atoms"). Else restrict to names in the filter (e.g. backbone).
    Returns (k, 3), (k, 3) arrays.
    """
    ref_res = _residue_atoms(ref_chain, ref_resid)
    mob_res = _residue_atoms(mob_chain, mob_resid)
    if len(ref_res) == 0 or len(mob_res) == 0:
        return np.empty((0, 3)), np.empty((0, 3))

    ref_names = list(ref_res.atom_name)
    mob_names = list(mob_res.atom_name)
    common = set(ref_names) & set(mob_names)
    if atom_name_filter is not None:
        common = common & set(atom_name_filter)
    if not common:
        return np.empty((0, 3)), np.empty((0, 3))

    ref_coords = []
    mob_coords = []
    for name in common:
        # Take the first match in each residue. After altloc stripping there
        # should be at most one atom per name; if not, [0] is a safe pick.
        ri = ref_names.index(name)
        mi = mob_names.index(name)
        ref_coords.append(ref_res.coord[ri])
        mob_coords.append(mob_res.coord[mi])
    return np.asarray(ref_coords), np.asarray(mob_coords)


def compute_rmsd_to_reference(
    ref_chain: "struc.AtomArray",
    mob_chain: "struc.AtomArray",
    res_map: Dict[int, int],
    parts: Sequence[Tuple[str, Sequence[int]]],
    min_backbone_atoms: int = 10,
    min_selected_atoms: int = 3,
) -> Dict[str, float]:
    """Kabsch-align on full-chain backbone of aligned residues, then compute
    one RMSD per selection part using the same global transform.

    Returns a dict ``{part_text: rmsd}``. Parts with fewer than
    ``min_selected_atoms`` matched atoms are absent. Returns ``{}`` if the
    backbone alignment itself can't be computed.
    """
    bb_ref: List[np.ndarray] = []
    bb_mob: List[np.ndarray] = []
    for ref_rid, mob_rid in res_map.items():
        r, m = _stack_matched_atoms(
            ref_chain, mob_chain, ref_rid, mob_rid, atom_name_filter=BACKBONE_ATOMS
        )
        if len(r) > 0:
            bb_ref.append(r)
            bb_mob.append(m)
    if not bb_ref:
        return {}
    bb_ref_arr = np.concatenate(bb_ref, axis=0)
    bb_mob_arr = np.concatenate(bb_mob, axis=0)
    if len(bb_ref_arr) < min_backbone_atoms:
        return {}

    _, transform = struc.superimpose(bb_ref_arr, bb_mob_arr)

    out: Dict[str, float] = {}
    for part_text, part_resids in parts:
        sel_ref: List[np.ndarray] = []
        sel_mob: List[np.ndarray] = []
        for rid in part_resids:
            if rid not in res_map:
                continue
            r, m = _stack_matched_atoms(ref_chain, mob_chain, rid, res_map[rid])
            if len(r) > 0:
                sel_ref.append(r)
                sel_mob.append(m)
        if not sel_ref:
            continue
        sel_ref_arr = np.concatenate(sel_ref, axis=0)
        sel_mob_arr = np.concatenate(sel_mob, axis=0)
        if len(sel_ref_arr) < min_selected_atoms:
            continue
        sel_mob_fitted = transform.apply(sel_mob_arr)
        diff = sel_ref_arr - sel_mob_fitted
        out[part_text] = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    return out


def compute_lddt_to_reference(
    ref_chain: "struc.AtomArray",
    mob_chain: "struc.AtomArray",
    res_map: Dict[int, int],
    parts: Sequence[Tuple[str, Sequence[int]]],
    inclusion_radius: float = 15.0,
    min_atoms_for_lddt: int = 4,
) -> Dict[str, float]:
    """Per-segment LDDT mirroring sampleworks' ``AllAtomLDDT.compute(selection=...)``.

    Match ``ref_chain`` (one reference altloc) and ``mob_chain`` (the
    altloc-stripped cluster member) atom-by-atom across the *whole aligned
    chain* using ``res_map`` and atom-name intersection. Call
    ``biotite.structure.lddt`` with ``aggregation='residue'``,
    ``inclusion_radius`` (default 15 Å), ``distance_bins=(0.5, 1, 2, 4) Å``,
    ``exclude_same_residue=True`` — same parameters as sampleworks
    ``_calc_lddt``. This produces one LDDT score per residue, computed
    against the residue's contacts to *other* residues in the full aligned
    chain (so single-residue selections still get a meaningful score).

    For each ``(part_text, part_resids)`` we then take ``np.mean`` over the
    per-residue scores at the segment's residues — the canonical
    sampleworks idiom from
    ``sampleworks/review/scripts/eval/lddt_evaluation_script.py`` (lines
    81–96).

    Parts whose residues are absent from the residue alignment are omitted
    from the output. Returns ``{part_text: mean_lddt}``.
    """
    ref_idx_list: List[int] = []
    mob_idx_list: List[int] = []
    for ref_rid in sorted(res_map.keys()):
        mob_rid = res_map[ref_rid]
        ref_local_idx = np.flatnonzero(ref_chain.res_id == ref_rid)
        mob_local_idx = np.flatnonzero(mob_chain.res_id == mob_rid)
        if len(ref_local_idx) == 0 or len(mob_local_idx) == 0:
            continue
        ref_names = list(ref_chain.atom_name[ref_local_idx])
        mob_names = list(mob_chain.atom_name[mob_local_idx])
        common = set(ref_names) & set(mob_names)
        if not common:
            continue
        for name in common:
            ri = ref_names.index(name)
            mi = mob_names.index(name)
            ref_idx_list.append(int(ref_local_idx[ri]))
            mob_idx_list.append(int(mob_local_idx[mi]))

    if len(ref_idx_list) < min_atoms_for_lddt:
        return {}
    ref_matched = ref_chain[np.array(ref_idx_list)]
    mob_matched = mob_chain[np.array(mob_idx_list)]

    try:
        per_res = struc.lddt(
            ref_matched,
            mob_matched,
            aggregation="residue",
            inclusion_radius=inclusion_radius,
            distance_bins=(0.5, 1.0, 2.0, 4.0),
            exclude_same_residue=True,
        )
    except Exception:
        return {}

    starts = struc.get_residue_starts(ref_matched)
    unique_rids = ref_matched.res_id[starts]
    rid_to_score: Dict[int, float] = {}
    for rid, score in zip(unique_rids, per_res):
        s = float(score)
        if np.isfinite(s):
            rid_to_score[int(rid)] = s

    out: Dict[str, float] = {}
    for part_text, part_resids in parts:
        seg_scores = [rid_to_score[r] for r in part_resids if r in rid_to_score]
        if not seg_scores:
            continue
        out[part_text] = float(np.mean(seg_scores))
    return out


# --------------------------- per-protein orchestration ----------------------


def evaluate_protein(
    protein_id: str,
    selection_str: str,
    clusters: Sequence[Set[str]],
    analyzer: PDBClusterAnalyzer,
    metric: str,
    threshold: Optional[float],
    max_workers: Optional[int],
    lddt_inclusion_radius: float = 15.0,
    member_altloc: str = "occupancy",
    verbose: bool = False,
) -> Tuple[
    List[Tuple[str, Tuple[int, ...]]],
    Dict[str, Dict[str, object]],
]:
    """Returns ``(parts, part_stats)``.

    ``parts`` is the parsed selection in input order: list of
    ``(canonical_text, resids)``. ``part_stats`` maps each part_text to
    ``{status, reason}``, plus ``altloc_ids`` when the reference was read
    and ``{n_assigned_A, n_assigned_B, n_evaluated, n_missing}`` when the
    status is ``success``. A part whose residues lack altloc A or B
    coverage in the reference (so a strict A-vs-B comparison isn't
    meaningful) has the status ``undefined``.

    Each evaluable cluster member is assigned to whichever altloc has the
    better per-segment score (higher LDDT or lower RMSD). When ``threshold``
    is set, members whose winning score doesn't meet the gate (LDDT >=
    threshold; RMSD <= threshold) increment ``n_evaluated`` only. Ties go
    to A by convention.

    Failures (download / parse / no cluster) return a ``skipped`` or
    ``error`` status for every part so the caller can still emit one row per
    part. Diagnostic detail goes to stdout under ``--verbose``.
    """
    if metric not in ("lddt", "rmsd"):
        raise ValueError(f"unknown metric: {metric!r}")

    chain_id, parts = parse_selection(selection_str)

    def _all_parts(status: str, reason: str) -> Dict[str, Dict[str, object]]:
        return {pt: {"status": status, "reason": reason} for pt, _ in parts}

    ref_path = analyzer._download_mmcif_cached(protein_id)
    if ref_path is None:
        print(f"  [{protein_id}] reference mmCIF download failed", file=sys.stderr)
        return (parts, _all_parts("skipped", "reference mmCIF download failed"))

    try:
        ref_a, ref_b, entity_id, ref_seq, ref_resids, altloc_letters = (
            load_reference(ref_path, chain_id)
        )
    except Exception as e:
        print(f"  [{protein_id}] reference parse failed: {e}", file=sys.stderr)
        return (parts, _all_parts("error", f"reference parse failed: {e}"))

    # Per-part missing-residue counts and present-residue subsets for compute.
    ref_resid_set = set(ref_resids)
    part_missing_count: Dict[str, int] = {}
    parts_for_compute: List[Tuple[str, Tuple[int, ...]]] = []
    part_stats: Dict[str, Dict[str, object]] = {}
    for part_text, part_resids in parts:
        present = tuple(r for r in part_resids if r in ref_resid_set)
        part_missing_count[part_text] = len(part_resids) - len(present)
        letters_in_part = set().union(*(altloc_letters.get(r, set()) for r in present))
        part_stats[part_text] = {
            "status": "success",
            "reason": None,
            "altloc_ids": sorted(letters_in_part - BLANK_ALTLOC_IDS),
            "n_assigned_A": 0,
            "n_assigned_B": 0,
            "n_evaluated": 0,
            "n_missing": part_missing_count[part_text],
        }
        if not present:
            part_stats[part_text].update(
                status="undefined",
                reason="no selected residue is present in the reference",
            )
            continue
        if verbose and part_missing_count[part_text]:
            missing = [r for r in part_resids if r not in ref_resid_set]
            print(
                f"  [{protein_id}] {part_text}: "
                f"{part_missing_count[part_text]} resid(s) missing in reference: "
                f"{missing}"
            )
        # Strict A/B check: every present residue must carry both an
        # A-side atom (shared or altloc 'A') and a B-side atom (shared or
        # altloc 'B'). If any residue fails, drop the part with a warning.
        bad: List[Tuple[int, Set[str]]] = []
        for rid in present:
            letters = altloc_letters.get(rid, set())
            has_a = bool(letters & {".", " ", "A"})
            has_b = bool(letters & {".", " ", "B"})
            if not (has_a and has_b):
                bad.append((rid, letters))
        if bad:
            details = ", ".join(
                f"{rid}({','.join(sorted(letters)) or '-'})" for rid, letters in bad
            )
            print(
                f"  [{protein_id}] {part_text}: dropped — residue(s) "
                f"{details} lack altloc A or B coverage",
                file=sys.stderr,
            )
            part_stats[part_text].update(
                status="undefined",
                reason=f"residue(s) {details} lack altloc A or B coverage",
            )
            continue
        parts_for_compute.append((part_text, present))

    cluster_key = f"{protein_id}_{entity_id}"
    cluster = find_cluster_for_entity(clusters, cluster_key)
    if cluster is None:
        print(
            f"  [{protein_id}] no cluster contains entity {cluster_key}",
            file=sys.stderr,
        )
        for part_text, _ in parts_for_compute:
            part_stats[part_text].update(
                status="skipped",
                reason=f"no cluster contains entity {cluster_key}",
            )
        return (parts, part_stats)

    if verbose:
        print(f"  [{protein_id}] cluster {cluster_key} has {len(cluster)} entities")

    # Filter by deposit_date <= cutoff via existing analyzer (also applies the
    # baseline X-ray + has_released filters and drops non-PDB tokens).
    filtered_entities = analyzer.filter(cluster)
    if verbose:
        print(
            f"  [{protein_id}] {len(filtered_entities)} entities pass "
            f"deposit_date <= {analyzer.cutoff_date}"
        )

    counter_lock = threading.Lock()

    def process_member(
        entity: str,
    ) -> Optional[Tuple[Dict[str, float], Dict[str, float]]]:
        try:
            member_pdb_id, member_entity = entity.split("_", 1)
        except ValueError:
            return None
        cif = analyzer._download_mmcif_cached(member_pdb_id)
        if cif is None:
            return None
        try:
            member_polymer = load_member(cif, altloc=member_altloc)
        except Exception:
            return None
        chain = find_member_chain(member_polymer, member_entity, ref_seq)
        if chain is None:
            return None
        member_chain = member_polymer[member_polymer.chain_id == chain]
        if len(member_chain) == 0:
            return None
        try:
            mob_seq, mob_resids = _chain_sequence(member_chain)
        except Exception:
            return None
        res_map = align_residues(ref_seq, mob_seq, ref_resids, mob_resids)
        if not res_map:
            return None
        try:
            if metric == "lddt":
                score_a_dict = compute_lddt_to_reference(
                    ref_a, member_chain, res_map, parts_for_compute,
                    inclusion_radius=lddt_inclusion_radius,
                )
                score_b_dict = compute_lddt_to_reference(
                    ref_b, member_chain, res_map, parts_for_compute,
                    inclusion_radius=lddt_inclusion_radius,
                )
            else:
                score_a_dict = compute_rmsd_to_reference(
                    ref_a, member_chain, res_map, parts_for_compute
                )
                score_b_dict = compute_rmsd_to_reference(
                    ref_b, member_chain, res_map, parts_for_compute
                )
        except Exception:
            return None
        if not score_a_dict and not score_b_dict:
            return None
        return score_a_dict, score_b_dict

    def _winner_is_a(sa: float, sb: float) -> bool:
        # higher LDDT wins / lower RMSD wins; ties go to A
        return sa >= sb if metric == "lddt" else sa <= sb

    def _passes_gate(score: float) -> bool:
        if threshold is None:
            return True
        return score >= threshold if metric == "lddt" else score <= threshold

    workers = max_workers or min(16, max(4, (os.cpu_count() or 4) * 2))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(process_member, e): e for e in filtered_entities}
        for fut in as_completed(futures):
            res = fut.result()
            if res is None:
                continue
            score_a_dict, score_b_dict = res
            with counter_lock:
                for part_text, _ in parts_for_compute:
                    sa = score_a_dict.get(part_text)
                    sb = score_b_dict.get(part_text)
                    if sa is None or sb is None:
                        continue
                    s = part_stats[part_text]
                    s["n_evaluated"] += 1
                    winner_is_a = _winner_is_a(sa, sb)
                    winner_score = sa if winner_is_a else sb
                    if not _passes_gate(winner_score):
                        continue
                    if winner_is_a:
                        s["n_assigned_A"] += 1
                    else:
                        s["n_assigned_B"] += 1
            if verbose:
                ent = futures[fut]
                mean_a = (
                    sum(score_a_dict.values()) / len(score_a_dict)
                    if score_a_dict
                    else float("nan")
                )
                mean_b = (
                    sum(score_b_dict.values()) / len(score_b_dict)
                    if score_b_dict
                    else float("nan")
                )
                print(
                    f"    [{protein_id}] {ent}: {metric}_A_mean={mean_a:.3f}  "
                    f"{metric}_B_mean={mean_b:.3f}  "
                    f"parts_evaluated={len(score_a_dict)}"
                )

    if verbose:
        gate_desc = (
            ""
            if threshold is None
            else f" (gate: {metric} {'>=' if metric == 'lddt' else '<='} {threshold})"
        )
        for part_text, _ in parts_for_compute:
            s = part_stats[part_text]
            print(
                f"  [{protein_id}] {part_text} {metric} argmax{gate_desc}: "
                f"A={s['n_assigned_A']}/{s['n_evaluated']}  "
                f"B={s['n_assigned_B']}/{s['n_evaluated']}"
            )

    return (parts, part_stats)


# ------------------------------ export writing ------------------------------
#
# The export follows the sampleworks evaluation data contract (RFC 0001,
# scripts/eval/DATA_CONTRACT.md). sampleworks is not a dependency of this repo,
# so the few lines of its writer that this script needs are repeated here. The
# IDs are hashed as in sampleworks.utils.tracking, so the same selection of the
# same file gets the same selection_id in a sampleworks export.

CONTRACT_VERSION = 1
JOB = "count_cluster_within_rmsd"
JOB_VERSION = 1
METRIC_VALUES = {
    "n_assigned": "JSON dictionary",
    "n_cluster_evaluated": "int64",
    "n_unassigned": "int64",
    "n_selected_resids_missing_in_reference": "int64",
}
CSV_COLUMNS = {
    "training_cluster": [
        "evaluation_id",
        "selection_id",
        "status",
        "reason",
        *METRIC_VALUES,
    ],
    "selections": [
        "selection_id",
        "file_id",
        "selection_text",
        "numbering",
        "altloc_ids",
    ],
    "files": ["file_id", "path"],
}
# Rows with these statuses are kept when an export is resumed; the others
# (error, skipped) may come from a failed download, so they are computed again.
FINAL_STATUSES = ("success", "undefined")


def hash_id(*described: object) -> str:
    """Row ID: the MD5 of the JSON text of the things that the row describes."""
    return hashlib.md5(json.dumps(described, sort_keys=True).encode()).hexdigest()


def file_md5(path: str) -> str:
    """MD5 of a file's bytes, which is the file's ``file_id``."""
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "md5").hexdigest()


def atomworks_selection(chain_id: str, resids: Sequence[int]) -> str:
    """One selection part in the atomworks syntax, as sampleworks'
    ``translate_selection`` writes it."""
    return f"chain_id == '{chain_id}' and res_id >= {resids[0]} and res_id <= {resids[-1]}"


def _csv_cell(value: object) -> str:
    """A missing value is an empty cell, and a list or dictionary is JSON text."""
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _replace_file(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    os.replace(tmp, path)


def read_export_csv(export_dir: str, table: str) -> List[Dict[str, str]]:
    with open(os.path.join(export_dir, f"{table}.csv"), encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_export(
    export_dir: str,
    settings: Dict[str, object],
    tables: Dict[str, Sequence[Dict[str, object]]],
) -> None:
    """Write the ``training_cluster``, ``selections`` and ``files`` tables given
    in ``tables``, the ``evaluations`` row of ``settings`` and ``manifest.json``."""
    os.makedirs(export_dir, exist_ok=True)
    for name, columns in CSV_COLUMNS.items():
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows([_csv_cell(row.get(c)) for c in columns] for row in tables[name])
        _replace_file(os.path.join(export_dir, f"{name}.csv"), buf.getvalue())
    evaluation = {
        "evaluation_id": hash_id(JOB, JOB_VERSION, settings),
        "job": JOB,
        "version": JOB_VERSION,
        "settings": settings,
    }
    _replace_file(
        os.path.join(export_dir, "evaluations.jsonl"),
        json.dumps(evaluation, sort_keys=True) + "\n",
    )
    here = os.path.dirname(os.path.abspath(__file__))
    sources = ["count_cluster_within_rmsd.py", "get_RT_structures_from_cluster.py"]
    manifest = {
        "contract_version": CONTRACT_VERSION,
        "written_by": {
            "job": JOB,
            "version": JOB_VERSION,
            "source_md5": hash_id(
                [[name, file_md5(os.path.join(here, name))] for name in sources]
            ),
        },
        "tables": ["files", "selections", "evaluations", "training_cluster"],
        "metrics": {
            "training_cluster": {
                "version": 1,
                "ids": ["evaluation_id", "selection_id"],
                "values": METRIC_VALUES,
            }
        },
    }
    _replace_file(
        os.path.join(export_dir, "manifest.json"), json.dumps(manifest, indent=2) + "\n"
    )


# ----------------------------------- CLI ------------------------------------


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input-csv", required=True)
    p.add_argument(
        "--output-dir",
        required=True,
        help="export folder to write; an export already there is resumed",
    )
    p.add_argument(
        "--cutoff-date",
        required=True,
        help="ISO date YYYY-MM-DD; cluster members deposited after this are excluded",
    )
    p.add_argument(
        "--seq-identity",
        type=int,
        default=40,
        help="RCSB sequence-identity cluster threshold percent (default: 40)",
    )
    p.add_argument(
        "--metric",
        choices=("lddt", "rmsd"),
        default="lddt",
        help="per-segment scoring metric for altloc-A vs altloc-B argmax "
        "assignment (default: lddt)",
    )
    p.add_argument(
        "--threshold",
        "--rmsd-threshold",
        type=float,
        default=None,
        dest="threshold",
        help="optional gate on the winning side's score; for --metric lddt "
        "requires winner >= threshold, for --metric rmsd requires winner "
        "<= threshold. Without a threshold every evaluable member is "
        "argmax-assigned. --rmsd-threshold is accepted as a deprecated alias.",
    )
    p.add_argument(
        "--lddt-inclusion-radius",
        type=float,
        default=15.0,
        help="LDDT inclusion radius in angstroms (only used with "
        "--metric lddt; default: 15.0). Distance bins are fixed at "
        "(0.5, 1, 2, 4) Å to match sampleworks.",
    )
    p.add_argument(
        "--member-altloc",
        choices=("occupancy", "first"),
        default="occupancy",
        help="how to pick a single altloc per residue when loading cluster "
        "members (default: occupancy = highest-occupancy altloc, AF3 "
        "training-prep convention; alternative: first = first altloc "
        "encountered).",
    )
    p.add_argument("--max-workers", type=int, default=None)
    p.add_argument(
        "--max-rate",
        type=float,
        default=None,
        help="RCSB requests per second (across all threads)",
    )
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args()

    analyzer = PDBClusterAnalyzer(
        target_cluster=0,
        cutoff_date=args.cutoff_date,
        temperature=None,
        resolution=None,
        seq_identity=args.seq_identity / 100.0
        if args.seq_identity > 1
        else args.seq_identity,
        max_workers=args.max_workers,
        max_rate=args.max_rate,
    )

    cluster_cache = os.path.join(
        analyzer.cache_dir, f"clusters-by-entity-{args.seq_identity}.txt"
    )
    print(f"Fetching {args.seq_identity}% cluster file (cache: {cluster_cache}) ...")
    t0 = time.time()
    clusters = analyzer.fetch_clusters(keep_entity_id=True, cache_path=cluster_cache)
    print(f"  {len(clusters)} clusters loaded in {time.time() - t0:.1f}s")

    with open(args.input_csv, "r", encoding="utf-8") as fin:
        rows = list(csv.DictReader(fin))

    settings: Dict[str, object] = {
        "metric": args.metric,
        "member_altloc": args.member_altloc,
        "seq_identity": args.seq_identity,
        "cutoff_date": args.cutoff_date,
        "lddt_inclusion_radius": args.lddt_inclusion_radius,
    }
    # The contract leaves an unused setting out instead of writing null.
    if args.threshold is not None:
        settings["threshold"] = args.threshold
    evaluation_id = hash_id(JOB, JOB_VERSION, settings)

    # Treat --output-dir as a cache, keyed by selection_id. The settings and
    # the cutoff are in evaluation_id, so an export of another run is refused.
    metric_rows: List[Dict[str, object]] = []
    selections: Dict[str, Dict[str, object]] = {}
    files: Dict[str, Dict[str, object]] = {}
    if os.path.exists(os.path.join(args.output_dir, "training_cluster.csv")):
        cached_rows = read_export_csv(args.output_dir, "training_cluster")
        if any(r["evaluation_id"] != evaluation_id for r in cached_rows):
            sys.exit(
                f"The export in {args.output_dir} was written with other "
                "settings or by another version of this script. Use another "
                "--output-dir, or move it aside, then re-run."
            )
        metric_rows = [r for r in cached_rows if r["status"] in FINAL_STATUSES]
        selections = {
            r["selection_id"]: r for r in read_export_csv(args.output_dir, "selections")
        }
        files = {r["file_id"]: r for r in read_export_csv(args.output_dir, "files")}
        print(
            f"Resuming from {args.output_dir} with {len(metric_rows)} cached row(s)."
        )
    done = {r["selection_id"] for r in metric_rows}

    def write_out():
        write_export(
            args.output_dir,
            settings,
            {
                "training_cluster": metric_rows,
                "selections": list(selections.values()),
                "files": list(files.values()),
            },
        )

    for i, row in enumerate(rows, 1):
        protein_id = row.get("protein", "").strip()
        selection = row.get("selection", "").strip()
        if not protein_id or not selection:
            continue

        try:
            chain_id, parts = parse_selection(selection)
        except ValueError as e:
            print(f"  [{protein_id}] selection parse failed: {e}", file=sys.stderr)
            metric_rows.append(
                {
                    "evaluation_id": evaluation_id,
                    "status": "error",
                    "reason": f"{protein_id}: selection parse failed: {e}",
                }
            )
            write_out()
            continue

        # selection_id needs only the bytes of the reference, so a cache hit
        # is known before the per-protein compute.
        ref_path = analyzer._download_mmcif_cached(protein_id)
        file_id = file_md5(ref_path) if ref_path else None
        selection_ids = {
            part_text: hash_id(file_id, atomworks_selection(chain_id, resids))
            for part_text, resids in parts
            if file_id
        }
        todo = [pt for pt, _ in parts if selection_ids.get(pt) not in done]

        if not todo:
            print(
                f"\n=== [{i}/{len(rows)}] {protein_id} === all "
                f"{len(parts)} part(s) cached, skipping"
            )
            continue

        print(
            f"\n=== [{i}/{len(rows)}] {protein_id} === "
            f"{len(parts) - len(todo)} part(s) cached, "
            f"{len(todo)} to compute"
        )

        try:
            _, part_stats = evaluate_protein(
                protein_id,
                selection,
                clusters,
                analyzer,
                args.metric,
                args.threshold,
                args.max_workers,
                lddt_inclusion_radius=args.lddt_inclusion_radius,
                member_altloc=args.member_altloc,
                verbose=args.verbose,
            )
        except Exception as e:
            print(f"  [{protein_id}] unhandled error: {e}", file=sys.stderr)
            part_stats = {
                pt: {"status": "error", "reason": f"unhandled error: {e}"}
                for pt, _ in parts
            }

        for part_text, resids in parts:
            selection_id = selection_ids.get(part_text)
            if selection_id in done:
                continue  # leave the cached row untouched
            stats = part_stats[part_text]
            new_row = {
                "evaluation_id": evaluation_id,
                "status": stats["status"],
                "reason": stats["reason"],
            }
            if "altloc_ids" in stats:
                # The reference was read, so the selection can be described.
                new_row["selection_id"] = selection_id
                selections[selection_id] = {
                    "selection_id": selection_id,
                    "file_id": file_id,
                    "selection_text": atomworks_selection(chain_id, resids),
                    "numbering": "author",
                    "altloc_ids": stats["altloc_ids"],
                }
                files[file_id] = {"file_id": file_id, "path": ref_path}
                done.add(selection_id)
            else:
                # No selections row says what this row is about, so the reason does.
                new_row["reason"] = f"{protein_id} {part_text}: {stats['reason']}"
            if stats["status"] == "success":
                n_assigned = {"A": stats["n_assigned_A"], "B": stats["n_assigned_B"]}
                new_row.update(
                    {
                        "n_assigned": n_assigned,
                        "n_cluster_evaluated": stats["n_evaluated"],
                        "n_unassigned": stats["n_evaluated"]
                        - sum(n_assigned.values()),
                        "n_selected_resids_missing_in_reference": stats["n_missing"],
                    }
                )
            metric_rows.append(new_row)

        write_out()


if __name__ == "__main__":
    main()

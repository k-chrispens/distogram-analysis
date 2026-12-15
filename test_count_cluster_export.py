"""Check the export that count_cluster_within_rmsd.py writes.

Run with ``pixi run python test_count_cluster_export.py``.
"""

import csv
import hashlib
import json
import os
import tempfile

from count_cluster_within_rmsd import (
    CSV_COLUMNS,
    atomworks_selection,
    hash_id,
    read_export_csv,
    write_export,
)


def manifest_tables(export_dir):
    with open(os.path.join(export_dir, "manifest.json")) as fh:
        return sorted(json.load(fh)["tables"])


def test_export_follows_the_contract():
    settings = {"metric": "lddt", "cutoff_date": "2021-09-30"}
    selection_text = atomworks_selection("A", (318, 319, 320))
    # the text that sampleworks' translate_selection gives "chain A and resi 318-320"
    assert selection_text == "chain_id == 'A' and res_id >= 318 and res_id <= 320"
    selection_id = hash_id("f1", selection_text)
    # the ID that sampleworks' hash_id gives [file_id, selection_text]
    assert selection_id == hashlib.md5(json.dumps(["f1", selection_text]).encode()).hexdigest()
    evaluation_id = hash_id("count_cluster_within_rmsd", 1, settings)
    tables = {
        "training_cluster": [
            {
                "evaluation_id": evaluation_id,
                "selection_id": selection_id,
                "status": "success",
                "reason": None,
                "n_assigned": {"B": 3, "A": 12},
                "n_cluster_evaluated": 16,
                "n_unassigned": 1,
                "n_selected_resids_missing_in_reference": 0,
            },
            {
                "evaluation_id": evaluation_id,
                "status": "skipped",
                "reason": "1ABC chain A and resi 1-1: reference mmCIF download failed",
            },
        ],
        "selections": [
            {
                "selection_id": selection_id,
                "file_id": "f1",
                "selection_text": selection_text,
                "numbering": "author",
                "altloc_ids": ["A", "B"],
            }
        ],
        "files": [{"file_id": "f1", "path": "cache/1VME.cif"}],
    }
    with tempfile.TemporaryDirectory() as export_dir:
        write_export(export_dir, settings, tables)

        assert sorted(os.listdir(export_dir)) == [
            "evaluations.jsonl",
            "files.csv",
            "manifest.json",
            "selections.csv",
            "training_cluster.csv",
        ]
        assert manifest_tables(export_dir) == sorted(
            name.split(".")[0] for name in os.listdir(export_dir) if name != "manifest.json"
        )
        for table, columns in CSV_COLUMNS.items():
            with open(os.path.join(export_dir, f"{table}.csv"), newline="") as fh:
                assert next(csv.reader(fh)) == columns
        success, skipped = read_export_csv(export_dir, "training_cluster")
        assert json.loads(success["n_assigned"]) == {"A": 12, "B": 3}
        assert success["reason"] == ""
        # a row that did not succeed has no values, and no ID of what could not be described
        assert all(skipped[c] == "" for c in CSV_COLUMNS["training_cluster"][4:])
        assert skipped["selection_id"] == ""
        (selection,) = read_export_csv(export_dir, "selections")
        assert json.loads(selection["altloc_ids"]) == ["A", "B"]
        with open(os.path.join(export_dir, "evaluations.jsonl")) as fh:
            (evaluation,) = [json.loads(line) for line in fh]
        assert evaluation == {
            "evaluation_id": evaluation_id,
            "job": "count_cluster_within_rmsd",
            "version": 1,
            "settings": settings,
        }
        with open(os.path.join(export_dir, "manifest.json")) as fh:
            manifest = json.load(fh)
        assert manifest["contract_version"] == 1
        assert manifest["metrics"]["training_cluster"]["ids"] == ["evaluation_id", "selection_id"]

        # a resumed run rewrites the rows it read back without changing them
        with open(os.path.join(export_dir, "training_cluster.csv")) as fh:
            before = fh.read()
        tables = {name: read_export_csv(export_dir, name) for name in tables}
        write_export(export_dir, settings, tables)
        with open(os.path.join(export_dir, "training_cluster.csv")) as fh:
            assert fh.read() == before


if __name__ == "__main__":
    test_export_follows_the_contract()
    print("ok")

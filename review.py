"""Offline artifact checks. Run without -O. No checkpoints, network or inference."""
import csv
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "spec"


def read(path):
    return json.loads(path.read_bytes())


def verify():
    manifest = read(ROOT / "release-manifest.json")
    for item in manifest["files"]:
        path = ROOT / item["path"]
        assert path.resolve().is_relative_to(ROOT) and path.is_file(), path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], path
        if path.suffix == ".py":
            compile(path.read_bytes(), item["path"], "exec")
    for path in (SPEC / "prompts").glob("*.json"):
        if path.stem == "examples":
            continue
        for record in read(path):
            lines = (SPEC / record["file"]).read_text(encoding="utf8").splitlines()
            actual = "\n".join(lines[record["line"] - 1:]).lstrip()
            assert actual.startswith(record["template_source"].strip()), record["file"]
    print(manifest["artifact_version"], "verified", len(manifest["files"]), "files and prompt extracts", flush=True)


def matrix_check(number, root):
    import numpy as np
    folder = SPEC / f"SUP0{number}"
    sys.path.insert(0, str(folder))
    if number == 7:
        rows = read(folder / "formal-matrix.json")
        test = [r for r in rows if r["phase"] == "formal"]
        dev = [r for r in rows if r["phase"] == "validation"]
        assert len(test) == 1000 and len(dev) == 26
        assert len({r["sample_id"] for r in dev}) == 13
        with (folder / "selection.csv").open(encoding="utf8") as f:
            ids = {r["sample_id"] for r in csv.DictReader(f)}
        assert len(ids) == 250 and not ids.intersection(r["sample_id"] for r in dev)
        actual = {(r["sample_id"], r["within_block"]): r["method"] for r in test}
        for sid in ids:
            key = ("S2.0|R02-SUP-07|" + sid).encode()
            seed = int.from_bytes(hashlib.sha256(key).digest(), "big")
            order = np.random.Generator(np.random.PCG64(seed)).permutation(4)
            assert [actual[sid, i] for i in range(4)] == ["AEPS"[j] for j in order]
    else:
        # Each driver consumes this binding at import. Isolate same-name modules.
        sys.argv = [sys.argv[0], "--resource-root", str(root)]
        driver = importlib.import_module(f"sup0{number}")
        if number in (2, 3):
            assert driver.ordered_matrix(driver.sample_ids()) == read(folder / "formal-matrix.json")
        else:
            for split, phase in [("dev", "validation"), ("test", "formal")]:
                assert driver.matrix(split) == read(folder / (phase + "-matrix.json"))
            with (folder / "selection.csv").open(encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            assert sorted(r["sample_id"] for r in rows) == sorted(driver.ids("test"))
            for row in rows:
                sample, path = driver.b.load_sample(row["sample_id"]) if number == 4 else driver.load_sample(row["sample_id"])
                assert sample["content_sha256"] == row["content_sha256"]
                # The original file digest uses Linux LF line endings.
                assert hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == row["sha256"]
            for name in ("I0", "I1"):
                assert driver.b.tools(name).encode() == (SPEC / "prompts" / (name + ".txt")).read_bytes()
            if number in (5, 6):
                cfg = driver.factor_config(read(root / "code/configs/design-D1.1.json"))
                assert cfg == read(folder / "settings.json")
                driver.policy_audit(cfg)
    print(folder.name, "matrix verified")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    if len(sys.argv) == 4 and sys.argv[1] == "--matrix":
        matrix_check(int(sys.argv[2]), Path(sys.argv[3]).resolve())
    elif len(sys.argv) <= 2:
        verify()
        if len(sys.argv) == 2:
            for n in range(2, 8):
                subprocess.run([sys.executable, "-B", __file__, "--matrix", str(n), sys.argv[1]], check=True)
    else:
        raise SystemExit("Usage: python -B review.py [shared_resource_root]")

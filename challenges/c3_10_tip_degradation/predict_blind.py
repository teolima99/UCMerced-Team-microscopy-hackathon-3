"""Called by predict_blind.sh from inside the blind-test package: every scan of the manifest through the detector, then a check of the CSV.

Reading, streaming and the columns of the CSV are the organisers' own (code/evaluation/blind_submit.py of the package). Added here: a scan that
cannot be read does not stop the others. It gets NO row and no guessed value, it is named on the screen and in OUT.failed.txt, and the exit code is 3.
After each scan heights.py looks at the heights already read. If a scan seems to be in another unit, inverted or mirrored, no CSV is written and the exit
code is 5 (CHECK=0 in front of predict_blind.sh switches this off). The check never changes a prediction."""
import argparse, csv, json, os, sys, traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.getcwd(), "code")]
import heights  # noqa: E402
from evaluation import blind_submit  # noqa: E402  (the package's)


def find_manifest(folder):
    """The given folder; if it does not exist, the only manifest of the package that is not the practice train or val one."""
    if (Path(folder) / "manifest.json").is_file():
        return Path(folder)
    found = [p.parent for p in sorted(Path(".").glob("**/manifest.json")) if ".afm-runtime" not in p.parts and p.parent.name not in ("train", "val")]
    if len(found) != 1:
        sys.exit(f"No manifest.json in {folder}; other candidates in the package: {[str(p) for p in found] or 'none'}. Give the folder as third argument.")
    print(f"NOTE: {folder} does not exist, using {found[0]}", flush=True)
    return found[0]


def one(job):
    entry, folder, tau = job
    used = []
    def keep(info):                        # the detector keeps the lines it has read; heights.py looks at them when the scan is over
        used.append(TipDetector(info)); return used[-1]
    try:
        from detector import TipDetector
        row = blind_submit.run_blind_scan(keep, Path(folder) / entry["file"], entry, tau)
    except Exception as e:
        where = traceback.extract_tb(e.__traceback__)[-1]
        return None, f"{type(e).__name__}: {e} ({os.path.basename(where.filename)}, line {where.lineno})", []
    try:
        return row, None, heights.problems(used[0].trace, used[0].retrace)
    except Exception as e:                 # a fault of the check must not cost the prediction
        print(f"WARNING {entry['scan_id']}: height check not possible: {e!r}", flush=True)
        return row, None, []


def name(entry, k):
    return str(entry.get("scan_id", f"manifest entry {k}")) if isinstance(entry, dict) else f"manifest entry {k}"


def unusual(e):
    """Things the network was not trained for: the prediction is made, and the scan is named."""
    w = []
    if (e.get("n_lines"), e.get("n_columns")) != (1024, 1024): w.append(f"size {e.get('n_lines')} x {e.get('n_columns')}, trained on 1024 x 1024")
    if e.get("pixel_size_nm") not in (1.0, 5.0): w.append(f"pixel {e.get('pixel_size_nm')} nm, trained on 1 and 5")
    if e.get("nominal_R0_nm", 2.0) != 2.0: w.append(f"new tip radius {e['nominal_R0_nm']} nm, trained on 2")
    if e.get("scan_angle_deg", 0) != 0: w.append(f"scan angle {e['scan_angle_deg']}, trained on 0")
    return "; ".join(w)


def check(path, entries, failed, tau):
    """Problems of the written file against the manifest and the rules of blind_submit.py."""
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f); rows, bad = list(r), []
        if r.fieldnames != blind_submit.CSV_COLUMNS: bad.append(f"columns {r.fieldnames}")
    want = [e for k, e in enumerate(entries) if k not in failed]
    if [q["scan_id"] for q in rows] != [e["scan_id"] for e in want]: bad.append("scans differ from the manifest or are in another order")
    if len({q["scan_id"] for q in rows}) != len(rows): bad.append("a scan appears twice")
    for q, e in zip(rows, want):
        try:
            p = [float(q[f"p_class_{c}"]) for c in range(5)]; peak, on, c, d = float(q["p_deg_max"]), int(q["onset_line"]), int(q["predicted_class"]), int(q["degraded"])
            ok = (q["sha256"] == e["sha256"] and q["file"] == e["file"] and abs(sum(p) - 1) < 1e-5 and min(p) >= 0 and 0 <= peak <= 1
                  and ((d == 1 and 0 <= on < e["n_lines"] and c == 1 + p[1:].index(max(p[1:])) and peak >= tau - 1e-6) or (d == 0 and on == -1 and c == 0 and peak <= tau + 1e-6)))
        except (ValueError, TypeError, KeyError) as x:
            ok = False; bad.append(repr(x))
        if not ok: bad.append(f"{q['scan_id']}: inconsistent row")
    return bad


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--scans"); a.add_argument("--out"); a.add_argument("--tau", type=float)
    a.add_argument("--limit", type=int, default=0); a.add_argument("--workers", type=int, default=1)
    a.add_argument("--check", type=int, default=1); a = a.parse_args()
    folder = find_manifest(a.scans); out, log = Path(a.out), Path(a.out + ".failed.txt")
    entries = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        sys.exit("manifest.json is not a list of scans")
    listed = {e.get("file") for e in entries if isinstance(e, dict)}
    entries = entries[:a.limit] if a.limit > 0 else entries
    from detector import nets
    print(f"{len(entries)} scans from {folder}, {len(nets())} network, threshold {a.tau!r}, {a.workers} processes", flush=True)     # stops here if the weights are missing
    for f in sorted(p.name for p in folder.glob("*.afmr") if p.name not in listed):
        print(f"WARNING {f}: in the folder but not in the manifest, not used")
    rows, failed, strange = [], {}, []
    with ProcessPoolExecutor(a.workers) as pool:
        for k, (row, error, odd) in enumerate(pool.map(one, [(e, str(folder), a.tau) for e in entries])):
            n = name(entries[k], k)
            if error:
                failed[k] = f"{n}: {error}"; print("FAILED", failed[k], flush=True); continue
            rows.append(row)
            print(f"{n}: " + (f"damage, class {row['predicted_class']}, from line {row['onset_line']}" if row["degraded"] else "clean"), flush=True)
            if unusual(entries[k]): print(f"WARNING {n}: {unusual(entries[k])}", flush=True)
            if odd: strange.append(n); print(f"WARNING {n}: {'; '.join(odd)}", flush=True)
    if strange and a.check:
        print(f"\nSTOPPED: the heights of {len(strange)} of {len(entries)} scans look wrong (WARNING lines above), so {out} was not written.\n"
              "Look at these scans. If they are right, run the same command again with CHECK=0 in front.")
        sys.exit(5)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=blind_submit.CSV_COLUMNS); w.writeheader(); w.writerows(rows)
    bad = check(out, entries, failed, a.tau)
    print(f"\n{len(rows)} of {len(entries)} scans predicted, {sum(r['degraded'] for r in rows)} with damage -> {out}")
    print("Format check: " + ("passed" if not bad else "FAILED: " + " | ".join(bad)))
    if failed:
        log.write_text("\n".join(failed.values()) + "\n", encoding="utf-8")
        print(f"INCOMPLETE: {len(failed)} scans have no row, see {log}")
    elif log.exists():
        log.unlink()
    sys.exit(4 if bad else 3 if failed else 0)

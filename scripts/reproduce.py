#!/usr/bin/env python3
"""Verify the publication artifact; do not download or run model weights."""
import json
from pathlib import Path
import random
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
def read(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))

def verify_cpu():
    paired = read("cpu_pairs.json")
    assert set(paired) == {"small", "qwen"}
    expected = {"small": (24.07496,14.48228,9), "qwen": (49.45811,27.94885,10)}
    for key, block in paired.items():
        rows = block["documents"]
        assert len(rows)==len({r["doc"] for r in rows})==6
        assert all(103<=r["prefix_tokens"]<=130 for r in rows)
        assert all(len(r["token_equal_vs_independent"])==3 and all(r["token_equal_vs_independent"]) for r in rows)
        assert all(len(r["token_equal_vs_batched"])==3 and all(r["token_equal_vs_batched"]) for r in rows)
        assert all(set(r["modes"])=={"1","2","4"} for r in rows)
        assert all(r["modes"][baseline]["wall_s"]>r["modes"]["2"]["wall_s"] for r in rows for baseline in ("1","4"))
        def total(field,mode,ds=rows):
            return sum(r["modes"][mode][field] for r in ds)
        def ratio(ds,b):
            return total("wall_s",b,ds)/total("wall_s","2",ds)
        base, shared, em=expected[key]
        assert abs(total("wall_s","4")-base)<1e-8 and abs(total("wall_s","2")-shared)<1e-8
        assert block["exact_match"]==em
        rng=random.Random(20261220)
        print(f"{key}: prefill {total('prefill_s','4'):.5f}s -> {total('prefill_s','2'):.5f}s; "
              f"decode {total('decode_s','4'):.5f}s -> {total('decode_s','2'):.5f}s")
        for b in ("1","4"):
            bootstrap=sorted(ratio(rng.choices(rows,k=len(rows)),b) for _ in range(20000))
            loo=[ratio(rows[:i]+rows[i+1:],b) for i in range(len(rows))]
            print(f"  baseline={b}: {ratio(rows,b):.5f}x; bootstrap "
                  f"[{bootstrap[499]:.5f}, {bootstrap[19499]:.5f}]; "
                  f"leave-one-doc-out [{min(loo):.5f}, {max(loo):.5f}]")
    resident=read("resident_cache.json")
    for model in resident.values():
        for suite, expected_hits in (("reuse",(1,3,6)), ("mostly_unique",(0,0,0))):
            for cap,hits in zip(("1","2","4"),expected_hits):
                r=model[suite][cap]
                assert r["hits"]==hits and r["equal"]==r["n"]==12
    print("Archived CPU measurements: verification passed (no model rerun).")

def verify_replay():
    node=shutil.which("node")
    if not node:
        raise SystemExit("Install Node.js 18+ to rerun the deterministic cache replay.")
    new=json.loads(subprocess.check_output([node, str(ROOT/"scripts/replay.mjs")], text=True))
    assert new==read("replay_rows.json")
    assert len(new)==300 and len({(r["type"],r["seed"]) for r in new})==100
    import csv
    from io import StringIO
    from statistics import median
    from math import floor
    def pct(xs):
        return [f"{floor(x*100+0.5)/100:.2f}" for x in (min(xs),median(xs),max(xs))]
    recomputed=[]
    for typ in ("grouped","hot80","uniform","scan"):
        for cap in (2048,8192,32768):
            d=[r for r in new if (r["type"],r["cap"])==(typ,cap)]
            recomputed.append([typ,str(cap),*pct([100*r["saved"]/r["base"] for r in d]),*pct([100*r["hit"]/512 for r in d])])
    archived=list(csv.reader(StringIO((ROOT/"data/replay_summary.csv").read_text(encoding="utf-8"))))[1:]
    assert archived==recomputed
    for row in recomputed:
        if row[1]=="8192":
            print(f"  {row[0]}: {row[3]}% input prefill tokens saved; {row[6]}% request hits")
    print("Synthetic replay: 100 traces, 300 policy rows; records and summary verified.")

if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run without -O so validation checks remain enabled.")
    verify_cpu()
    verify_replay()

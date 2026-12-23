"""Compute equal-window paired decision shares. Run: python paired_decisions.py RELEASE"""
import csv
import json
import sys
from pathlib import Path
import numpy as np
if not __debug__: raise SystemExit("Run without -O")

def paired(read, *, predictor_columns=True):
    ref = {r["instance"]: r for r in read("observed") if r["domain"]=="road"}
    assert len(ref) == 71
    assert len([r for r in read("observed") if r["domain"]=="road"]) == len(ref)
    from decision_weights import fraction
    def accepted(p):
        return fraction(1. - p)
    seen=set()
    stats = {}
    for name, m in (("degree",4),("connected",2)):
        grouped = {k: [] for k in sorted(ref)}
        mean_degree_errors = []
        for r in read("null_"+name):
            key=(name,r["instance"],int(r["replicate"]))
            assert key not in seen and 0<=key[-1]<m and r["kind"]==name
            assert r["realization_hash"] not in seen
            seen.update([key,r["realization_hash"]])
            graph = ref[r["instance"]]
            for row in (graph,r):
                assert 0 <= float(row["pc_low"]) <= float(row["pc"]) <= float(row["pc_high"]) <= 1
            assert r["input_hash"] == graph["input_hash"] and str(r["degree_sequence_exact"]) == "True"
            if predictor_columns:
                for key in ("pc_cebh","pc_dimension","pc_junction_anchor"):
                    assert abs(float(graph[key])-float(r[key])) < 1e-10
            a0, a1 = accepted(float(graph["pc"])), accepted(float(r["pc"]))
            if predictor_columns:
                prediction = accepted(float(graph["pc_dimension"]))
                mean_degree_errors.append((abs(a0-prediction), abs(a1-prediction)))
            # Evaluate each pair before any within-city averaging or bootstrapping.
            close = max(0., accepted(float(r["pc_high"]))-accepted(float(graph["pc_low"])),
                        accepted(float(graph["pc_high"]))-accepted(float(r["pc_low"])))
            grouped[r["instance"]].append([a0,a1,abs(a1-a0),close])
        arr = np.array(list(grouped.values()))
        assert arr.shape==(71,m,4)
        cities = arr.mean(axis=1)
        mismatch = cities[:,2]
        rng = np.random.default_rng(20261212)
        draws = rng.choice(mismatch,size=(10000,71)).mean(axis=1)
        omit = (mismatch.sum()-mismatch)/70
        stats[name] = dict(pairs=m*71,original=float(cities[:,0].mean()),
                           rewired=float(cities[:,1].mean()),fraction=float(mismatch.mean()),
                           # Equal weight on both members. A common binary decision
                           # incurs at least one error whenever the two references differ.
                           equal_member_lower_bound=float(mismatch.mean()/2),
                           rewired_larger_count=int((arr[:,:,1]>arr[:,:,0]).sum()),
                           interval=np.quantile(draws,[.025,.975]).tolist(),
                           leave_one_out=[float(omit.min()),float(omit.max())],
                           endpoint_sensitivity=float(cities[:,3].mean()))
        if predictor_columns:
            # Equal numbers of controls per city; include both error directions.
            observed, control = np.mean(mean_degree_errors, axis=0)
            overall = (observed+control)/2
            assert overall+1e-12 >= stats[name]["equal_member_lower_bound"]
            stats[name]["mean_degree_error"] = dict(
                observed=float(observed), control=float(control), equal_weight=float(overall))
    return stats

if __name__ == "__main__":
    def read(name):
        with (Path(sys.argv[1])/"data"/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
            return list(csv.DictReader(f))
    print(json.dumps(paired(read),indent=2))

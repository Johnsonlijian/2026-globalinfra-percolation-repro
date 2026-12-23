"""Check loss fractions, referrals and choices. Usage: python decision_example.py R215"""
import csv
if not __debug__: raise SystemExit("Run without -O")
from pathlib import Path
from statistics import mean
import sys

data = Path(sys.argv[1]) / "data"


def rows(name):
    with (data / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


roads = [r for r in rows("observed.csv") if r["domain"] == "road"]
external = [r for r in rows("external.csv") if r["instance"] not in {"Cape Town", "Stockholm"}]
assert (len(roads), len(external)) == (71, 19)
from decision_weights import ROUND_OFF, accepts, allowance, workload
q = allowance([abs(float(r["pc"])-float(r["pc_dimension"])) for r in roads])
print("Allowance", q)


def limits(row):
    return 1-float(row["pc_dimension"]), 1-float(row["pc"])


def numerical_range(row):
    return 1-float(row["pc_high"]), 1-float(row["pc_low"])


v, = [r for r in roads if r["instance"] == "Vienna"]
pred, ref = limits(v)
lo, hi = numerical_range(v)
assert lo <= ref <= hi
print("Vienna: mean degree, estimated loss limit, numerical range and CEBH",
      pred, ref, (lo, hi), 1-float(v["pc_cebh"]))

def width(x, y):
    return max(0., min(.55, y)-max(.15, x)) / .40


# Compute intersections separately, even when the empirical allowance misses.
referred, disagree, changed = [], [], []
for row in external:
    g, f = limits(row)
    x, y = sorted((g, f))
    referred.append(width(g-q, g+q))
    disagree.append(width(x, y))
    changed.append(width(max(x, g-q), min(y, g+q)))
print("Retained, referred, disagreements, changed among referrals",
      1-mean(referred), mean(referred), mean(disagree), sum(changed)/sum(referred))
print("Weighted disagreements outside referral", mean(disagree)-mean(changed))
print("Windows requiring a curve over the 15-55% band", sum(x>0 for x in referred))

for target in (.35, .40):
    sent, reversed_in_sample = [], []
    touches = []
    for row in external:
        g, f = limits(row)
        refer, changed_here = workload(g, f, target, q)
        if refer:
            sent.append(row["instance"])
            low, high = numerical_range(row)
            assert accepts(low, target) == accepts(f, target) == accepts(high, target)
            if min(abs(low-target), abs(high-target)) <= ROUND_OFF:
                touches.append(row['instance'])
            if changed_here:
                reversed_in_sample.append(row["instance"])
    print(target, len(sent), "of 19 referred; changed:", reversed_in_sample)
    print('Ties at a bootstrap endpoint (equality accepts):', touches)

# Check every fixed target on the response grid against exact rational arithmetic.
from fractions import Fraction


def exact_limits(row):
    step = Fraction(row['p_step'])
    peak = round(Fraction(row['pc']) / step) * step
    assert abs(float(peak) - float(row["pc"])) <= ROUND_OFF
    return 1 - Fraction(int(row['n_nodes']), int(row['n_edges'])), 1 - peak


rank = (95 * (len(roads) + 1) + 99) // 100
exact_q = sorted(abs(g-f) for g, f in map(exact_limits, roads))[rank-1]
assert abs(float(exact_q)-q) <= ROUND_OFF
points = [Fraction(i, 400) for i in range(60, 221)]
for row in external:
    pred, ref = limits(row)
    g, f = exact_limits(row)
    for t in points:
        sent, flip = workload(pred, ref, float(t), q)
        assert accepts(ref, float(t)) == (f >= t)
        assert accepts(pred, float(t)) == (g >= t)
        assert sent == (abs(g-t) <= exact_q)
        assert flip == (sent and ((g >= t) != (f >= t)))
print("Exact fixed-target checks:", len(points) * len(external))

earlier = [r for r in rows("local_difference_ranges.csv") if int(r["stage_index"]) > 0]
assert len(earlier) == 27
covered = sum(float(r["difference_low"]) <= 0 <= float(r["difference_high"]) for r in earlier)
print("Original 512-order intervals including zero:", covered, "of", len(earlier))
for name in ("degree_paired.csv", "connected_paired.csv"):
    records = rows(name)
    print(name, "minimum mean paired difference",
          min(float(r["organization_residual"]) for r in records), len(records))

#!/usr/bin/env python3
"""Compare two suite runs: python3 compare.py BASE NEW [--op PATTERN] [--summary] [--by-B]

Prints, for every measurement present in both, base value, new value and the
speedup base/new (for times; for memory, base/new is the reduction factor),
grouped by dimension and operation, with the geometric mean per operation.
A measurement repeated in a file (several rounds) counts with its minimum.
--by-B keeps runs with different ET_LEAF_SIZE apart (leaf label "Leaf/B").
--summary instead prints one line per operation: the geometric-mean speedup
over all cases, its range, and the geometric mean per leaf type.
"""
import math, re, sys, collections

def load(path):
    out = {}
    for line in open(path):
        if not line.startswith('op='):
            continue
        kv = dict(tok.split('=', 1) for tok in line.split())
        key = (kv['d'], kv['N'], kv['op'], kv['family'], kv['leaf'])
        if 'B' in kv and '--by-B' in sys.argv:
            key = key[:4] + (kv['leaf'] + '/' + kv['B'],)
        v = float(kv['value'])
        if key in out:  # repeated rounds: keep the minimum
            v = min(v, out[key][0])
        out[key] = (v, kv['unit'])
    return out

def main():
    base, new = load(sys.argv[1]), load(sys.argv[2])
    pat = None
    if '--op' in sys.argv:
        pat = re.compile(sys.argv[sys.argv.index('--op') + 1])
    groups = collections.defaultdict(list)
    for key in sorted(set(base) & set(new)):
        d, N, op, fam, leaf = key
        if pat and not pat.search(op):
            continue
        b, unit = base[key]; n, _ = new[key]
        groups[(d, N, op, unit)].append((fam, leaf, b, n))
    if '--summary' in sys.argv:
        summary(groups)
        return
    for (d, N, op, unit), rows in groups.items():
        ratios = [b / n for _, _, b, n in rows if b > 0 and n > 0]
        gm = math.exp(sum(map(math.log, ratios)) / len(ratios)) if ratios else float('nan')
        print(f"\n{d}D N={N}  {op} [{unit}]   geometric-mean speedup {gm:.2f}x")
        for fam, leaf, b, n in rows:
            r = b / n if n > 0 else float('nan')
            print(f"   {fam:>9} <{leaf:<9}> {b:>12.4g} -> {n:<12.4g} {r:6.2f}x")

def gmean(xs):
    xs = [x for x in xs if x > 0 and math.isfinite(x)]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')

def summary(groups):
    by_op = collections.defaultdict(list)
    for (d, N, op, unit), rows in groups.items():
        for fam, leaf, b, n in rows:
            if b > 0 and n > 0:
                by_op[op].append((leaf, b / n))
    leaves = ['Point', 'AABB', 'Ball', 'Ellipsoid', 'Simplex']
    print(f"{'op':<18}{'all':>7}{'min':>7}{'max':>7}  " + ''.join(f"{l:>10}" for l in leaves))
    for op in sorted(by_op):
        rs = by_op[op]
        vals = [r for _, r in rs]
        per = [gmean([r for l, r in rs if l == leaf]) for leaf in leaves]
        print(f"{op:<18}{gmean(vals):7.2f}{min(vals):7.2f}{max(vals):7.2f}  "
              + ''.join(f"{x:10.2f}" for x in per))

if __name__ == '__main__':
    main()

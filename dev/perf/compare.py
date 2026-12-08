#!/usr/bin/env python3
"""Compare two suite runs: python3 compare.py BASE NEW [--op PATTERN]

Prints, for every measurement present in both, base value, new value and the
speedup base/new (for times; for memory, base/new is the reduction factor),
grouped by dimension and operation, with the geometric mean per operation.
"""
import math, re, sys, collections

def load(path):
    out = {}
    for line in open(path):
        if not line.startswith('op='):
            continue
        kv = dict(tok.split('=', 1) for tok in line.split())
        key = (kv['d'], kv['N'], kv['op'], kv['family'], kv['leaf'])
        out[key] = (float(kv['value']), kv['unit'])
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
    for (d, N, op, unit), rows in groups.items():
        ratios = [b / n for _, _, b, n in rows if b > 0 and n > 0]
        gm = math.exp(sum(map(math.log, ratios)) / len(ratios)) if ratios else float('nan')
        print(f"\n{d}D N={N}  {op} [{unit}]   geometric-mean speedup {gm:.2f}x")
        for fam, leaf, b, n in rows:
            r = b / n if n > 0 else float('nan')
            print(f"   {fam:>9} <{leaf:<9}> {b:>12.4g} -> {n:<12.4g} {r:6.2f}x")

if __name__ == '__main__':
    main()

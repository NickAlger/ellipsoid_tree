#!/usr/bin/env python3
"""Tables for a leaf_size sweep: python3 leaf_size_table.py OUT [--op PATTERN]

For each tree type and dimension, the time of every operation at each leaf
size relative to leaf size 1 (below 1 is faster), the geometric mean over the
operations, and memory per object. Repeated measurements count with their minimum.
"""
import collections, math, re, sys

def load(path):
    data = {}
    for line in open(path):
        if not line.startswith('op='):
            continue
        kv = dict(t.split('=', 1) for t in line.split())
        key = (kv['family'], kv['leaf'], kv['d'] + 'D N=' + ('1e6' if int(kv['N']) > 500000 else '1e5'), kv['op'], int(kv.get('B', '1')))
        v = float(kv['value'])
        data[key] = min(v, data.get(key, v))
    return data

def main():
    data = load(sys.argv[1])
    pat = re.compile(sys.argv[sys.argv.index('--op') + 1]) if '--op' in sys.argv else None
    sizes = sorted({k[4] for k in data})
    types = sorted({k[:3] for k in data})
    for fam, leaf, d in types:
        ops = sorted({k[3] for k in data if k[:3] == (fam, leaf, d)} - {'memory'})
        if pat:
            ops = [o for o in ops if pat.search(o)]
        print(f"\n{fam} tree of {leaf}, {d}   (time relative to leaf_size 1)")
        print(f"  {'op':<18}" + ''.join(f"{'B=' + str(B):>8}" for B in sizes))
        logs = collections.defaultdict(list)
        for op in ops:
            base = data.get((fam, leaf, d, op, 1))
            row = []
            for B in sizes:
                v = data.get((fam, leaf, d, op, B))
                if base and v and base > 0 and v > 0:
                    row.append(f"{v / base:8.2f}")
                    logs[B].append(math.log(v / base))
                else:
                    row.append(f"{'-':>8}")
            print(f"  {op:<18}" + ''.join(row))
        print(f"  {'geomean':<18}" + ''.join(f"{math.exp(sum(logs[B]) / len(logs[B])):8.2f}" if logs[B] else f"{'-':>8}" for B in sizes))
        print(f"  {'memory B/object':<18}" + ''.join(f"{data.get((fam, leaf, d, 'memory', B), float('nan')):8.0f}" for B in sizes))

if __name__ == '__main__':
    main()

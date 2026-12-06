#!/usr/bin/env python3
"""Summarizes a KYTY_GPU_SAMPLE file against the lld link map of the same build.

usage: gpu_sample_report.py <samples> <kyty_emulator_clang_lld.map> [first] [last] [depth]
Prints inclusive and leaf (self) shares per function for samples first..last (1 ms each)."""
import bisect, collections, re, sys

samples, mapfile = sys.argv[1], sys.argv[2]
first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
last = int(sys.argv[4]) if len(sys.argv) > 4 else 1 << 62
top = int(sys.argv[5]) if len(sys.argv) > 5 else 45

syms = []
for line in open(mapfile, errors='replace'):
    m = re.match(r'\s*([0-9a-f]+)\s+[0-9a-f]+\s+([0-9a-f]+)\s+\d+ {17}(\S.*)$', line)
    if m and int(m[2], 16):
        syms.append((int(m[1], 16), int(m[2], 16), m[3]))
syms.sort()
starts = [s[0] for s in syms]

def name(frame):
    module, _, offset = frame.rpartition('+')
    if module != 'kyty_emulator':
        return module
    offset = int(offset, 16)
    i = bisect.bisect_right(starts, offset) - 1
    if i >= 0 and offset < syms[i][0] + syms[i][1]:
        return re.sub(r'\(.*', '', syms[i][2])
    return 'kyty_emulator+?'

inclusive, leaf = collections.Counter(), collections.Counter()
total = 0
for n, line in enumerate(open(samples)):
    if n == 0 or not first <= n - 1 < last:
        continue
    frames = [name(f) for f in line.split()]
    if not frames:
        continue
    total += 1
    leaf[frames[0]] += 1
    for f in set(frames):
        inclusive[f] += 1
print(f'{total} samples')
print('-- inclusive')
for f, c in inclusive.most_common(top):
    print(f'{100 * c / total:5.1f}%  {f}')
print('-- leaf')
for f, c in leaf.most_common(top):
    print(f'{100 * c / total:5.1f}%  {f}')

#!/usr/bin/env python3
"""Summarize KYTY_IO_TRACE files.

  analyze.py summary trace.csv [--until SECONDS]
  analyze.py compare a.csv b.csv [--until SECONDS]   # how much of b's reads a's ranges cover
"""
import argparse
import bisect
import collections
import os

APR = {"apr", "apr_gather", "apr_scatter", "apr_gs"}


class Trace:
    def __init__(self, path):
        self.path = path
        self.files = {}       # id -> (path, size)
        self.reads = []       # (start_s, dur_s, kind, file, offset, requested, returned, queue_s, open_s, tid)
        self.opens = []       # (start_s, dur_s, file)
        self.stats = []       # (t_s, rchar, read_bytes)
        self.meta = ""
        with open(path) as f:
            for line in f:
                line = line.rstrip("\n")
                if line.startswith("file,"):
                    p = line.split(",", 6)
                    self.files[int(p[1])] = (p[6], int(p[2]))
                elif line.startswith("r,"):
                    p = line.split(",")
                    kind = p[1]
                    rec = (int(p[3]) / 1e9, int(p[4]) / 1e9, kind, int(p[2]), int(p[7]), int(p[8]),
                           int(p[9]), int(p[5]) / 1e9, int(p[6]) / 1e9, int(p[12]))
                    if kind == "open":
                        self.opens.append((rec[0], rec[1], rec[3]))
                    elif int(p[10]) >= 0:
                        self.reads.append(rec)
                elif line.startswith("stats,"):
                    p = line.split(",")
                    self.stats.append((int(p[1]) / 1e9, int(p[2]), int(p[3])))
                elif line.startswith("#meta"):
                    self.meta = line
        self.reads.sort()

    def name(self, fid):
        return os.path.relpath(self.files[fid][0], os.path.dirname(self.files[fid][0]) + "/..")

    def until(self, t):
        return [r for r in self.reads if r[0] <= t] if t else self.reads


def merge(ranges):
    out = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def ranges_by_file(reads):
    per = collections.defaultdict(list)
    for r in reads:
        if r[6]:
            per[r[3]].append((r[4], r[4] + r[6]))
    return {f: merge(v) for f, v in per.items()}


def covered(merged, a, b):
    """Bytes of [a,b) inside the merged list."""
    i = bisect.bisect_right(merged, [a, float("inf")]) - 1
    total = 0
    i = max(i, 0)
    while i < len(merged) and merged[i][0] < b:
        lo, hi = max(a, merged[i][0]), min(b, merged[i][1])
        if hi > lo:
            total += hi - lo
        i += 1
    return total


def pct(values, q):
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def summary(trace, until):
    reads = trace.until(until)
    print(trace.meta)
    span = reads[-1][0] if reads else 0
    print(f"reads {len(reads)} over {span:.1f} s, files {len(trace.files)}, opens {len(trace.opens)}"
          f" ({sum(o[1] for o in trace.opens):.2f} s)")
    by = collections.defaultdict(list)
    for r in reads:
        by[r[2]].append(r)
    print(f"{'path':12} {'n':>8} {'MB':>9} {'busy s':>8} {'p50 ms':>8} {'p95 ms':>8} {'p99 ms':>8}"
          f" {'max ms':>8} {'avg KB':>8} {'open s':>7} {'queue p95':>9}")
    for kind, rs in sorted(by.items()):
        d = [r[1] * 1e3 for r in rs]
        print(f"{kind:12} {len(rs):8} {sum(r[6] for r in rs) / 1e6:9.1f} {sum(r[1] for r in rs):8.2f}"
              f" {pct(d, .5):8.2f} {pct(d, .95):8.2f} {pct(d, .99):8.2f} {max(d):8.1f}"
              f" {sum(r[6] for r in rs) / len(rs) / 1e3:8.1f} {sum(r[8] for r in rs):7.2f}"
              f" {pct([r[7] for r in rs], .95) * 1e3:8.0f}ms")
    total = sum(r[6] for r in reads)
    rbf = ranges_by_file(reads)
    unique = sum(b - a for v in rbf.values() for a, b in v)
    print(f"total {total / 1e6:.1f} MB, unique {unique / 1e6:.1f} MB (re-read factor {total / max(unique, 1):.2f})")
    # Sequentiality per file handle stream.
    last = {}
    seq = 0
    for r in reads:
        key = (r[3], r[2] in APR)
        if last.get(key) == r[4]:
            seq += 1
        last[key] = r[4] + r[6]
    print(f"sequential continuation {seq / max(len(reads), 1) * 100:.1f}% of reads")
    if trace.stats:
        s0, s1 = trace.stats[0], trace.stats[-1]
        print(f"/proc/self/io between {s0[0]:.0f}s and {s1[0]:.0f}s: disk read_bytes"
              f" {(s1[2] - s0[2]) / 1e6:.1f} MB, rchar {(s1[1] - s0[1]) / 1e6:.1f} MB")
    print("top files by bytes:")
    perfile = collections.Counter()
    perfile_t = collections.Counter()
    for r in reads:
        perfile[r[3]] += r[6]
        perfile_t[r[3]] += r[1]
    for fid, b in perfile.most_common(12):
        uniq = sum(e - s for s, e in rbf.get(fid, []))
        print(f"  {b / 1e6:9.1f} MB (unique {uniq / 1e6:8.1f})  {perfile_t[fid]:7.2f} s  {trace.files[fid][0]}")


def compare(a, b, until):
    ra, rb = a.until(until), b.until(until)
    # Map files by path, since ids differ between traces.
    pa = {a.files[f][0]: v for f, v in ranges_by_file(ra).items()}
    tot = cov = 0
    t_tot = t_cov = 0.0
    for r in rb:
        path = b.files[r[3]][0]
        c = covered(pa.get(path, []), r[4], r[4] + r[6])
        tot += r[6]
        cov += c
        t_tot += r[1]
        if r[6]:
            t_cov += r[1] * c / r[6]
    ua = sum(e - s for v in pa.values() for s, e in v)
    print(f"A unique {ua / 1e6:.1f} MB; B reads {tot / 1e6:.1f} MB, of which {cov / 1e6:.1f} MB"
          f" ({cov / max(tot, 1) * 100:.1f}%) were read by A; B read time covered {t_cov:.2f} of {t_tot:.2f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--until", type=float, default=0)
    args = ap.parse_args()
    traces = [Trace(t) for t in args.traces]
    if args.cmd == "summary":
        for t in traces:
            summary(t, args.until)
    elif args.cmd == "compare":
        compare(traces[0], traces[1], args.until)


if __name__ == "__main__":
    main()

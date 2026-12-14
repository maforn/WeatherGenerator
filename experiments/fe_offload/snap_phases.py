"""Peak GPU memory of every model phase in a CUDA allocator snapshot, in absolute allocated memory.

The trace (device_traces) holds the last allocator events only (100000 by default) and starts at
a different point in every run, so the running sum of its allocations is relative. The allocator
state at the end of the snapshot (segments) is absolute: start = end state - running sum at the end
re-anchors the curve. Frees of blocks allocated before the trace starts count with their own size.
Phase of an allocation: the model.py function in its stack, else checkpoint_layers (forecast
engine), else the outermost weathergen frame; allocations without a stack (the autograd engine in
the backward) are their own phase.
usage: python3 snap_phases.py <snapshot.pickle>
"""

import pickle
import sys
from collections import defaultdict


def phase(event):
    frames = [f for f in event.get("frames", []) if "weathergen" in f["filename"]]
    if not frames:
        return "no stack (backward / other)"
    for f in frames:
        if f["filename"].endswith("model/model.py"):
            return "model." + f["name"]
        if f["name"] == "checkpoint_layers":
            return "fe.checkpoint_layers"
    return frames[-1]["name"]


def main(path):
    snapshot = pickle.load(open(path, "rb"))
    trace = snapshot["device_traces"][0]
    live, cur = {}, 0
    peak, count = defaultdict(int), defaultdict(int)
    for e in trace:
        if e["action"] == "alloc":
            live[e["addr"]] = e["size"]
            cur += e["size"]
            p = phase(e)
            peak[p] = max(peak[p], cur)
            count[p] += 1
        elif e["action"] == "free_completed":
            cur -= live.pop(e["addr"], e["size"])
    end = sum(
        b["size"]
        for seg in snapshot["segments"]
        for b in seg["blocks"]
        if b["state"] == "active_allocated"
    )
    start = end - cur
    gib = 2**30
    print(f"  trace: {len(trace)} events, allocated at start {start / gib:.2f} GiB, end {end / gib:.2f} GiB")
    for p, v in sorted(peak.items(), key=lambda x: -x[1]):
        print(f"  {(v + start) / gib:6.2f} GiB  {count[p]:6d} allocs  {p}")


if __name__ == "__main__":
    main(sys.argv[1])

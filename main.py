"""Minimum Vertex Cover: Fast Exact Graph Kernel - entry program.

Exact branch-and-bound on bitmasks: degree-1 kernelization, a greedy
matching lower bound, and branching on a maximum-degree vertex
(take it, or take all of its neighbours). Reads /input/<id>.in files
when present, otherwise stdin; writes one integer per graph.
"""
import os
import sys
from pathlib import Path


def min_cover(n, edges):
    adj = [0] * n
    for u, v in edges:
        if u != v:
            adj[u] |= 1 << v
            adj[v] |= 1 << u
    full = (1 << n) - 1
    best = [n]

    # Greedy upper bound: repeatedly take a max-degree vertex.
    alive, taken = full, 0
    while True:
        pick, pick_deg = -1, 0
        m = alive
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            deg = bin(adj[v] & alive).count("1")
            if deg > pick_deg:
                pick, pick_deg = v, deg
            m ^= lsb
        if pick_deg == 0:
            break
        taken += 1
        alive &= ~(1 << pick)
    best[0] = taken

    def matching_bound(alive):
        used, count = 0, 0
        m = alive
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            if used & lsb:
                m ^= lsb
                continue
            nbrs = adj[v] & alive & ~used & ~lsb
            if nbrs:
                u = (nbrs & -nbrs).bit_length() - 1
                used |= lsb | (1 << u)
                count += 1
            m ^= lsb
        return count

    def search(alive, taken):
        # Kernelize: isolated vertices drop out, degree-1 vertices
        # force their neighbour into the cover.
        while True:
            # One leaf at a time: forcing every leaf's neighbour at
            # once would double-count an isolated edge (both ends
            # are leaves, but one vertex covers it).
            forced = 0
            m = alive
            changed = False
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                nbrs = adj[v] & alive
                if nbrs == 0:
                    alive &= ~lsb
                    changed = True
                elif nbrs & (nbrs - 1) == 0 and not forced:
                    forced = nbrs
                m ^= lsb
            if forced:
                taken += 1
                alive &= ~forced
                changed = True
            if not changed:
                break
            if taken >= best[0]:
                return
        if alive == 0:
            if taken < best[0]:
                best[0] = taken
            return
        if taken + matching_bound(alive) >= best[0]:
            return
        # Branch on a maximum-degree vertex.
        pick, pick_deg = -1, -1
        m = alive
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            deg = bin(adj[v] & alive).count("1")
            if deg > pick_deg:
                pick, pick_deg = v, deg
            m ^= lsb
        nbrs = adj[pick] & alive
        # Branch 1 (usually better): take the vertex itself.
        search(alive & ~(1 << pick), taken + 1)
        # Branch 2: leave it out, so every neighbour must be taken.
        search(alive & ~nbrs & ~(1 << pick), taken + bin(nbrs).count("1"))

    search(full, 0)
    return best[0]


def solve_text(text):
    nums = list(map(int, text.split()))
    if not nums:
        return ""
    t, i, out = nums[0], 1, []
    for _ in range(t):
        if i + 1 >= len(nums):
            break
        n, m = nums[i], nums[i + 1]
        i += 2
        edges = []
        for _ in range(m):
            if i + 1 >= len(nums):
                break
            edges.append((nums[i], nums[i + 1]))
            i += 2
        out.append(str(min_cover(n, edges)))
    return "\n".join(out) + ("\n" if out else "")


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    files = sorted(in_dir.glob("*.in")) if in_dir.is_dir() else []
    if files:
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            result = solve_text(f.read_text(encoding="utf-8"))
            (out_dir / (f.stem + ".out")).write_text(result, encoding="utf-8")
    else:
        sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Minimum Vertex Cover: Fast Exact Graph Kernel -- a make.fun entry.

Reads a batch of undirected graphs (T, then per graph "N M" and M edges,
N <= 40, T <= 64) from /input/<id>.in and writes the exact minimum
vertex cover size of each graph, one integer per line, to
/output/<id>.out.  With no /input file it reads the batch from stdin
and writes the answers to stdout instead.

Two exact engines share the work, picked by density:

* Sparse graphs use branch-and-reduce on vertex bitmasks: isolated
  vertices drop out, a leaf forces its only neighbour into the cover,
  disconnected components are solved separately, and the search
  branches on a highest-degree vertex (take it, or leave it and take
  every neighbour).  Results are memoised by vertex mask.
* Dense graphs flip to the complement, where a minimum vertex cover
  is N minus a maximum clique, solved with a Tomita-style
  branch-and-bound using greedy colouring as the upper bound.

Standard library only, no network, fully deterministic.
"""

import os
import pathlib
import sys

sys.setrecursionlimit(10000)


def _components(adj, mask):
    """Split a vertex mask into connected components (as masks)."""
    comps = []
    rest = mask
    while rest:
        seed = rest & -rest
        comp = seed
        frontier = seed
        while frontier:
            nxt = 0
            f = frontier
            while f:
                bit = f & -f
                nxt |= adj[bit.bit_length() - 1]
                f ^= bit
            frontier = nxt & rest & ~comp
            comp |= frontier
        comps.append(comp)
        rest &= ~comp
    return comps


def _bipartite_cover(adj, mask):
    """Minimum vertex cover size if the masked graph is bipartite
    (Koenig: it equals a maximum matching), else None."""
    colour = {}
    left = []
    m = mask
    while m:
        seed_bit = m & -m
        seed = seed_bit.bit_length() - 1
        if seed in colour:
            m ^= seed_bit
            continue
        colour[seed] = 0
        stack = [seed]
        while stack:
            v = stack.pop()
            if colour[v] == 0:
                left.append(v)
            nbrs = adj[v] & mask
            while nbrs:
                bit = nbrs & -nbrs
                nbrs ^= bit
                u = bit.bit_length() - 1
                if u not in colour:
                    colour[u] = colour[v] ^ 1
                    stack.append(u)
                elif colour[u] == colour[v]:
                    return None
        m &= ~seed_bit
    match_right = {}

    def augment(v, seen):
        nbrs = adj[v] & mask
        while nbrs:
            bit = nbrs & -nbrs
            nbrs ^= bit
            u = bit.bit_length() - 1
            if u in seen:
                continue
            seen.add(u)
            if u not in match_right or augment(match_right[u], seen):
                match_right[u] = v
                return True
        return False

    return sum(1 for v in left if augment(v, set()))


def _cover_sparse(adj, n):
    """Exact minimum vertex cover size of a sparse graph, by masks."""
    memo = {}

    def matching_lb(mask):
        """Size of a greedy maximal matching: a cover lower bound."""
        used = 0
        size = 0
        m = mask
        while m:
            bit = m & -m
            m ^= bit
            if used & bit:
                continue
            nbrs = adj[bit.bit_length() - 1] & mask & ~used
            if nbrs:
                used |= bit | (nbrs & -nbrs)
                size += 1
        return size

    def solve(mask, ub):
        """Exact cover size of mask when it is below ub; otherwise a
        value >= ub (the caller only needs to know it cannot win)."""
        hit = memo.get(mask)
        if hit is not None:
            return hit
        original = mask
        extra = 0
        # Reductions: drop isolated vertices; a leaf's neighbour is in
        # some minimum cover, so take it and delete it (the leaf then
        # becomes isolated and drops out on the next pass).
        while mask:
            reduced = False
            m = mask
            while m:
                bit = m & -m
                m ^= bit
                if not mask & bit:
                    continue  # already deleted by an earlier reduction
                nbrs = adj[bit.bit_length() - 1] & mask
                if not nbrs:
                    mask ^= bit
                    reduced = True
                elif nbrs & (nbrs - 1) == 0:
                    mask &= ~nbrs
                    extra += 1
                    reduced = True
            if not reduced:
                break
        if not mask:
            memo[original] = extra
            return extra
        if extra >= ub:
            return extra
        comps = _components(adj, mask)
        if len(comps) > 1:
            total = extra
            for comp in comps:
                total += solve(comp, ub - total)
                if total >= ub:
                    return total
            memo[original] = total
            return total
        lb = matching_lb(mask)
        if extra + lb >= ub:
            return extra + lb
        bip = _bipartite_cover(adj, mask)
        if bip is not None:
            ans = extra + bip
            memo[original] = ans
            return ans
        # Branch on a highest-degree vertex v: either v is in the
        # cover, or v is out and every neighbour of v must be in.
        best_v, best_deg, best_nbrs = -1, -1, 0
        m = mask
        while m:
            bit = m & -m
            m ^= bit
            v = bit.bit_length() - 1
            nbrs = adj[v] & mask
            deg = nbrs.bit_count()
            if deg > best_deg:
                best_v, best_deg, best_nbrs = v, deg, nbrs
        take_v = extra + 1 + solve(mask ^ (1 << best_v), ub - extra - 1)
        if take_v <= extra + lb:
            memo[original] = take_v
            return take_v
        leave_v = extra + best_deg + solve(
            mask & ~((1 << best_v) | best_nbrs), ub - extra - best_deg
        )
        ans = take_v if take_v < leave_v else leave_v
        if ans < ub:
            memo[original] = ans
        return ans

    # Greedy cover as the first upper bound; the search only has to
    # beat it, and matching lower bounds prune the rest.
    full = (1 << n) - 1
    rest = full
    greedy = 0
    while True:
        best_v, best_deg = -1, 0
        m = rest
        while m:
            bit = m & -m
            m ^= bit
            deg = (adj[bit.bit_length() - 1] & rest).bit_count()
            if deg > best_deg:
                best_v, best_deg = bit.bit_length() - 1, deg
        if best_deg == 0:
            break
        greedy += 1
        rest ^= 1 << best_v
    ans = solve(full, greedy)
    return ans if ans < greedy else greedy


def _max_clique(comp_adj, n):
    """Maximum clique size by Tomita MCQ branch-and-bound."""
    best = 0

    # Greedy clique first, so the colouring bound prunes early.
    order = sorted(range(n), key=lambda v: -comp_adj[v].bit_count())
    clique_mask = (1 << n) - 1
    greedy = 0
    for v in order:
        if clique_mask >> v & 1:
            greedy += 1
            clique_mask &= comp_adj[v]
    best = greedy

    def colour_sort(cands):
        """Greedy colouring: returns vertices ordered by colour class
        together with the colour number of each position."""
        verts = []
        colours = []
        colour = 0
        rest = list(cands)
        while rest:
            colour += 1
            klass = []
            leftover = []
            blocked = 0
            for v in rest:
                if not (blocked >> v) & 1:
                    klass.append(v)
                    blocked |= comp_adj[v] | (1 << v)
                else:
                    leftover.append(v)
            verts.extend(klass)
            colours.extend([colour] * len(klass))
            rest = leftover
        return verts, colours

    def expand(depth, cands):
        nonlocal best
        verts, colours = colour_sort(cands)
        for i in range(len(verts) - 1, -1, -1):
            if depth + colours[i] <= best:
                return
            v = verts[i]
            nxt = [u for u in verts[:i] if (comp_adj[v] >> u) & 1]
            if nxt:
                expand(depth + 1, nxt)
            elif depth + 1 > best:
                best = depth + 1

    expand(0, list(range(n)))
    return best


def min_vertex_cover(n, adj, m):
    """Exact minimum vertex cover size for one graph."""
    if m == 0 or n == 0:
        return 0
    if 2 * m >= 11 * n:
        full = (1 << n) - 1
        comp_adj = [full ^ adj[v] ^ (1 << v) for v in range(n)]
        return n - _max_clique(comp_adj, n)
    return _cover_sparse(adj, n)


def solve_batch(data):
    """Parse one batch (bytes) and return the answer lines as text."""
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    for _ in range(t):
        n, m = nums[pos], nums[pos + 1]
        pos += 2
        adj = [0] * n
        edges = 0
        for _ in range(m):
            u, v = nums[pos], nums[pos + 1]
            pos += 2
            if u != v and not (adj[u] >> v) & 1:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
                edges += 1
        out.append(str(min_vertex_cover(n, adj, edges)))
    return "\n".join(out) + "\n"


def main():
    input_dir = pathlib.Path("/input")
    inputs = sorted(input_dir.glob("*.in")) if input_dir.is_dir() else []
    if inputs:
        output_dir = pathlib.Path("/output")
        output_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(output_dir, 0o755)
        for path in inputs:
            answers = solve_batch(path.read_bytes())
            target = output_dir / (path.stem + ".out")
            target.write_text(answers, encoding="utf-8")
            os.chmod(target, 0o644)
            sys.stdout.write(answers)
        return
    data = sys.stdin.buffer.read()
    if not data.strip():
        return
    answers = solve_batch(data)
    sys.stdout.write(answers)
    try:
        output_dir = pathlib.Path("/output")
        output_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(output_dir, 0o755)
        target = output_dir / "entry.txt"
        target.write_text(answers, encoding="utf-8")
        os.chmod(target, 0o644)
    except OSError:
        pass


if __name__ == "__main__":
    main()

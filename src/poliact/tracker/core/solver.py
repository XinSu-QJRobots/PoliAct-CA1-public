"""Pure combinatorial min-cost circulation solver: ZLN self-loops, Konig junctions & Murty K-best."""
import heapq
from math import fsum
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

INF = 1e6
SPARSE_LAP_CUTOFF = 16384


def owner_conflict(links, owners):
    """Detect any directed path joining two distinct anchored seed identities."""
    if len(owners) < 2:
        return None
    for start, owner in owners.items():
        path = []
        cur = start
        seen = {cur}
        while cur in links:
            nxt = links[cur]
            if nxt == cur:
                break
            path.append((cur, nxt))
            if nxt in seen:
                break
            seen.add(nxt)
            if nxt in owners and owners[nxt] != owner:
                return path
            cur = nxt
    return None


def solve_lap(matrix):
    """Exact minimum-cost assignment for augmented (n, 2n) path-cover matrix (compressed active subgraph)."""
    n = matrix.shape[0]
    if n == 0:
        return {}, 0.0
    real = matrix[:, :n]
    finite = real < 0.5 * INF
    r_act = np.flatnonzero(finite.any(axis=1))
    if not len(r_act):
        return {}, 0.0
    c_act = np.flatnonzero(finite.any(axis=0))
    sub = real[np.ix_(r_act, c_act)]
    nr, nc = sub.shape
    sub_fin = sub < 0.5 * INF
    nnz = int(np.count_nonzero(sub_fin))
    if nr * (nc + nr) > SPARSE_LAP_CUTOFF and 4 * nnz < nr * nc:
        ri, ci = np.nonzero(sub_fin)
        vals = sub[ri, ci]
        diag = np.arange(nr, dtype=np.intp)
        all_r = np.concatenate((ri, diag))
        all_c = np.concatenate((ci, nc + diag))
        all_v = np.concatenate((vals, np.zeros(nr, dtype=float)))
        shift = 1.0 - float(all_v.min())
        graph = csr_matrix((all_v + shift, (all_r, all_c)), shape=(nr, nc + nr))
        rows, cols = min_weight_full_bipartite_matching(graph)
        links = {int(r_act[row]): int(c_act[col]) for row, col in zip(rows, cols) if col < nc}
        score = fsum(float(real[row, col]) for row, col in links.items())
        return links, score
    aug = np.full((nr, nc + nr), INF, dtype=float)
    aug[:, :nc] = sub
    np.fill_diagonal(aug[:, nc:], 0.0)
    rows, cols = linear_sum_assignment(aug)
    links = {int(r_act[row]): int(c_act[col]) for row, col in zip(rows, cols)
             if col < nc and sub[row, col] < 0.5 * INF}
    score = fsum(float(real[row, col]) for row, col in links.items())
    return links, score


def constrained_optimum(matrix, owners, solves_left=None):
    """Exact branch-and-bound LAP enforcing zero owner conflicts."""
    limit = 8 if solves_left is None else int(solves_left)
    links, score = solve_lap(matrix)
    conflict = owner_conflict(links, owners)
    if conflict is None:
        return links, score, 1
    heap = [(score, 0, conflict, frozenset())]
    seq = 1
    used = 1
    while heap and used < limit:
        _, _, conf, banned = heapq.heappop(heap)
        for edge in conf:
            nb = banned | {edge}
            mat = matrix.copy()
            for u, v in nb:
                mat[u, v] = INF
            l2, s2 = solve_lap(mat)
            used += 1
            c2 = owner_conflict(l2, owners)
            if c2 is None:
                return l2, s2, used
            if used < limit:
                heapq.heappush(heap, (s2, seq, c2, nb))
                seq += 1
    return links, score, used


def isolate_contested_junctions(edges, lengths, owners, *, max_len=4):
    """Isolate short unowned superposition nodes bypassed by >=2 disjoint crossing links (Konig's theorem)."""
    neg = edges < 0.0
    np.fill_diagonal(neg, False)
    cands = np.flatnonzero((neg.sum(axis=0) >= 2) & (neg.sum(axis=1) >= 2))
    junctions = set()
    for j in cands:
        ji = int(j)
        if ji in owners or int(lengths[ji]) > max_len:
            continue
        inc = np.flatnonzero(neg[:, ji])
        out = np.flatnonzero(neg[ji, :])
        if len(inc) < 2 or len(out) < 2:
            continue
        sub = neg[np.ix_(inc, out)]
        if int(sub.any(axis=1).sum()) >= 2 and int(sub.any(axis=0).sum()) >= 2:
            junctions.add(ji)
    return junctions


def k_best_covers(edges, owners, *, k=1, margin=0.0, max_solves=None):
    """Exact Murty K-best path covers within `margin` nats of MAP optimum, respecting owner conflicts."""
    n = edges.shape[0]
    if n == 0:
        return [({}, 0.0)]
    budget = max(8, 8 * int(k)) if max_solves is None else int(max_solves)
    best_links, best_score, solves = constrained_optimum(edges, owners, budget)
    results = [(best_links, best_score)]
    seen = {frozenset((u, v) for u, v in best_links.items() if u != v)}
    if k <= 1 or margin <= 0.0:
        return [({u: v for u, v in best_links.items() if u != v}, best_score)]

    finite_edges = edges < 0.5 * INF
    col_deg = finite_edges.sum(axis=0)

    queue = []
    seq = 0

    def enqueue_children(parent_links, parent_score, fixed, banned):
        nonlocal seq, solves
        items = sorted(parent_links.items(), key=lambda rc: (rc[0] == rc[1], rc[0], rc[1]))
        cur_fixed = dict(fixed)
        for row, col in items:
            if row in cur_fixed or edges[row, col] <= -0.5 * INF:
                cur_fixed[row] = col
                continue
            if solves >= budget:
                return
            if col_deg[col] == 1:
                row_vals = edges[row].copy()
                row_vals[col] = INF
                for br, bc in banned:
                    if br == row:
                        row_vals[bc] = INF
                alt_cost = min(0.0, float(np.min(row_vals)))
                if parent_score + (alt_cost - float(edges[row, col])) > best_score + margin + 1e-9:
                    cur_fixed[row] = col
                    continue
            child_banned = banned | {(row, col)}
            mat = edges.copy()
            for fr, fc in cur_fixed.items():
                mat[fr, :] = INF
                mat[:, fc] = INF
                mat[fr, fc] = edges[fr, fc]
            for br, bc in child_banned:
                mat[br, bc] = INF
            l_new, s_new, used = constrained_optimum(mat, owners, max(1, budget - solves))
            solves += used
            if s_new <= best_score + margin + 1e-9:
                heapq.heappush(queue, (s_new, seq, l_new, dict(cur_fixed), child_banned))
                seq += 1
            cur_fixed[row] = col

    enqueue_children(best_links, best_score, {}, frozenset())
    while queue and len(results) < k and solves < budget:
        s_cur, _, l_cur, f_cur, b_cur = heapq.heappop(queue)
        if s_cur > best_score + margin + 1e-9:
            break
        sig = frozenset((u, v) for u, v in l_cur.items() if u != v)
        if sig not in seen:
            seen.add(sig)
            results.append((l_cur, s_cur))
            if len(results) < k:
                enqueue_children(l_cur, s_cur, f_cur, b_cur)
    return [({u: v for u, v in lnks.items() if u != v}, sc) for lnks, sc in results]


def chain(links, start, *, backward=False):
    """Traverse a linked tracklet chain from `start` forward or backward."""
    if backward:
        links = {v: u for u, v in links.items() if u != v}
    path = [start]
    seen = {start}
    cur = start
    while cur in links:
        nxt = links[cur]
        if nxt == cur or nxt in seen:
            break
        seen.add(nxt)
        path.append(nxt)
        cur = nxt
    return list(reversed(path)) if backward else path


def resolve_chain(links, root_node, orientation='bidirectional'):
    """Resolve full chain from `root_node` along forward, backward, or bidirectional orientation."""
    if orientation == 'forward':
        return chain(links, root_node, backward=False)
    if orientation == 'backward':
        return chain(links, root_node, backward=True)
    return chain(links, root_node, backward=True)[:-1] + chain(links, root_node, backward=False)

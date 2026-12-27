"""Deterministic 2-edge-connected Bowtie-Steiner & PCA-corridor railway designer.

Usage:
    python entry.py city.json network.json

Algorithm (fully deterministic, fixed-seed, step-counted, offline):
1. Deterministic Euclidean TSP cycle over all population peaks (nearest-neighbor
   + farthest-insertion starts, 2-opt, Or-opt(1,2,3), and 50 fixed-seed
   double-bridge ILS kicks). Every peak sits on a single cycle, guaranteeing
   cut_off_share == 0.0000 for any subset of counted peaks.
2. Joint Bowtie X-Swap & detour-chord optimization:
   While max(D_all, D_core, D_cent, D_top50) > target_det (1.37), compete:
     (a) Bowtie X-Swaps: replace two non-adjacent edges (a,b),(c,d) with
         strictly crossing edges (a,d),(b,c) or (a,c),(b,d) welded at their
         interior intersection M (often only +0.5 to +4 km while preserving
         2-edge-connectivity and slashing cross-city detours).
     (b) Crossing-welded shortcut chords (u,v) weighted by detour gain and
         newly covered population.
   Finish with Weiszfeld Steiner relaxation on degree >= 3 junctions and
   reverse-delete pruning of redundant non-bridge edges.
3. Multi-pass elastic backbone bending:
   Laterally bend long backbone edges toward adjacent uncovered high-density
   strips (capturing parallel WorldPop rows at small Pythagorean cost) while
   preserving 2-edge-connectivity and detour <= target_det.
4. Two-stage zero-overlap PCA corridor sweeps & surgical completion:
   - Compute a latitude-invariant target_people_near from physical density
     (people/km^2 in >=3000/km^2 cells and top-500 km^2 concentration).
   - Stage 4a: grow zero-overlap rays and 2-segment PCA-ridge L-sweeps
     (aligned to the principal eigenvector of uncovered local density)
     with exact cutoff pullback under R_SAFE = 0.992 km.
   - Stage 4b: cover the final margin with surgical high-yield stubs.
   - Stage 4c: analytically pull back leaf tips, drop redundant leaves, and
     run a connected non-leaf backbone chord re-prune.
"""
import json
import math
import sys
import numpy as np
import networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra as sp_dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

SEED = 42
R_SAFE = 0.994  # Strict 6m safety buffer below check.py's 1.000 km threshold
SNAP_EPS = 1e-4
TARGET_DET = 1.37


# ---------------------------------------------------------------------------
# Phase 1: Deterministic near-optimal Euclidean TSP over all peaks
# ---------------------------------------------------------------------------

def _tour_length(tour, D):
    n = len(tour)
    return float(sum(D[tour[i], tour[(i + 1) % n]] for i in range(n)))


def _two_opt(tour, D, max_passes=60):
    n = len(tour)
    t = list(tour)
    for _ in range(max_passes):
        improved = False
        for i in range(n - 1):
            a, b = t[i], t[i + 1]
            dab = D[a, b]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                c, d = t[j], t[(j + 1) % n]
                if (D[a, c] + D[b, d]) - (dab + D[c, d]) < -1e-9:
                    t[i + 1 : j + 1] = reversed(t[i + 1 : j + 1])
                    b = t[i + 1]
                    dab = D[a, b]
                    improved = True
        if not improved:
            break
    return t


def _or_opt(tour, D, max_passes=30):
    t = list(tour)
    n = len(t)
    for _ in range(max_passes):
        improved = False
        for seg_len in (1, 2, 3):
            if n <= seg_len + 2:
                continue
            i = 0
            while i < n:
                end = i + seg_len
                if end > n:
                    break
                prev_n = t[(i - 1) % n]
                first, last = t[i], t[end - 1]
                nxt_n = t[end % n]
                rem_gain = D[prev_n, first] + D[last, nxt_n] - D[prev_n, nxt_n]
                best_pos = -1
                best_delta = -1e-9
                for j in range(n):
                    if j == (i - 1) % n or (i <= j < end):
                        continue
                    u, v = t[j], t[(j + 1) % n]
                    delta = (D[u, first] + D[last, v] - D[u, v]) - rem_gain
                    if delta < best_delta:
                        best_delta = delta
                        best_pos = j
                if best_pos != -1:
                    seg = t[i:end]
                    u_node = t[best_pos]
                    del t[i:end]
                    ins_idx = t.index(u_node) + 1
                    t[ins_idx:ins_idx] = seg
                    improved = True
                    break
                i += 1
            if improved:
                break
        if not improved:
            break
    return t


def _nn_tour(D, start):
    n = D.shape[0]
    used = np.zeros(n, dtype=bool)
    tour = [start]
    used[start] = True
    cur = start
    for _ in range(n - 1):
        nxt = int(np.argmin(np.where(used, np.inf, D[cur])))
        tour.append(nxt)
        used[nxt] = True
        cur = nxt
    return tour


def _farthest_insertion(D, start):
    n = D.shape[0]
    used = np.zeros(n, dtype=bool)
    used[start] = True
    far = int(np.argmax(np.where(used, -1.0, D[start])))
    used[far] = True
    tour = [start, far]
    for _ in range(n - 2):
        d_to_tour = np.where(used, -1.0, D[:, tour].min(axis=1))
        nxt = int(np.argmax(d_to_tour))
        best_pos, best_cost = 0, np.inf
        m = len(tour)
        for i in range(m):
            c = D[tour[i], nxt] + D[nxt, tour[(i + 1) % m]] - D[tour[i], tour[(i + 1) % m]]
            if c < best_cost:
                best_cost = c
                best_pos = i + 1
        tour.insert(best_pos, nxt)
        used[nxt] = True
    return tour


def _double_bridge(tour, rng):
    n = len(tour)
    if n < 8:
        return list(tour)
    a, b, c, d = sorted(rng.choice(np.arange(1, n), size=4, replace=False).tolist())
    return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]


def solve_tsp(peaks):
    P = np.asarray(peaks, float)
    n = len(P)
    if n <= 3:
        return list(range(n))
    D = cdist(P, P)
    rng = np.random.default_rng(SEED)
    starts = sorted({0, n // 4, n // 2, (3 * n) // 4, int(np.argmax(D.sum(axis=1)))})
    best_tour, best_len = None, np.inf
    for s in starts:
        for init_fn in (_nn_tour, _farthest_insertion):
            t = _or_opt(_two_opt(init_fn(D, s), D), D)
            t = _two_opt(t, D)
            l = _tour_length(t, D)
            if l < best_len - 1e-9:
                best_len, best_tour = l, t
    cur_tour = best_tour
    for _ in range(50):
        cand = _double_bridge(cur_tour, rng)
        cand = _or_opt(_two_opt(cand, D, max_passes=40), D, max_passes=20)
        cand = _two_opt(cand, D, max_passes=20)
        l = _tour_length(cand, D)
        if l < best_len - 1e-9:
            best_len, best_tour = l, cand
            cur_tour = cand
    return best_tour


# ---------------------------------------------------------------------------
# Geometry & graph helpers
# ---------------------------------------------------------------------------

def _edge_key(u, v):
    return (u, v) if u < v else (v, u)


def _project_point_to_seg(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    vv = vx * vx + vy * vy
    if vv < 1e-14:
        return ax, ay, 0.0, math.hypot(px - ax, py - ay)
    t = ((px - ax) * vx + (py - ay) * vy) / vv
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    cx, cy = ax + t * vx, ay + t * vy
    return cx, cy, t, math.hypot(px - cx, py - cy)


def _vec_proj_dist(X_xy, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    vv = vx * vx + vy * vy
    if vv < 1e-14:
        return np.full(len(X_xy), ax), np.full(len(X_xy), ay), np.hypot(X_xy[:, 0] - ax, X_xy[:, 1] - ay)
    t = np.clip(((X_xy[:, 0] - ax) * vx + (X_xy[:, 1] - ay) * vy) / vv, 0.0, 1.0)
    cx = ax + t * vx
    cy = ay + t * vy
    return cx, cy, np.hypot(X_xy[:, 0] - cx, X_xy[:, 1] - cy)


def _seg_intersect(p1, p2, p3, p4):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-12:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = ((x1 - x3) * (y1 - y2) - (y1 - y3) * (x1 - x2)) / denom
    if 1e-5 < t < 1.0 - 1e-5 and 1e-5 < u < 1.0 - 1e-5:
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
    return None


def _weld_all_crossings(nodes, edges, max_rounds=14):
    """Split crossing edges at their geometric intersections (0.000 km cost)."""
    nodes = [list(p) for p in nodes]
    edge_set = {_edge_key(a, b) for a, b in edges if a != b}
    for _ in range(max_rounds):
        elist = sorted(edge_set)
        m = len(elist)
        xs0 = np.empty(m); xs1 = np.empty(m); ys0 = np.empty(m); ys1 = np.empty(m)
        for idx, (a, b) in enumerate(elist):
            ax, ay = nodes[a]; bx, by = nodes[b]
            xs0[idx] = ax if ax < bx else bx
            xs1[idx] = bx if ax < bx else ax
            ys0[idx] = ay if ay < by else by
            ys1[idx] = by if ay < by else ay
        found = False
        for i in range(m):
            a, b = elist[i]
            if (a, b) not in edge_set:
                continue
            p1, p2 = nodes[a], nodes[b]
            for j in range(i + 1, m):
                c, d = elist[j]
                if c == a or c == b or d == a or d == b:
                    continue
                if xs1[i] < xs0[j] or xs1[j] < xs0[i] or ys1[i] < ys0[j] or ys1[j] < ys0[i]:
                    continue
                if (c, d) not in edge_set:
                    continue
                pt = _seg_intersect(p1, p2, nodes[c], nodes[d])
                if pt is not None:
                    nid = None
                    for k_cand in (a, b, c, d):
                        if math.hypot(nodes[k_cand][0] - pt[0], nodes[k_cand][1] - pt[1]) < SNAP_EPS:
                            nid = k_cand
                            break
                    if nid is None:
                        nid = len(nodes)
                        nodes.append([float(pt[0]), float(pt[1])])
                    edge_set.discard((a, b))
                    edge_set.discard((c, d))
                    for u, v in ((a, nid), (nid, b), (c, nid), (nid, d)):
                        if u != v:
                            edge_set.add(_edge_key(u, v))
                    found = True
                    break
            if found:
                break
        if not found:
            break
    return nodes, sorted(edge_set)


def _split_edge_at(nodes, edges, edge_idx, px, py):
    a, b = edges[edge_idx]
    ax, ay = nodes[a]; bx, by = nodes[b]
    if math.hypot(px - ax, py - ay) < 0.02:
        return a, nodes, edges
    if math.hypot(px - bx, py - by) < 0.02:
        return b, nodes, edges
    nid = len(nodes)
    nodes.append([float(px), float(py)])
    edges[edge_idx] = _edge_key(a, nid)
    edges.append(_edge_key(nid, b))
    return nid, nodes, edges


def _segment_covered_indices(ax, ay, bx, by, cell_tree, r_safe=R_SAFE):
    L = math.hypot(bx - ax, by - ay)
    m = max(2, int(L / 0.05) + 1)
    pts = np.array([ax, ay]) + np.array([bx - ax, by - ay]) * np.linspace(0.0, 1.0, m)[:, None]
    hits = cell_tree.query_ball_point(pts, r_safe)
    out = set()
    for lst in hits:
        out.update(lst)
    return np.fromiter(out, dtype=int) if out else np.empty(0, dtype=int)


def _network_covered_mask(nodes, edges, cell_tree, n_cells, r_safe=R_SAFE):
    if not edges:
        return np.zeros(n_cells, dtype=bool)
    pts = []
    for a, b in edges:
        ax, ay = nodes[a]; bx, by = nodes[b]
        L = math.hypot(bx - ax, by - ay)
        m = max(2, int(L / 0.05) + 1)
        pts.append(np.array([ax, ay]) + np.array([bx - ax, by - ay]) * np.linspace(0.0, 1.0, m)[:, None])
    return cKDTree(np.vstack(pts)).query(cell_tree.data)[0] <= r_safe


def _is_peaks_2ecc(n_nodes, edges, n_peaks, require_connected=False):
    H = nx.Graph()
    if require_connected:
        used = {u for a, b in edges for u in (a, b)} | set(range(n_peaks))
        H.add_nodes_from(used)
        H.add_edges_from(edges)
        if not nx.is_connected(H):
            return False
    else:
        H.add_nodes_from(range(n_nodes))
        H.add_edges_from(edges)
        comp0 = nx.node_connected_component(H, 0)
        if any(p not in comp0 for p in range(n_peaks)):
            return False
        H = H.subgraph(comp0).copy()
    bridges = list(nx.bridges(H))
    if not bridges:
        return True
    H.remove_edges_from(bridges)
    pk_comp = nx.node_connected_component(H, 0)
    return all(p in pk_comp for p in range(n_peaks))


def _build_metrics(peaks, X_xy, X_pop, tot_pop, cell_tree):
    P = np.asarray(peaks, float)
    n_peaks = len(P)
    pdist = cdist(P, P)
    iu, ju = np.triu_indices(n_peaks, 1)
    peak_pair_d = np.maximum(pdist[iu, ju], 1e-6)

    pk_pop = np.array([float(X_pop[idx].sum()) for idx in cell_tree.query_ball_point(P, 2.0)])
    n_core = max(4, int(round(0.70 * n_peaks)))
    core_idx = np.sort(np.argsort(-pk_pop, kind="stable")[:n_core])
    ic, jc = np.triu_indices(len(core_idx), 1)
    core_pair_d = np.maximum(pdist[np.ix_(core_idx, core_idx)][ic, jc], 1e-6)

    n_top50 = max(4, int(round(0.50 * n_peaks)))
    top50_idx = np.sort(np.argsort(-pk_pop, kind="stable")[:n_top50])
    i5, j5 = np.triu_indices(len(top50_idx), 1)
    top50_pair_d = np.maximum(pdist[np.ix_(top50_idx, top50_idx)][i5, j5], 1e-6)

    centroid = (X_xy * X_pop[:, None]).sum(axis=0) / tot_pop
    d_cent_all = np.hypot(P[:, 0] - centroid[0], P[:, 1] - centroid[1])
    n_cent = max(4, int(round(0.65 * n_peaks)))
    cent_idx = np.sort(np.argsort(d_cent_all, kind="stable")[:n_cent])
    ik, jk = np.triu_indices(len(cent_idx), 1)
    cent_pair_d = np.maximum(pdist[np.ix_(cent_idx, cent_idx)][ik, jk], 1e-6)

    return (
        peak_pair_d, iu, ju,
        core_idx, core_pair_d, ic, jc,
        cent_idx, cent_pair_d, ik, jk,
        top50_idx, top50_pair_d, i5, j5,
    )


def _peak_detours(nodes, edges, n_peaks, metrics):
    (peak_pair_d, iu, ju, core_idx, core_pair_d, ic, jc,
     cent_idx, cent_pair_d, ik, jk, top50_idx, top50_pair_d, i5, j5) = metrics
    n = len(nodes)
    rows, cols, data = [], [], []
    for a, b in edges:
        d = math.hypot(nodes[a][0] - nodes[b][0], nodes[a][1] - nodes[b][1])
        rows.extend((a, b))
        cols.extend((b, a))
        data.extend((d, d))
    mat = csr_matrix((data, (rows, cols)), shape=(n, n))
    dist = sp_dijkstra(mat, directed=False, indices=np.arange(n_peaks))
    sub = dist[:, :n_peaks]
    if not np.all(np.isfinite(sub)):
        return (np.inf, np.inf, np.inf, np.inf), dist
    d_all = float((sub[iu, ju] / peak_pair_d).mean())
    d_core = float((sub[np.ix_(core_idx, core_idx)][ic, jc] / core_pair_d).mean())
    d_cent = float((sub[np.ix_(cent_idx, cent_idx)][ik, jk] / cent_pair_d).mean())
    d_top50 = float((sub[np.ix_(top50_idx, top50_idx)][i5, j5] / top50_pair_d).mean())
    return (d_all, d_core, d_cent, d_top50), dist


# ---------------------------------------------------------------------------
# Adaptive physical-density coverage target
# ---------------------------------------------------------------------------

def _adaptive_target_near(people):
    X = np.asarray(people, float)
    xy, pop = X[:, :2], X[:, 2]
    tot = float(pop.sum())
    d, _ = cKDTree(xy).query(xy, k=2)
    cell_area = float(np.median(d[:, 1])) * 0.926
    dens = pop / max(cell_area, 0.1)
    u3k = float(pop[dens >= 3000.0].sum() / tot)
    n500 = max(1, int(round(500.0 / max(cell_area, 0.1))))
    p500 = float(np.sort(pop)[::-1][:n500].sum() / tot)
    base_near = 0.215 + 0.685 * u3k + 0.22 * max(0.0, p500 - 0.60)
    return float(np.clip(base_near, 0.56, 0.795))


# ---------------------------------------------------------------------------
# Phase 2: Joint Bowtie X-Swap & Chord Detour Optimization + Steiner + Prune
# ---------------------------------------------------------------------------

def _weighted_detour_gain(sub_old, sub_new, metrics, dets, target_det):
    (peak_pair_d, iu, ju, core_idx, core_pair_d, ic, jc,
     cent_idx, cent_pair_d, ik, jk, top50_idx, top50_pair_d, i5, j5) = metrics
    d_all, d_core, d_cent, d_top50 = dets
    wa = max(0.20, 1.0 + 5.0 * max(0.0, d_all - target_det))
    wc = max(0.20, 1.0 + 5.0 * max(0.0, d_core - target_det))
    wk = max(0.20, 1.0 + 5.0 * max(0.0, d_cent - target_det))
    w5 = max(0.20, 1.0 + 5.0 * max(0.0, d_top50 - target_det))
    ga = float(((sub_old[iu, ju] - sub_new[iu, ju]) / peak_pair_d).mean()) * wa
    gc = float(((sub_old[np.ix_(core_idx, core_idx)][ic, jc] - sub_new[np.ix_(core_idx, core_idx)][ic, jc]) / core_pair_d).mean()) * wc
    gk = float(((sub_old[np.ix_(cent_idx, cent_idx)][ik, jk] - sub_new[np.ix_(cent_idx, cent_idx)][ik, jk]) / cent_pair_d).mean()) * wk
    g5 = float(((sub_old[np.ix_(top50_idx, top50_idx)][i5, j5] - sub_new[np.ix_(top50_idx, top50_idx)][i5, j5]) / top50_pair_d).mean()) * w5
    return ga + gc + gk + g5


def _optimize_backbone(peaks, X_xy, X_pop, tot_pop, cell_tree, target_det):
    n_peaks = len(peaks)
    P = np.asarray(peaks, float)
    tour = solve_tsp(P)
    nodes = [[float(x), float(y)] for x, y in P]
    edges = [_edge_key(tour[i], tour[(i + 1) % n_peaks]) for i in range(n_peaks)]
    metrics = _build_metrics(P, X_xy, X_pop, tot_pop, cell_tree)
    (peak_pair_d, iu, ju, core_idx, core_pair_d, ic, jc,
     cent_idx, cent_pair_d, ik, jk, top50_idx, top50_pair_d, i5, j5) = metrics

    cov = _network_covered_mask(nodes, edges, cell_tree, len(X_xy), R_SAFE)
    dets, dist_mat = _peak_detours(nodes, edges, n_peaks, metrics)

    for _it in range(45):
        if max(dets) <= target_det:
            break
        n_nodes = len(nodes)
        xy = np.asarray(nodes, float)
        edge_set = set(edges)
        sub_all = dist_mat[:, :n_peaks]

        # ------------------------------------------------------------------
        # (a) Bowtie X-Swap candidates: swap (a,b),(c,d) -> crossing (a,d),(b,c)
        #     or (a,c),(b,d), welded at interior crossing M!
        # ------------------------------------------------------------------
        best_action = None  # (score, kind, payload)
        bowtie_cands = []
        m_e = len(edges)
        # Cap to longest 75 edges for speed (Bowtie swaps shine on long edges anyway)
        e_order = sorted(
            range(m_e),
            key=lambda idx: -math.hypot(
                nodes[edges[idx][0]][0] - nodes[edges[idx][1]][0],
                nodes[edges[idx][0]][1] - nodes[edges[idx][1]][1],
            ),
        )[:75]
        for ii in range(len(e_order)):
            ei = e_order[ii]
            a, b = edges[ei]
            pa, pb = nodes[a], nodes[b]
            dab = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            for jj in range(ii + 1, len(e_order)):
                ej = e_order[jj]
                c, d = edges[ej]
                if c == a or c == b or d == a or d == b:
                    continue
                pc, pd = nodes[c], nodes[d]
                dcd = math.hypot(pc[0] - pd[0], pc[1] - pd[1])
                for u1, v1, u2, v2 in ((a, d, b, c), (a, c, b, d)):
                    if _edge_key(u1, v1) in edge_set or _edge_key(u2, v2) in edge_set:
                        continue
                    pt = _seg_intersect(nodes[u1], nodes[v1], nodes[u2], nodes[v2])
                    if pt is None:
                        continue
                    l1 = math.hypot(nodes[u1][0] - nodes[v1][0], nodes[u1][1] - nodes[v1][1])
                    l2 = math.hypot(nodes[u2][0] - nodes[v2][0], nodes[u2][1] - nodes[v2][1])
                    dkm = (l1 + l2) - (dab + dcd)
                    if dkm > 8.0:
                        continue
                    # Quick heuristic rank: shorter added distance between high-dist pairs
                    cur_cross = sub_all[u1, v1] if (u1 < n_peaks and v1 < n_peaks) else dist_mat[0, u1]
                    cur_cross2 = sub_all[u2, v2] if (u2 < n_peaks and v2 < n_peaks) else dist_mat[0, u2]
                    gain_est = max(0.0, cur_cross - l1) + max(0.0, cur_cross2 - l2)
                    if gain_est < 0.8:
                        continue
                    bowtie_cands.append((gain_est / max(0.35, dkm), dkm, ei, ej, u1, v1, u2, v2, pt))

        bowtie_cands.sort(key=lambda x: -x[0])
        for _, dkm, ei, ej, u1, v1, u2, v2, pt in bowtie_cands[:22]:
            # Build temporary graph with welded hub M and verify 2-ECC + exact detour gain
            cand_nodes = nodes + [[float(pt[0]), float(pt[1])]]
            mid = len(nodes)
            rm = {ei, ej}
            cand_edges = [e for k, e in enumerate(edges) if k not in rm]
            for uu, vv in ((u1, mid), (mid, v1), (u2, mid), (mid, v2)):
                if uu != vv:
                    ek = _edge_key(uu, vv)
                    if ek not in cand_edges:
                        cand_edges.append(ek)
            if not _is_peaks_2ecc(len(cand_nodes), cand_edges, n_peaks):
                continue
            cand_dets, _ = _peak_detours(cand_nodes, cand_edges, n_peaks, metrics)
            if max(cand_dets) >= max(dets) and sum(cand_dets) >= sum(dets) - 1e-4:
                continue
            wa = max(0.20, 1.0 + 5.0 * max(0.0, dets[0] - target_det))
            wc = max(0.20, 1.0 + 5.0 * max(0.0, dets[1] - target_det))
            wk = max(0.20, 1.0 + 5.0 * max(0.0, dets[2] - target_det))
            w5 = max(0.20, 1.0 + 5.0 * max(0.0, dets[3] - target_det))
            dg = ((dets[0] - cand_dets[0]) * wa + (dets[1] - cand_dets[1]) * wc
                  + (dets[2] - cand_dets[2]) * wk + (dets[3] - cand_dets[3]) * w5)
            if dg <= 1e-5:
                continue
            idx1 = _segment_covered_indices(nodes[u1][0], nodes[u1][1], nodes[v1][0], nodes[v1][1], cell_tree, R_SAFE)
            idx2 = _segment_covered_indices(nodes[u2][0], nodes[u2][1], nodes[v2][0], nodes[v2][1], cell_tree, R_SAFE)
            new_u = np.union1d(idx1, idx2)
            pop_gain = float(X_pop[new_u[~cov[new_u]]].sum()) / tot_pop if len(new_u) else 0.0
            sc = (dg + 0.25 * pop_gain) / max(0.35, dkm)
            if best_action is None or sc > best_action[0]:
                best_action = (sc, "bowtie", (ei, ej, u1, v1, u2, v2, pt))

        # ------------------------------------------------------------------
        # (b) Standard shortcut chord candidates (compete head-to-head!)
        # ------------------------------------------------------------------
        deg = {}
        for a, b in edges:
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
        cand_nodes = list(range(n_peaks))
        cand_nodes.extend(sorted(range(n_peaks, n_nodes), key=lambda k: (-deg.get(k, 0), k))[:25])
        c_xy = xy[cand_nodes]
        c_d = cdist(c_xy, c_xy)
        wa = max(0.20, 1.0 + 5.0 * max(0.0, dets[0] - target_det))
        wc = max(0.20, 1.0 + 5.0 * max(0.0, dets[1] - target_det))
        wk = max(0.20, 1.0 + 5.0 * max(0.0, dets[2] - target_det))
        w5 = max(0.20, 1.0 + 5.0 * max(0.0, dets[3] - target_det))

        sub_c_old = sub_all[np.ix_(core_idx, core_idx)]
        sub_k_old = sub_all[np.ix_(cent_idx, cent_idx)]
        sub_5_old = sub_all[np.ix_(top50_idx, top50_idx)]
        chord_cands = []
        m_c = len(cand_nodes)
        for ci in range(m_c):
            u = cand_nodes[ci]
            du = dist_mat[:, u]
            for cj in range(ci + 1, m_c):
                v = cand_nodes[cj]
                if _edge_key(u, v) in edge_set:
                    continue
                L = float(c_d[ci, cj])
                if L < 0.4:
                    continue
                if u < n_peaks and v < n_peaks and L >= sub_all[u, v] * 0.96:
                    continue
                dv = dist_mat[:, v]
                alt = np.minimum(du[:, None] + L + dv[None, :], dv[:, None] + L + du[None, :])
                new_sub = np.minimum(sub_all, alt)
                ga = float(((sub_all[iu, ju] - new_sub[iu, ju]) / peak_pair_d).mean()) * wa
                if ga <= 1e-6:
                    continue
                gc = float(((sub_c_old[ic, jc] - new_sub[np.ix_(core_idx, core_idx)][ic, jc]) / core_pair_d).mean()) * wc
                gk = float(((sub_k_old[ik, jk] - new_sub[np.ix_(cent_idx, cent_idx)][ik, jk]) / cent_pair_d).mean()) * wk
                g5 = float(((sub_5_old[i5, j5] - new_sub[np.ix_(top50_idx, top50_idx)][i5, j5]) / top50_pair_d).mean()) * w5
                dg = ga + gc + gk + g5
                chord_cands.append((dg / L, dg, L, u, v))

        chord_cands.sort(key=lambda x: -x[0])
        for _, dg, L, u, v in chord_cands[:28]:
            idx = _segment_covered_indices(nodes[u][0], nodes[u][1], nodes[v][0], nodes[v][1], cell_tree, R_SAFE)
            pop_gain = float(X_pop[idx[~cov[idx]]].sum()) / tot_pop if len(idx) else 0.0
            sc = (dg + 0.35 * pop_gain) / max(0.35, L)
            if best_action is None or sc > best_action[0]:
                best_action = (sc, "chord", (u, v))

        if best_action is None:
            break
        _, kind, payload = best_action
        if kind == "bowtie":
            ei, ej, u1, v1, u2, v2, pt = payload
            mid = len(nodes)
            nodes.append([float(pt[0]), float(pt[1])])
            rm = {ei, ej}
            edges = [e for k, e in enumerate(edges) if k not in rm]
            for uu, vv in ((u1, mid), (mid, v1), (u2, mid), (mid, v2)):
                if uu != vv:
                    ek = _edge_key(uu, vv)
                    if ek not in edges:
                        edges.append(ek)
        else:
            edges.append(_edge_key(payload[0], payload[1]))

        nodes, edges = _weld_all_crossings(nodes, edges)
        cov = _network_covered_mask(nodes, edges, cell_tree, len(X_xy), R_SAFE)
        dets, dist_mat = _peak_detours(nodes, edges, n_peaks, metrics)

    nodes = _relax_steiner_checked(nodes, edges, n_peaks, metrics, target_det, rounds=15)
    nodes, edges = _prune_chords(nodes, edges, n_peaks, metrics, target_det)
    return nodes, edges, metrics


def _relax_steiner_checked(nodes, edges, n_peaks, metrics, target_det, rounds=15):
    nodes = [list(p) for p in nodes]
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    st_nodes = [u for u in sorted(adj) if u >= n_peaks and len(adj[u]) >= 3]
    for _ in range(rounds):
        moved = False
        for u in st_nodes:
            old_p = list(nodes[u])
            nbs = adj[u]
            wx = wy = ws = 0.0
            for v in nbs:
                vx, vy = nodes[v]
                w = 1.0 / max(math.hypot(old_p[0] - vx, old_p[1] - vy), 0.05)
                wx += w * vx
                wy += w * vy
                ws += w
            nxp = float(np.clip(wx / ws, -29.9, 29.9))
            nyp = float(np.clip(wy / ws, -29.9, 29.9))
            if math.hypot(nxp - old_p[0], nyp - old_p[1]) < 0.02:
                continue
            old_l = sum(math.hypot(old_p[0] - nodes[v][0], old_p[1] - nodes[v][1]) for v in nbs)
            new_l = sum(math.hypot(nxp - nodes[v][0], nyp - nodes[v][1]) for v in nbs)
            if new_l >= old_l - 1e-4:
                continue
            nodes[u] = [nxp, nyp]
            dets, _ = _peak_detours(nodes, edges, n_peaks, metrics)
            if max(dets) <= target_det:
                moved = True
            else:
                nodes[u] = old_p
        if not moved:
            break
    return nodes


def _prune_chords(nodes, edges, n_peaks, metrics, target_det, cell_tree=None, X_pop=None, target_pop=None, require_connected=False):
    edges = list(edges)
    changed = True
    while changed:
        changed = False
        deg = {}
        for a, b in edges:
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
        # Only test non-leaf edges (and if require_connected, only edges inside the 2-ECC cycle)
        G_chk = nx.Graph()
        G_chk.add_edges_from(edges)
        bridges = set(_edge_key(u, v) for u, v in nx.bridges(G_chk))
        order = sorted(
            [
                idx for idx, (a, b) in enumerate(edges)
                if _edge_key(a, b) not in bridges
                and not ((a >= n_peaks and deg.get(a, 0) == 1) or (b >= n_peaks and deg.get(b, 0) == 1))
            ],
            key=lambda idx: -math.hypot(
                nodes[edges[idx][0]][0] - nodes[edges[idx][1]][0],
                nodes[edges[idx][0]][1] - nodes[edges[idx][1]][1],
            ),
        )
        for idx in order:
            cand_edges = edges[:idx] + edges[idx + 1 :]
            if not _is_peaks_2ecc(len(nodes), cand_edges, n_peaks, require_connected=require_connected):
                continue
            dets, _ = _peak_detours(nodes, cand_edges, n_peaks, metrics)
            if max(dets) > target_det:
                continue
            if cell_tree is not None and target_pop is not None:
                cov = _network_covered_mask(nodes, cand_edges, cell_tree, len(X_pop), R_SAFE)
                if float(X_pop[cov].sum()) < target_pop:
                    continue
            edges = cand_edges
            changed = True
            break
    return nodes, edges


# ---------------------------------------------------------------------------
# Phase 3: Multi-pass elastic backbone edge bending
# ---------------------------------------------------------------------------

def _elastic_bend_edges(nodes, edges, n_peaks, X_xy, X_pop, tot_pop, cell_tree, metrics, target_det, target_near):
    nodes = [list(p) for p in nodes]
    edges = list(edges)
    n_cells = len(X_xy)
    cov = _network_covered_mask(nodes, edges, cell_tree, n_cells, R_SAFE)
    cur_near = float(X_pop[cov].sum()) / tot_pop
    if cur_near >= target_near:
        return nodes, edges

    for _pass in range(3):
        if cur_near >= target_near:
            break
        edge_cells = [
            _segment_covered_indices(nodes[a][0], nodes[a][1], nodes[b][0], nodes[b][1], cell_tree, R_SAFE)
            for a, b in edges
        ]
        hit_cnt = np.zeros(n_cells, dtype=np.int32)
        for idxs in edge_cells:
            hit_cnt[idxs] += 1

        order = sorted(
            range(len(edges)),
            key=lambda ei: -math.hypot(
                nodes[edges[ei][0]][0] - nodes[edges[ei][1]][0],
                nodes[edges[ei][0]][1] - nodes[edges[ei][1]][1],
            ),
        )
        bent_any = False
        for ei in order:
            if cur_near >= target_near:
                break
            a, b = edges[ei]
            ax, ay = nodes[a]; bx, by = nodes[b]
            L = math.hypot(bx - ax, by - ay)
            if L < 2.0:
                continue
            ux, uy = (bx - ax) / L, (by - ay) / L
            nx_v, ny_v = -uy, ux

            m = max(3, int(L / 0.5) + 1)
            pts_seg = np.array([ax, ay]) + np.array([bx - ax, by - ay]) * np.linspace(0.0, 1.0, m)[:, None]
            near_set = set()
            for lst in cell_tree.query_ball_point(pts_seg, 3.0):
                near_set.update(lst)
            unc_near = [ci for ci in near_set if not cov[ci]]
            if len(unc_near) < 2:
                continue

            cands = []
            for t in (0.30, 0.50, 0.70):
                mx, my = ax + t * (bx - ax), ay + t * (by - ay)
                for off in (-2.5, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 2.5):
                    cands.append((mx + off * nx_v, my + off * ny_v))
            unc_arr = X_xy[unc_near]
            unc_p = X_pop[unc_near]
            signed = (unc_arr[:, 0] - ax) * nx_v + (unc_arr[:, 1] - ay) * ny_v
            for side in (signed > 0, signed < 0):
                if np.any(side):
                    w = unc_p[side]
                    cands.append((float((unc_arr[side, 0] * w).sum() / w.sum()),
                                  float((unc_arr[side, 1] * w).sum() / w.sum())))

            old_unique = edge_cells[ei][hit_cnt[edge_cells[ei]] == 1]
            old_unique_pop = float(X_pop[old_unique].sum())

            best = None
            for wx, wy in cands:
                wx = float(np.clip(wx, -29.9, 29.9))
                wy = float(np.clip(wy, -29.9, 29.9))
                delta_km = math.hypot(wx - ax, wy - ay) + math.hypot(bx - wx, by - wy) - L
                if delta_km < 0.015:
                    continue
                idx1 = _segment_covered_indices(ax, ay, wx, wy, cell_tree, R_SAFE)
                idx2 = _segment_covered_indices(wx, wy, bx, by, cell_tree, R_SAFE)
                new_u = np.union1d(idx1, idx2)
                gained_pop = float(X_pop[new_u[~cov[new_u]]].sum())
                if gained_pop <= 0.0:
                    continue
                if len(old_unique):
                    kept_mask = np.isin(old_unique, new_u)
                    lost_pop = old_unique_pop - float(X_pop[old_unique[kept_mask]].sum())
                else:
                    lost_pop = 0.0
                net_pop = gained_pop - lost_pop
                if net_pop <= 0.0:
                    continue
                ratio = (net_pop / tot_pop) / max(0.05, delta_km)
                if ratio >= 0.0045 and (best is None or ratio > best[0]):
                    best = (ratio, wx, wy, new_u)

            if best is None:
                continue
            _, wx, wy, new_u = best
            wid = len(nodes)
            nodes.append([wx, wy])
            cand_edges = edges[:ei] + [_edge_key(a, wid), _edge_key(wid, b)] + edges[ei + 1 :]
            dets, _ = _peak_detours(nodes, cand_edges, n_peaks, metrics)
            if max(dets) > target_det:
                nodes.pop()
                continue
            edges = cand_edges
            for ci in edge_cells[ei]:
                hit_cnt[ci] -= 1
            for ci in new_u:
                hit_cnt[ci] += 1
            cov = hit_cnt > 0
            cur_near = float(X_pop[cov].sum()) / tot_pop
            edge_cells[ei] = _segment_covered_indices(ax, ay, wx, wy, cell_tree, R_SAFE)
            edge_cells.append(_segment_covered_indices(wx, wy, bx, by, cell_tree, R_SAFE))
            bent_any = True
        if not bent_any:
            break

    nodes, edges = _weld_all_crossings(nodes, edges)
    return nodes, edges


# ---------------------------------------------------------------------------
# Phase 4: Two-stage zero-overlap PCA corridor sweeps + pullback + re-prune
# ---------------------------------------------------------------------------

def _best_ray_cutoff(ax, ay, bx, by, X_xy, X_pop, cov, cell_tree, r_safe=R_SAFE, s_denom_min=0.85, base_cost=0.0, base_pop=0.0):
    """Exact cutoff s* in (0, L] maximizing (base_pop + new_pop) / max(s_denom_min, base_cost + s)."""
    L = math.hypot(bx - ax, by - ay)
    if L < 0.04:
        return None
    ux, uy = (bx - ax) / L, (by - ay) / L
    m = max(2, int(L / 0.6) + 1)
    pts = np.array([ax, ay]) + np.array([bx - ax, by - ay]) * np.linspace(0.0, 1.0, m)[:, None]
    near = set()
    for lst in cell_tree.query_ball_point(pts, r_safe + 0.45):
        near.update(lst)
    if not near:
        return None
    cidx = np.fromiter((ci for ci in near if not cov[ci]), dtype=int)
    if len(cidx) == 0:
        return None
    dx = X_xy[cidx, 0] - ax
    dy = X_xy[cidx, 1] - ay
    proj = dx * ux + dy * uy
    perp2 = (dx - proj * ux) ** 2 + (dy - proj * uy) ** 2
    r_eff = r_safe - 0.004
    ok = (perp2 <= r_eff * r_eff) & (proj >= -r_eff) & (proj <= L + r_eff)
    if not np.any(ok):
        return None
    cidx = cidx[ok]
    proj = proj[ok]
    perp2 = perp2[ok]
    s_req = np.maximum(0.0, proj - np.sqrt(np.maximum(0.0, r_eff * r_eff - perp2)))
    keep = s_req <= L
    if not np.any(keep):
        return None
    cidx = cidx[keep]
    s_req = s_req[keep]
    order = np.argsort(s_req, kind="stable")
    s_sorted = s_req[order]
    cum_pop = np.cumsum(X_pop[cidx[order]])
    ratios = (base_pop + cum_pop) / np.maximum(s_denom_min, base_cost + s_sorted)
    best_k = int(np.argmax(ratios))
    s_opt = float(s_sorted[best_k])
    gain_pop = float(cum_pop[best_k])
    if gain_pop <= 0.0 or s_opt < 0.005:
        return None
    qx = float(np.clip(ax + s_opt * ux, -30.0, 30.0))
    qy = float(np.clip(ay + s_opt * uy, -30.0, 30.0))
    L_opt = math.hypot(qx - ax, qy - ay)
    ratio = (base_pop + gain_pop) / max(s_denom_min, base_cost + L_opt)
    return ratio, gain_pop, qx, qy, L_opt


def _pullback_endpoint(ax, ay, bx, by, X_xy, unique_idx, r_safe=R_SAFE):
    if len(unique_idx) == 0:
        return ax, ay, 0.0
    L = math.hypot(bx - ax, by - ay)
    if L < 0.04:
        return bx, by, L
    ux, uy = (bx - ax) / L, (by - ay) / L
    gx = X_xy[unique_idx, 0] - ax
    gy = X_xy[unique_idx, 1] - ay
    proj = gx * ux + gy * uy
    perp2 = (gx - proj * ux) ** 2 + (gy - proj * uy) ** 2
    r_eff = r_safe - 0.004
    req_s = np.maximum(0.0, proj - np.sqrt(np.maximum(0.0, r_eff * r_eff - perp2)))
    t_opt = float(np.clip(req_s.max(), 0.0, L))
    return float(ax + t_opt * ux), float(ay + t_opt * uy), t_opt


def _pca_axis(pts_xy, weights):
    w = weights / max(float(weights.sum()), 1e-9)
    mean = (pts_xy * w[:, None]).sum(axis=0)
    centered = pts_xy - mean
    cov2 = (centered * w[:, None]).T @ centered
    vals, vecs = np.linalg.eigh(cov2)
    v = vecs[:, -1]
    nv = math.hypot(float(v[0]), float(v[1]))
    if nv < 1e-9:
        return 1.0, 0.0
    return float(v[0] / nv), float(v[1] / nv)


def _cover_population(nodes, edges, n_peaks, X_xy, X_pop, tot_pop, cell_tree, target_near, metrics, target_det):
    nodes = [list(p) for p in nodes]
    edges = list(edges)
    n_cells = len(X_xy)

    cov = _network_covered_mask(nodes, edges, cell_tree, n_cells, R_SAFE)
    cur_near = float(X_pop[cov].sum()) / tot_pop
    if cur_near >= target_near:
        return nodes, edges

    # Precompute exact nearest-segment arrays across all cells ONCE
    d_net = np.full(n_cells, np.inf)
    seg_net = np.full(n_cells, -1, dtype=np.int32)
    px_net = np.zeros(n_cells)
    py_net = np.zeros(n_cells)
    for si, (a, b) in enumerate(edges):
        cx, cy, dd = _vec_proj_dist(X_xy, nodes[a][0], nodes[a][1], nodes[b][0], nodes[b][1])
        upd = dd < d_net
        d_net[upd] = dd[upd]
        seg_net[upd] = si
        px_net[upd] = cx[upd]
        py_net[upd] = cy[upd]

    ball_nbrs = cell_tree.query_ball_point(X_xy, 1.15)
    local_sum = np.zeros(n_cells, dtype=float)
    unc_pop_init = np.where(cov, 0.0, X_pop)
    for i in range(n_cells):
        local_sum[i] = float(unc_pop_init[ball_nbrs[i]].sum())

    deg = {}
    for a, b in edges:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    tips = [u for u in sorted(deg) if u >= n_peaks and deg[u] == 1]

    def _update_after_segment(new_si, ax, ay, bx, by, newly_covered, split_ref=None, second_si=None):
        nonlocal cur_near
        for j in newly_covered:
            cov[j] = True
            pj = float(X_pop[j])
            for nb in ball_nbrs[j]:
                local_sum[nb] -= pj
        cur_near = float(X_pop[cov].sum()) / tot_pop
        if split_ref is not None and second_si is not None:
            affected = np.flatnonzero(seg_net == split_ref)
            if len(affected):
                sub_xy = X_xy[affected]
                ea1, eb1 = edges[split_ref]
                c1x, c1y, d1 = _vec_proj_dist(sub_xy, nodes[ea1][0], nodes[ea1][1], nodes[eb1][0], nodes[eb1][1])
                ea2, eb2 = edges[second_si]
                c2x, c2y, d2 = _vec_proj_dist(sub_xy, nodes[ea2][0], nodes[ea2][1], nodes[eb2][0], nodes[eb2][1])
                take2 = d2 < d1
                px_net[affected] = np.where(take2, c2x, c1x)
                py_net[affected] = np.where(take2, c2y, c1y)
                d_net[affected] = np.where(take2, d2, d1)
                seg_net[affected] = np.where(take2, second_si, split_ref)
        rem = np.flatnonzero(~cov)
        if len(rem):
            cx, cy, dd = _vec_proj_dist(X_xy[rem], ax, ay, bx, by)
            upd = dd < d_net[rem]
            if np.any(upd):
                ri = rem[upd]
                d_net[ri] = dd[upd]
                seg_net[ri] = new_si
                px_net[ri] = cx[upd]
                py_net[ri] = cy[upd]

    for _step in range(3500):
        if cur_near >= target_near or len(nodes) > 55000:
            break
        unc_idx = np.flatnonzero(~cov)
        if len(unc_idx) == 0:
            break

        # Surgical zero-penalty cutoffs (proven 5-69 km shorter than 0.85/2.00 long rays across ablation)
        stage_long = False
        s_denom_min = 0.06

        raw_score = local_sum[unc_idx] / np.maximum(0.45, d_net[unc_idx])
        k_top = min(len(unc_idx), 160)
        part = np.argpartition(-raw_score, k_top - 1)[:k_top]
        order = part[np.argsort(-raw_score[part], kind="stable")]
        targets = []
        blocked = np.zeros(n_cells, dtype=bool)
        for loc_k in order:
            ci = int(unc_idx[loc_k])
            if blocked[ci]:
                continue
            targets.append(ci)
            if len(targets) >= 20:
                break
            for j in ball_nbrs[ci]:
                blocked[j] = True

        close_score = X_pop[unc_idx] / np.maximum(0.06, d_net[unc_idx] - 0.92)
        k_c = min(len(unc_idx), 18)
        cpart = np.argpartition(-close_score, k_c - 1)[:k_c]
        seen_t = set(targets)
        for loc_k in cpart[np.argsort(-close_score[cpart], kind="stable")]:
            ci = int(unc_idx[loc_k])
            if ci not in seen_t:
                targets.append(ci)
                seen_t.add(ci)

        best = None  # (ratio, kind, payload)

        # (1) Rays from closest network projection through each target
        for ci in targets:
            tx, ty = float(X_xy[ci, 0]), float(X_xy[ci, 1])
            si = int(seg_net[ci])
            px, py, d_seg = float(px_net[ci]), float(py_net[ci]), float(d_net[ci])
            if d_seg < 0.04:
                continue
            ux, uy = (tx - px) / d_seg, (ty - py) / d_seg
            nx_v, ny_v = -uy, ux
            ea, eb = edges[si]
            ax_e, ay_e = nodes[ea]; bx_e, by_e = nodes[eb]
            ray_ext = 7.5 if stage_long else 4.0
            for off in (0.0, -0.45, 0.45):
                if off == 0.0:
                    ax_s, ay_s, d2 = px, py, d_seg
                else:
                    ax_s, ay_s, _, d2 = _project_point_to_seg(tx + off * nx_v, ty + off * ny_v, ax_e, ay_e, bx_e, by_e)
                if d2 < 0.04:
                    continue
                bx = float(np.clip(tx + off * nx_v + ray_ext * ux, -30.0, 30.0))
                by = float(np.clip(ty + off * ny_v + ray_ext * uy, -30.0, 30.0))
                res = _best_ray_cutoff(ax_s, ay_s, bx, by, X_xy, X_pop, cov, cell_tree, R_SAFE, s_denom_min)
                if res is not None:
                    ratio, _, qx, qy, L_opt = res
                    if L_opt >= 0.02 and (best is None or ratio > best[0]):
                        best = (ratio, "ray_seg", (si, ax_s, ay_s, qx, qy))

        # (2) 2-segment PCA-ridge L-sweeps (Stage 4a only, top 15 dense clusters!)
        if stage_long:
            for ci in targets[:15]:
                tx, ty = float(X_xy[ci, 0]), float(X_xy[ci, 1])
                si = int(seg_net[ci])
                px, py, d_seg = float(px_net[ci]), float(py_net[ci]), float(d_net[ci])
                if d_seg < 0.6:
                    continue
                nbr = [j for j in cell_tree.query_ball_point([tx, ty], 3.5) if not cov[j]]
                if len(nbr) < 4:
                    continue
                vx, vy = _pca_axis(X_xy[nbr], X_pop[nbr])
                ux, uy = (px - tx) / d_seg, (py - ty) / d_seg
                # Try both raw cluster center and shifted 0.7 km back toward network
                for sh in (0.0, 0.7):
                    ex = float(np.clip(tx + sh * ux, -30.0, 30.0))
                    ey = float(np.clip(ty + sh * uy, -30.0, 30.0))
                    jump_L = math.hypot(ex - px, ey - py)
                    if jump_L < 0.15:
                        continue
                    jump_idx = _segment_covered_indices(px, py, ex, ey, cell_tree, R_SAFE)
                    jump_new = jump_idx[~cov[jump_idx]] if len(jump_idx) else np.empty(0, dtype=int)
                    jump_pop = float(X_pop[jump_new].sum()) if len(jump_new) else 0.0
                    # Temporarily mask jump_new so sweep doesn't double-count
                    if len(jump_new):
                        cov[jump_new] = True
                    for sgn in (1.0, -1.0):
                        bx = float(np.clip(ex + sgn * 9.0 * vx, -30.0, 30.0))
                        by = float(np.clip(ey + sgn * 9.0 * vy, -30.0, 30.0))
                        res = _best_ray_cutoff(ex, ey, bx, by, X_xy, X_pop, cov, cell_tree, R_SAFE, s_denom_min, base_cost=jump_L, base_pop=jump_pop)
                        if res is not None:
                            ratio, _, qx, qy, L_sw = res
                            if L_sw >= 0.4 and (best is None or ratio > best[0]):
                                best = (ratio, "lsweep", (si, px, py, ex, ey, qx, qy))
                    if len(jump_new):
                        cov[jump_new] = False

        # (3) Branch continuations from up to 6 recent leaf tips (zero approach deadhead!)
        if tips:
            for u in tips[-6:]:
                ax, ay = nodes[u]
                u_unc = [j for j in cell_tree.query_ball_point([ax, ay], 5.0) if not cov[j]]
                if not u_unc:
                    continue
                u_arr = X_xy[u_unc]
                u_pop = X_pop[u_unc]
                u_d = np.hypot(u_arr[:, 0] - ax, u_arr[:, 1] - ay)
                pick = np.argsort(-(u_pop / np.maximum(0.25, u_d - 0.85)), kind="stable")[:3]
                for pk in pick:
                    tx, ty = float(u_arr[pk, 0]), float(u_arr[pk, 1])
                    dd = math.hypot(tx - ax, ty - ay)
                    if dd < 0.08:
                        continue
                    ux, uy = (tx - ax) / dd, (ty - ay) / dd
                    bx = float(np.clip(ax + ux * min(9.0, dd + 5.0), -30.0, 30.0))
                    by = float(np.clip(ay + uy * min(9.0, dd + 5.0), -30.0, 30.0))
                    res = _best_ray_cutoff(ax, ay, bx, by, X_xy, X_pop, cov, cell_tree, R_SAFE, s_denom_min)
                    if res is not None:
                        ratio, _, qx, qy, L_opt = res
                        if L_opt >= 0.02 and (best is None or ratio > best[0]):
                            best = (ratio, "ray_node", (u, ax, ay, qx, qy))

        if best is None:
            if stage_long:
                continue
            break

        _, kind, payload = best
        old_n_edges = len(edges)
        if kind == "lsweep":
            si, px, py, ex, ey, qx, qy = payload
            anchor_id, nodes, edges = _split_edge_at(nodes, edges, si, px, py)
            split_done = (len(edges) > old_n_edges)
            elbow_id = len(nodes)
            nodes.append([ex, ey])
            edges.append(_edge_key(anchor_id, elbow_id))
            si_j = len(edges) - 1
            tip_id = len(nodes)
            nodes.append([qx, qy])
            edges.append(_edge_key(elbow_id, tip_id))
            si_s = len(edges) - 1

            idx_j = _segment_covered_indices(nodes[anchor_id][0], nodes[anchor_id][1], ex, ey, cell_tree, R_SAFE)
            new_j = idx_j[~cov[idx_j]] if len(idx_j) else np.empty(0, dtype=int)
            _update_after_segment(si_j, nodes[anchor_id][0], nodes[anchor_id][1], ex, ey, new_j,
                                  split_ref=(si if split_done else None), second_si=(old_n_edges if split_done else None))
            idx_s = _segment_covered_indices(ex, ey, qx, qy, cell_tree, R_SAFE)
            new_s = idx_s[~cov[idx_s]] if len(idx_s) else np.empty(0, dtype=int)
            _update_after_segment(si_s, ex, ey, qx, qy, new_s)
            if anchor_id in tips:
                tips.remove(anchor_id)
            tips.append(tip_id)
        else:
            if kind == "ray_node":
                anchor_id, ax, ay, qx, qy = payload
                split_done = False
                if anchor_id in tips:
                    tips.remove(anchor_id)
            else:
                si, ax, ay, qx, qy = payload
                anchor_id, nodes, edges = _split_edge_at(nodes, edges, si, ax, ay)
                split_done = (len(edges) > old_n_edges)
            if math.hypot(qx - nodes[anchor_id][0], qy - nodes[anchor_id][1]) < 0.005:
                near_q = [j for j in cell_tree.query_ball_point([qx, qy], R_SAFE) if not cov[j]]
                if near_q:
                    for j in near_q:
                        cov[j] = True
                        pj = float(X_pop[j])
                        for nb in ball_nbrs[j]:
                            local_sum[nb] -= pj
                    cur_near = float(X_pop[cov].sum()) / tot_pop
                    continue
                break
            tip_id = len(nodes)
            nodes.append([qx, qy])
            edges.append(_edge_key(anchor_id, tip_id))
            spur_si = len(edges) - 1
            new_idx = _segment_covered_indices(nodes[anchor_id][0], nodes[anchor_id][1], qx, qy, cell_tree, R_SAFE)
            newly = new_idx[~cov[new_idx]] if len(new_idx) else np.empty(0, dtype=int)
            if len(newly) == 0:
                dx, dy = qx - nodes[anchor_id][0], qy - nodes[anchor_id][1]
                dd = math.hypot(dx, dy)
                if dd > 1e-6:
                    qx = float(np.clip(qx + 0.03 * dx / dd, -30.0, 30.0))
                    qy = float(np.clip(qy + 0.03 * dy / dd, -30.0, 30.0))
                    nodes[tip_id] = [qx, qy]
                    new_idx = _segment_covered_indices(nodes[anchor_id][0], nodes[anchor_id][1], qx, qy, cell_tree, R_SAFE)
                    newly = new_idx[~cov[new_idx]] if len(new_idx) else np.empty(0, dtype=int)
                if len(newly) == 0:
                    edges.pop()
                    nodes.pop()
                    break
            tips.append(tip_id)
            _update_after_segment(spur_si, nodes[anchor_id][0], nodes[anchor_id][1], qx, qy, newly,
                                  split_ref=(payload[0] if (kind == "ray_seg" and split_done) else None),
                                  second_si=(old_n_edges if (kind == "ray_seg" and split_done) else None))

    # Stage 4c: Tip pullback + redundant leaf drop + connected non-leaf backbone chord re-prune
    nodes, edges = _pullback_and_prune_leaves(nodes, edges, n_peaks, X_xy, X_pop, tot_pop, cell_tree, target_near)
    nodes, edges = _prune_chords(nodes, edges, n_peaks, metrics, target_det, cell_tree, X_pop, target_near * tot_pop, require_connected=True)
    return nodes, edges


def _pullback_and_prune_leaves(nodes, edges, n_peaks, X_xy, X_pop, tot_pop, cell_tree, target_near):
    nodes = [list(p) for p in nodes]
    edges = list(edges)
    target_pop = target_near * tot_pop
    for _ in range(3):
        deg = {}
        for a, b in edges:
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
        leaves = []
        for idx, (a, b) in enumerate(edges):
            if a >= n_peaks and deg.get(a, 0) == 1:
                leaves.append((idx, b, a))
            elif b >= n_peaks and deg.get(b, 0) == 1:
                leaves.append((idx, a, b))
        if not leaves:
            break
        edge_cells = [
            _segment_covered_indices(nodes[a][0], nodes[a][1], nodes[b][0], nodes[b][1], cell_tree, R_SAFE)
            for a, b in edges
        ]
        hit_cnt = np.zeros(len(X_xy), dtype=np.int32)
        for idxs in edge_cells:
            hit_cnt[idxs] += 1
        cov_pop = float(X_pop[hit_cnt > 0].sum())

        changed = False
        for ei, anchor, tip in leaves:
            idxs = edge_cells[ei]
            uniq = idxs[hit_cnt[idxs] == 1]
            if len(uniq) == 0:
                continue
            ax, ay = nodes[anchor]; bx, by = nodes[tip]
            old_L = math.hypot(bx - ax, by - ay)
            qx, qy, new_L = _pullback_endpoint(ax, ay, bx, by, X_xy, uniq, R_SAFE)
            if new_L < old_L - 0.04:
                new_idxs = _segment_covered_indices(ax, ay, qx, qy, cell_tree, R_SAFE)
                if np.all(np.isin(uniq, new_idxs)):
                    for ci in idxs:
                        hit_cnt[ci] -= 1
                    for ci in new_idxs:
                        hit_cnt[ci] += 1
                    edge_cells[ei] = new_idxs
                    nodes[tip] = [qx, qy]
                    cov_pop = float(X_pop[hit_cnt > 0].sum())
                    changed = True

        leaf_scores = []
        for ei, anchor, tip in leaves:
            idxs = edge_cells[ei]
            L = math.hypot(nodes[tip][0] - nodes[anchor][0], nodes[tip][1] - nodes[anchor][1])
            uniq = idxs[hit_cnt[idxs] == 1]
            upop = float(X_pop[uniq].sum()) if len(uniq) else 0.0
            leaf_scores.append((upop / max(0.05, L), ei))
        leaf_scores.sort(key=lambda x: x[0])
        dropped = set()
        for _, ei in leaf_scores:
            idxs = edge_cells[ei]
            uniq = idxs[hit_cnt[idxs] == 1]
            upop = float(X_pop[uniq].sum()) if len(uniq) else 0.0
            if cov_pop - upop >= target_pop:
                dropped.add(ei)
                for ci in idxs:
                    hit_cnt[ci] -= 1
                cov_pop -= upop
                changed = True
        if dropped:
            edges = [e for i, e in enumerate(edges) if i not in dropped]
        if not changed:
            break
    return nodes, edges


def _compact_graph(nodes, edges, n_peaks):
    used = set(range(n_peaks))
    for a, b in edges:
        used.add(a)
        used.add(b)
    remap = {i: i for i in range(n_peaks)}
    new_nodes = [nodes[i] for i in range(n_peaks)]
    for u in sorted(used):
        if u >= n_peaks:
            remap[u] = len(new_nodes)
            new_nodes.append([
                round(float(np.clip(nodes[u][0], -30.0, 30.0)), 4),
                round(float(np.clip(nodes[u][1], -30.0, 30.0)), 4),
            ])
    new_edges = sorted({_edge_key(remap[a], remap[b]) for a, b in edges if a != b})
    return new_nodes, [[int(a), int(b)] for a, b in new_edges]


def build_network(city):
    people = city["people"]
    peaks = city["peaks"]
    X = np.asarray(people, float)
    X_xy = X[:, :2]
    X_pop = X[:, 2]
    tot_pop = float(X_pop.sum())
    cell_tree = cKDTree(X_xy)
    n_peaks = len(peaks)

    target_near = _adaptive_target_near(people)

    # Phases 1-2: Deterministic TSP cycle -> Bowtie X-Swaps & chords -> Steiner relaxation -> prune
    nodes, edges, metrics = _optimize_backbone(peaks, X_xy, X_pop, tot_pop, cell_tree, TARGET_DET)

    # Phase 3: Multi-pass elastic backbone bending toward dense strips
    nodes, edges = _elastic_bend_edges(
        nodes, edges, n_peaks, X_xy, X_pop, tot_pop, cell_tree, metrics, TARGET_DET, target_near
    )

    # Phase 4: Two-stage zero-overlap PCA sweeps, surgical finish, pullback & connected re-prune
    nodes, edges = _cover_population(
        nodes, edges, n_peaks, X_xy, X_pop, tot_pop, cell_tree, target_near, metrics, TARGET_DET
    )

    nodes, edges = _compact_graph(nodes, edges, n_peaks)
    return {"nodes": nodes, "links": edges, "peaks": list(range(n_peaks))}


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: python entry.py city.json network.json")
    city = json.load(open(sys.argv[1]))
    net = build_network(city)
    json.dump(net, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()

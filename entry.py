"""entry.py — railway from nothing but where people live.

Method (deterministic, no randomness):
 1. minimum spanning tree over the peaks;
 2. add Delaunay edges greedily, each time the edge that cuts mean detour most per km, until detour <= DET_TARGET;
 3. add edges greedily to remove "stranding" bridges (cheapest cycle per bridge-km), until none remain;
 4. add short coverage branches greedily (most newly-covered people per km) until people_near >= NEAR_TARGET;
 5. prune: drop every edge whose removal keeps all three targets.
"""
import json, sys
import numpy as np
import networkx as nx
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist

NEAR_TARGET = 0.75
DET_TARGET = 1.35
CUT_TARGET = 0.002


def seg_pts(p, q, step=0.05):
    d = float(np.hypot(*(q - p)))
    m = max(2, int(d / step) + 1)
    return p + (q - p) * np.linspace(0, 1, m)[:, None]


def evaluate(nodes, edges, people, counted):
    """same measures as the kit: length, people_near, mean detour, cut-off share."""
    nodes = np.asarray(nodes, float)
    n = len(nodes)
    L = np.sqrt(((nodes[:, None] - nodes[None]) ** 2).sum(-1))
    G = nx.Graph(); G.add_nodes_from(range(n))
    for a, b in edges: G.add_edge(a, b, km=float(L[a][b]))
    comp = nx.node_connected_component(G, counted[0])
    if any(c not in comp for c in counted): return {"error": "disconnected"}
    G = G.subgraph(comp).copy()
    length = float(sum(d["km"] for _, _, d in G.edges(data=True)))
    if length <= 0: return {"error": "empty"}
    pts = np.vstack([seg_pts(nodes[a], nodes[b]) for a, b in G.edges()])
    X = np.asarray(people, float)
    near = float(X[cKDTree(pts).query(X[:, :2])[0] <= 1.0, 2].sum() / X[:, 2].sum())
    det = []
    xy = nodes[counted]
    for i in range(len(counted)):
        d = nx.single_source_dijkstra_path_length(G, counted[i], weight="km")
        for j in range(i + 1, len(counted)):
            det.append(d[counted[j]] / float(np.hypot(*(xy[i] - xy[j]))) if np.hypot(*(xy[i] - xy[j])) > 1e-9 else 1.0)
    det = float(np.mean(det))
    H = nx.Graph(); H.add_nodes_from(G); H.add_edges_from(G.edges)
    br = list(nx.bridges(H)); H.remove_edges_from(br)
    part = {u: i for i, cc in enumerate(nx.connected_components(H)) for u in cc}
    T = nx.Graph(); T.add_nodes_from(set(part.values()))
    A = set(counted); held = {}
    for a in A: held[part[a]] = held.get(part[a], 0) + 1
    for u, v in br: T.add_edge(part[u], part[v], km=G[u][v]["km"])
    low = 0.0
    for cc in nx.connected_components(T):
        root = next(iter(cc)); tot = sum(held.get(i, 0) for i in cc)
        par = {ch: pa for pa, ch in nx.dfs_edges(T, root)}
        below = {}
        for u in nx.dfs_postorder_nodes(T, root):
            below[u] = below.get(u, 0) + held.get(u, 0)
            if u in par:
                below[par[u]] = below.get(par[u], 0) + below[u]
                if 0 < below[u] < tot: low += T[u][par[u]]["km"]
    return {"len": length, "near": near, "det": det, "cut": low / length}


def bridge_km(nodes, edges, counted):
    G = nx.Graph(); G.add_nodes_from(range(len(nodes)))
    for a, b in edges: G.add_edge(a, b, km=float(np.hypot(*(np.asarray(nodes[a]) - np.asarray(nodes[b])))))
    br = list(nx.bridges(G))
    if not br: return 0.0
    H = nx.Graph(); H.add_nodes_from(G); H.add_edges_from(G.edges); 
    H.add_edges_from(G.edges); H.remove_edges_from(br)
    part = {u: i for i, cc in enumerate(nx.connected_components(H)) for u in cc}
    T = nx.Graph(); T.add_nodes_from(set(part.values()))
    held = {}
    for a in counted: held[part[a]] = held.get(part[a], 0) + 1
    for u, v in br: T.add_edge(part[u], part[v], km=G[u][v]["km"])
    low = 0.0
    for cc in nx.connected_components(T):
        root = next(iter(cc)); tot = sum(held.get(i, 0) for i in cc)
        par = {ch: pa for pa, ch in nx.dfs_edges(T, root)}
        below = {}
        for u in nx.dfs_postorder_nodes(T, root):
            below[u] = below.get(u, 0) + held.get(u, 0)
            if u in par:
                below[par[u]] = below.get(par[u], 0) + below[u]
                if 0 < below[u] < tot: low += T[u][par[u]]["km"]
    return low


def delaunay_edges(P):
    D = Delaunay(P); es = set()
    for s in D.simplices:
        for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])):
            es.add((int(min(a, b)), int(max(a, b))))
    return sorted(es)


def solve(people, peaks):
    P = np.asarray(peaks, float); n = len(P)
    counted = list(range(n))
    M = minimum_spanning_tree(cdist(P, P)).tocoo()
    edges = [(int(a), int(b)) for a, b in zip(M.row, M.col)]
    nodes = [tuple(p) for p in P]
    cand = [e for e in delaunay_edges(P) if e not in edges and (e[1], e[0]) not in edges]
    m = evaluate(nodes, edges, people, counted)
    # 2. detour
    while m["det"] > DET_TARGET and cand:
        best = None
        for e in cand:
            m2 = evaluate(nodes, edges + [e], people, counted)
            if "error" in m2: continue
            r = (m["det"] - m2["det"]) / float(np.hypot(*(P[e[0]] - P[e[1]])))
            if best is None or r > best[0]: best = (r, e, m2)
        if best is None: break
        edges.append(best[1]); cand.remove(best[1]); m = best[2]
    # 3. bridges
    while True:
        G = nx.Graph(); G.add_nodes_from(range(len(nodes)))
        for a, b in edges: G.add_edge(a, b, km=float(np.hypot(*(np.asarray(nodes[a]) - np.asarray(nodes[b])))))
        br = list(nx.bridges(G))
        if not br: break
        m0 = evaluate(nodes, edges, people, counted)
        if m0["cut"] <= CUT_TARGET: break
        best = None
        base = bridge_km(nodes, edges, counted)
        allpairs = [(i, j) for i in range(len(nodes)) for j in range(i + 1, len(nodes))
                    if (i, j) not in edges and (j, i) not in edges]
        for e in allpairs:
            g = base - bridge_km(nodes, edges + [e], counted)
            if g <= 1e-9: continue
            cost = float(np.hypot(*(np.asarray(nodes[e[0]]) - np.asarray(nodes[e[1]]))))
            r = g / cost
            if best is None or r > best[0]: best = (r, e)
        if best is None: break
        edges.append(best[1])
        cand = [x for x in cand if x != best[1]]
    # 4. coverage
    pts = np.vstack([seg_pts(np.asarray(nodes[a]), np.asarray(nodes[b])) for a, b in edges])
    X = np.asarray(people, float)
    mask = cKDTree(pts).query(X[:, :2])[0] <= 1.0
    cur = X[mask, 2].sum() / X[:, 2].sum()
    while cur < NEAR_TARGET:
        unc = np.where(~mask)[0]
        order = unc[np.argsort(-X[unc, 2], kind="stable")][:60]
        tp = cKDTree(pts); best = None
        for i in order:
            p = X[i, :2]; d, k = tp.query(p); q = pts[k]
            seg = seg_pts(q, p)
            hit = cKDTree(seg).query(X[:, :2])[0] <= 1.0
            gain = float(X[hit & ~mask, 2].sum())
            if gain <= 0: continue
            r = gain / max(float(d), 0.1)
            if best is None or r > best[0]: best = (r, p, q, hit, float(d))
        if best is None: break
        r, p, q, hit, d = best
        k = int(np.argmin([np.hypot(*(np.asarray(nodes[j]) - q)) for j in range(len(nodes))]))
        nodes.append((float(p[0]), float(p[1]))); edges.append((k, len(nodes) - 1))
        pts = np.vstack([pts, seg_pts(np.asarray(nodes[k]), np.asarray(nodes[-1]))])
        mask = mask | hit; cur = float(X[mask, 2].sum() / X[:, 2].sum())
    # 5. prune
    improved = True
    while improved:
        improved = False
        for e in sorted(edges, key=lambda x: -float(np.hypot(*(np.asarray(nodes[x[0]]) - np.asarray(nodes[x[1]]))))):
            trial = [x for x in edges if x != e]
            m2 = evaluate(nodes, trial, people, counted)
            if "error" in m2: continue
            if m2["near"] >= NEAR_TARGET and m2["det"] <= DET_TARGET and m2["cut"] <= CUT_TARGET:
                edges = trial; improved = True
    return {"nodes": [[float(a), float(b)] for a, b in nodes], "links": [[int(a), int(b)] for a, b in edges],
            "peaks": list(range(n))}


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    net = solve(city["people"], city["peaks"])
    json.dump(net, open(sys.argv[2], "w"))

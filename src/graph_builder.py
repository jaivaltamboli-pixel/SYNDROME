import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pymatching
import torch
from torch_geometric.data import Data

from .circuit_dem import DEMTopology


def _run_two_pass_corr_mwpm(
    syndrome: np.ndarray,
    matcher: pymatching.Matching,
    topo: DEMTopology,
) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], float], int]:
    """
    Execute exact 2-pass Bayesian Correlated MWPM for a single syndrome.
    Returns:
        (all_chosen_edges, delta_w_map, corr_pred)
    where `delta_w_map[edge_key] = w_orig - w_new` (>0 when Pass-1 Z-match makes X-edge more likely)
    and `corr_pred` is derived directly from the Pass-2 X-edges (zero tie-breaking mismatch).
    """
    syn_x = syndrome[topo.x_list]
    if not np.any(syn_x):
        return [], {}, 0

    # Pass 1: Decode full syndrome to obtain Z-component matching edges
    p1_edges = matcher.decode_to_edges_array(syndrome)
    chosen_z_edges: List[Tuple[int, int]] = []
    x_updates: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}

    for u, v in p1_edges:
        u_i, v_i = int(u), int(v)
        if u_i not in topo.z_comp_nodes:
            continue
        z_key = (u_i, -1) if v_i == -1 else (min(u_i, v_i), max(u_i, v_i))
        chosen_z_edges.append(z_key)

        corr_map = topo.z_to_x_joint.get(z_key)
        if not corr_map:
            continue
        p_z_tot = topo.edge_prob[z_key]
        for x_key, p_joint in corr_map.items():
            p_cond = min(p_joint / max(p_z_tot, 1e-12), 0.999999)
            x_updates.setdefault(x_key, []).append((p_joint, p_cond))

    delta_w_map: Dict[Tuple[int, int], float] = {}
    modified_keys: List[Tuple[int, int]] = []

    try:
        # Apply Bayesian conditional weight updates in-place on compact X-matcher
        for x_key, pairs in x_updates.items():
            orig_w, fids = topo.x_edge_orig[x_key]
            p_curr = topo.edge_prob[x_key]
            for p_joint, p_cond in pairs:
                denom = max(1.0 - 2.0 * p_joint, 1e-9)
                p_uncorr = min(max((p_curr - p_joint) / denom, 1e-9), 1.0 - 1e-9)
                p_curr = p_uncorr * (1.0 - p_cond) + (1.0 - p_uncorr) * p_cond
            p_curr = min(max(p_curr, 1e-9), 1.0 - 1e-9)
            w_new = math.log((1.0 - p_curr) / p_curr)
            delta_w_map[x_key] = orig_w - w_new

            a, b = x_key
            if b == -1:
                topo.m_x.add_boundary_edge(
                    topo.x_to_compact[a], weight=w_new, fault_ids=fids, merge_strategy="replace"
                )
            else:
                topo.m_x.add_edge(
                    topo.x_to_compact[a],
                    topo.x_to_compact[b],
                    weight=w_new,
                    fault_ids=fids,
                    merge_strategy="replace",
                )
            modified_keys.append(x_key)

        # Pass 2: Decode reweighted X-subgraph and map compact indices back to global IDs
        p2_compact = topo.m_x.decode_to_edges_array(syn_x)
    finally:
        # Always restore original weights in-place
        for x_key in modified_keys:
            orig_w, fids = topo.x_edge_orig[x_key]
            a, b = x_key
            if b == -1:
                topo.m_x.add_boundary_edge(
                    topo.x_to_compact[a], weight=orig_w, fault_ids=fids, merge_strategy="replace"
                )
            else:
                topo.m_x.add_edge(
                    topo.x_to_compact[a],
                    topo.x_to_compact[b],
                    weight=orig_w,
                    fault_ids=fids,
                    merge_strategy="replace",
                )

    chosen_x_edges: List[Tuple[int, int]] = []
    corr_pred = 0
    for u_c, v_c in p2_compact:
        u_c, v_c = int(u_c), int(v_c)
        if v_c == -1:
            g_u = topo.x_list[u_c]
            x_key = (g_u, -1)
        elif u_c == -1:
            g_v = topo.x_list[v_c]
            x_key = (g_v, -1)
        else:
            g_u, g_v = topo.x_list[u_c], topo.x_list[v_c]
            x_key = (min(g_u, g_v), max(g_u, g_v))

        chosen_x_edges.append(x_key)
        _, fids = topo.x_edge_orig[x_key]
        if 0 in fids:
            corr_pred ^= 1

    return chosen_x_edges + chosen_z_edges, delta_w_map, corr_pred


def decode_correlated_mwpm_batch(
    syndromes: np.ndarray,
    matcher: pymatching.Matching,
    topo: DEMTopology,
) -> np.ndarray:
    """Fast batch wrapper for standalone 2-pass Correlated MWPM predictions."""
    n = len(syndromes)
    preds = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        _, _, preds[i] = _run_two_pass_corr_mwpm(syndromes[i], matcher, topo)
    return preds


def run_corr_mwpm_and_build_graph(
    syndrome: np.ndarray,
    matcher: pymatching.Matching,
    topo: DEMTopology,
    true_obs: Optional[int] = None,
) -> Tuple[Optional[Data], int, bool]:
    """
    Run 2-pass Bayesian Correlated MWPM and build the localized SYNDROME PyG graph.
    Returns: (graph_or_None, corr_mwpm_prediction, is_routed)
    """
    lit = np.flatnonzero(syndrome)
    if len(lit) == 0:
        return None, 0, False

    lit_set = {int(d) for d in lit}
    routed = any(topo.is_x_det[d] for d in lit_set)
    if not routed:
        return None, 0, False

    matched_edges, delta_w_map, corr_pred = _run_two_pass_corr_mwpm(syndrome, matcher, topo)

    chosen_pairs = set()
    chosen_boundary = set()
    for u, v in matched_edges:
        if v == -1:
            chosen_boundary.add(u)
        else:
            chosen_pairs.add((u, v))

    # Active nodes: all lit detectors (X + Z) + 1-hop unlit physical bridge nodes
    active_nodes = set(lit_set)
    for d in lit_set:
        for nb in topo.adj.get(d, []):
            active_nodes.add(nb)

    node_list = sorted(active_nodes)
    node_to_idx = {d: i for i, d in enumerate(node_list)}

    # 7-dim Node Features: [x, y, t, is_lit, is_virtual_boundary, is_boundary_capable, is_x_component]
    x_feats = []
    for d in node_list:
        c = topo.coords[d]
        x_feats.append([
            float(c[0]),
            float(c[1]),
            float(c[2]),
            1.0 if d in lit_set else 0.0,
            0.0,
            1.0 if topo.boundary_capable[d] else 0.0,
            1.0 if topo.is_x_det[d] else 0.0,
        ])

    edge_src: List[int] = []
    edge_dst: List[int] = []
    edge_attr: List[List[float]] = []

    def add_undirected(i: int, j: int, feat: List[float]):
        edge_src.extend([i, j])
        edge_dst.extend([j, i])
        edge_attr.extend([feat, feat])

    # 1. Physical DEM edges (6-dim: [w, delta_w, crosses_logical, is_chosen, is_boundary, is_corr])
    for i, u in enumerate(node_list):
        for v in topo.adj.get(u, []):
            if v > u and v in node_to_idx:
                key = (u, v)
                if key in topo.base_edges:
                    w, crosses_log = topo.base_edges[key]
                    dw = delta_w_map.get(key, 0.0)
                    is_chosen = 1.0 if key in chosen_pairs else 0.0
                    add_undirected(
                        i,
                        node_to_idx[v],
                        [w, dw, float(crosses_log), is_chosen, 0.0, 0.0],
                    )

    # 2. Localized virtual boundary nodes & boundary edges
    for u in node_list:
        if u in topo.boundary_edges:
            vb_idx = len(x_feats)
            vb_c = topo.virtual_boundary_coords[u]
            x_feats.append([
                float(vb_c[0]),
                float(vb_c[1]),
                float(vb_c[2]),
                0.0,
                1.0,
                1.0,
                1.0 if topo.is_x_det[u] else 0.0,
            ])
            w, crosses_log = topo.boundary_edges[u]
            dw = delta_w_map.get((u, -1), 0.0)
            is_chosen = 1.0 if u in chosen_boundary else 0.0
            add_undirected(
                node_to_idx[u],
                vb_idx,
                [w, dw, float(crosses_log), is_chosen, 1.0, 0.0],
            )

    # 3. X-Z DEM correlation edges
    seen_corr = set()
    for u in node_list:
        for v, w_corr in topo.xz_corr_edges.get(u, []):
            if v in node_to_idx:
                pair = (min(u, v), max(u, v))
                if pair not in seen_corr:
                    seen_corr.add(pair)
                    add_undirected(
                        node_to_idx[u],
                        node_to_idx[v],
                        [w_corr, 0.0, 0.0, 0.0, 0.0, 1.0],
                    )

    if edge_src:
        edge_index_t = torch.tensor([edge_src, edge_dst], dtype=torch.long)
        edge_attr_t = torch.tensor(edge_attr, dtype=torch.float32)
    else:
        edge_index_t = torch.empty((2, 0), dtype=torch.long)
        edge_attr_t = torch.empty((0, 6), dtype=torch.float32)

    data = Data(
        x=torch.tensor(x_feats, dtype=torch.float32),
        edge_index=edge_index_t,
        edge_attr=edge_attr_t,
    )
    if true_obs is not None:
        data.y = torch.tensor([float(corr_pred != int(true_obs))], dtype=torch.float32)

    return data, corr_pred, True

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pymatching
import stim


@dataclass
class DEMTopology:
    distance: int
    rounds: int
    num_detectors: int
    coords: np.ndarray                                       # (N, 3) normalized (x, y, t)
    is_x_det: np.ndarray                                     # (N,) bool
    x_list: List[int]                                        # sorted X-component detector IDs
    x_to_compact: Dict[int, int]                             # global det_id -> compact X index
    z_comp_nodes: Set[int]                                   # Z-component detector IDs
    boundary_capable: np.ndarray                             # (N,) bool
    virtual_boundary_coords: Dict[int, np.ndarray]           # det_id -> (3,) outward-normal coord
    base_edges: Dict[Tuple[int, int], Tuple[float, bool]]    # (u, v) -> (weight, crosses_logical)
    boundary_edges: Dict[int, Tuple[float, bool]]            # u -> (weight, crosses_logical)
    adj: Dict[int, List[int]]                                # 1-hop physical adjacency
    xz_corr_edges: Dict[int, List[Tuple[int, float]]]        # det_id -> [(partner_det, corr_weight)]
    edge_prob: Dict[Tuple[int, int], float]                  # edge_key -> marginal prob
    x_edge_orig: Dict[Tuple[int, int], Tuple[float, Set[int]]]  # x_edge_key -> (orig_w, fault_ids)
    z_to_x_joint: Dict[Tuple[int, int], Dict[Tuple[int, int], float]]  # z_key -> {x_key: p_joint}
    m_x: pymatching.Matching                                 # compact X-only matcher for fast Pass-2


def build_depolarizing_circuit(
    distance: int,
    total_p: float,
    rounds: Optional[int] = None,
) -> stim.Circuit:
    """
    Build a rotated planar surface code (memory_x) under phenomenological
    isotropic depolarizing noise (p_X = p_Y = p_Z = p_meas = total_p / 3).
    """
    if rounds is None:
        rounds = distance
    p_err = total_p / 3.0
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=0.0,
        before_round_data_depolarization=total_p,
        before_measure_flip_probability=p_err,
        after_reset_flip_probability=p_err,
    )


def build_exact_complementary_gap_matcher(
    m_x: pymatching.Matching,
    num_x_detectors: int,
) -> pymatching.Matching:
    """
    Constructs the exact two-boundary Complementary Gap matcher (B0, B1)
    on the compact X-component graph so ΔW = |W_1 - W_0|.
    """
    b0 = num_x_detectors
    b1 = num_x_detectors + 1
    m_gap = pymatching.Matching()

    for u, v, data in m_x.edges():
        w = float(data["weight"])
        crosses_log = 0 in data.get("fault_ids", set())
        if v is None or v == -1:
            m_gap.add_edge(int(u), b1 if crosses_log else b0, weight=w, merge_strategy="smallest-weight")
        else:
            if crosses_log:
                raise ValueError(
                    f"Bulk edge ({u}, {v}) flips logical observable L0; "
                    "two-boundary Complementary Gap requires L0 flips on boundary edges only."
                )
            m_gap.add_edge(int(u), int(v), weight=w, merge_strategy="smallest-weight")

    return m_gap


def compute_exact_complementary_gap(
    m_gap: pymatching.Matching,
    syndromes: np.ndarray,
    x_list: List[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute exact coset weights (W_0, W_1) and Complementary Gap ΔW = |W_1 - W_0|
    for a batch of full syndromes of shape (N, num_detectors).
    """
    syn_x = np.asarray(syndromes[:, x_list], dtype=np.uint8)
    parity = (np.sum(syn_x, axis=1, keepdims=True) % 2).astype(np.uint8)
    syn_coset_0 = np.hstack([syn_x, parity, np.zeros_like(parity)])
    syn_coset_1 = np.hstack([syn_x, parity ^ 1, np.ones_like(parity)])
    _, w0 = m_gap.decode_batch(syn_coset_0, return_weights=True)
    _, w1 = m_gap.decode_batch(syn_coset_1, return_weights=True)
    return w0, w1, np.abs(w1 - w0)


def build_circuit_and_topology(
    distance: int,
    total_p: float,
    rounds: Optional[int] = None,
    verify: bool = True,
) -> Tuple[stim.Circuit, pymatching.Matching, pymatching.Matching, DEMTopology]:
    """
    Build the Stim circuit, full Vanilla matcher, exact Complementary Gap matcher,
    and complete DEMTopology (including exact Bayesian Z->X correlation tables).
    """
    if rounds is None:
        rounds = distance

    circuit = build_depolarizing_circuit(distance, total_p, rounds=rounds)
    dem = circuit.detector_error_model(decompose_errors=True)
    matcher = pymatching.Matching.from_detector_error_model(dem)
    num_det = circuit.num_detectors

    # 1. Extract detector coordinates and normalize to [0, 1]
    raw_coords = circuit.get_detector_coordinates()
    coords = np.zeros((num_det, 3), dtype=np.float32)
    for d_id, c in raw_coords.items():
        if d_id < num_det:
            coords[d_id, : len(c)] = c[:3]

    max_xy = max(float(coords[:, :2].max()), 1.0)
    max_t = max(float(coords[:, 2].max()), 1.0)
    norm_coords = coords.copy()
    norm_coords[:, 0] /= max_xy
    norm_coords[:, 1] /= max_xy
    norm_coords[:, 2] /= max_t

    # 2. Pull exact merged edge weights and adjacency directly from PyMatching
    base_edges: Dict[Tuple[int, int], Tuple[float, bool]] = {}
    boundary_edges: Dict[int, Tuple[float, bool]] = {}
    adj: Dict[int, List[int]] = defaultdict(list)
    edge_prob: Dict[Tuple[int, int], float] = {}
    log_seed_nodes: Set[int] = set()

    for u, v, data in matcher.edges():
        u_i = int(u)
        w = float(data["weight"])
        p_marg = float(1.0 / (1.0 + math.exp(min(max(w, -50.0), 50.0))))
        fids = set(data.get("fault_ids", set()))
        crosses_log = 0 in fids

        if v is None or v == -1:
            boundary_edges[u_i] = (w, crosses_log)
            edge_prob[(u_i, -1)] = p_marg
            if crosses_log:
                log_seed_nodes.add(u_i)
        else:
            v_i = int(v)
            key = (min(u_i, v_i), max(u_i, v_i))
            base_edges[key] = (w, crosses_log)
            edge_prob[key] = p_marg
            adj[u_i].append(v_i)
            adj[v_i].append(u_i)
            if crosses_log:
                log_seed_nodes.add(u_i)
                log_seed_nodes.add(v_i)

    # 3. Identify X-component detectors exactly via BFS from logical-observable edges
    x_comp_nodes: Set[int] = set(log_seed_nodes)
    queue = deque(log_seed_nodes)
    while queue:
        curr = queue.popleft()
        for nb in adj.get(curr, []):
            if nb not in x_comp_nodes:
                x_comp_nodes.add(nb)
                queue.append(nb)

    is_x_det = np.array([i in x_comp_nodes for i in range(num_det)], dtype=bool)
    x_list = sorted(x_comp_nodes)
    x_to_compact = {d: idx for idx, d in enumerate(x_list)}
    z_comp_nodes = set(range(num_det)) - x_comp_nodes

    # 4. Build compact X-only matcher (`m_x`) for fast in-place Pass-2 reweighting
    m_x = pymatching.Matching()
    x_edge_orig: Dict[Tuple[int, int], Tuple[float, Set[int]]] = {}
    for u, v, data in matcher.edges():
        u_i = int(u)
        w = float(data["weight"])
        fids = set(data.get("fault_ids", set()))
        if v is None or v == -1:
            if u_i in x_comp_nodes:
                x_edge_orig[(u_i, -1)] = (w, fids)
                m_x.add_boundary_edge(
                    x_to_compact[u_i], weight=w, fault_ids=fids, merge_strategy="replace"
                )
        else:
            v_i = int(v)
            if u_i in x_comp_nodes and v_i in x_comp_nodes:
                key = (min(u_i, v_i), max(u_i, v_i))
                x_edge_orig[key] = (w, fids)
                m_x.add_edge(
                    x_to_compact[u_i],
                    x_to_compact[v_i],
                    weight=w,
                    fault_ids=fids,
                    merge_strategy="replace",
                )

    # 5. Extract X-Z correlation edges and exact joint probabilities p(e_X, e_Z) from DEM
    xz_corr_edges: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    z_to_x_joint: Dict[Tuple[int, int], Dict[Tuple[int, int], float]] = {}

    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0 or p >= 0.5:
            continue
        w_corr = float(math.log((1.0 - p) / p))

        components: List[List[int]] = [[]]
        for t in inst.targets_copy():
            if t.is_separator():
                components.append([])
            elif t.is_relative_detector_id():
                components[-1].append(t.val)

        if len(components) < 2:
            continue

        x_keys, z_keys = [], []
        flat_x, flat_z = [], []
        for comp in components:
            if len(comp) == 1:
                k = (comp[0], -1)
            elif len(comp) == 2:
                k = (min(comp[0], comp[1]), max(comp[0], comp[1]))
            else:
                continue

            if comp[0] in x_comp_nodes:
                x_keys.append(k)
                flat_x.extend(comp)
            else:
                z_keys.append(k)
                flat_z.extend(comp)

        for dx in flat_x:
            for dz in flat_z:
                xz_corr_edges[dx].append((dz, w_corr))
                xz_corr_edges[dz].append((dx, w_corr))

        for zk in z_keys:
            if zk not in edge_prob:
                continue
            for xk in x_keys:
                if xk not in x_edge_orig:
                    continue
                d_map = z_to_x_joint.setdefault(zk, {})
                prev = d_map.get(xk, 0.0)
                d_map[xk] = prev * (1.0 - p) + p * (1.0 - prev)

    # 6. Localized virtual boundary node placement (1 grid step along outward normal)
    boundary_capable = np.zeros(num_det, dtype=bool)
    virtual_boundary_coords: Dict[int, np.ndarray] = {}
    center_xy = norm_coords[:, :2].mean(axis=0)
    grid_step = 1.0 / max(distance, 1)

    for u in boundary_edges:
        boundary_capable[u] = True
        outward = norm_coords[u, :2] - center_xy
        norm = float(np.linalg.norm(outward))
        direction = outward / norm if norm > 1e-6 else np.array([1.0, 0.0], dtype=np.float32)
        vb = norm_coords[u].copy()
        vb[:2] += direction * grid_step
        virtual_boundary_coords[u] = vb

    m_gap = build_exact_complementary_gap_matcher(m_x, len(x_list))

    if verify:
        ver_syn, _ = circuit.compile_detector_sampler(seed=1234).sample(
            shots=1000, separate_observables=True
        )
        _, std_w_x = m_x.decode_batch(ver_syn[:, x_list], return_weights=True)
        w0, w1, _ = compute_exact_complementary_gap(m_gap, ver_syn, x_list)
        assert np.allclose(
            np.minimum(w0, w1), std_w_x, atol=1e-4
        ), "Complementary Gap matcher failed exact weight verification!"

    topo = DEMTopology(
        distance=distance,
        rounds=rounds,
        num_detectors=num_det,
        coords=norm_coords,
        is_x_det=is_x_det,
        x_list=x_list,
        x_to_compact=x_to_compact,
        z_comp_nodes=z_comp_nodes,
        boundary_capable=boundary_capable,
        virtual_boundary_coords=virtual_boundary_coords,
        base_edges=base_edges,
        boundary_edges=boundary_edges,
        adj=dict(adj),
        xz_corr_edges=dict(xz_corr_edges),
        edge_prob=edge_prob,
        x_edge_orig=x_edge_orig,
        z_to_x_joint=z_to_x_joint,
        m_x=m_x,
    )
    return circuit, matcher, m_gap, topo

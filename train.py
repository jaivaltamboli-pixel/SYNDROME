import argparse
import json
import math
import os
import random
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import stats
from torch.utils.data import IterableDataset, get_worker_info
from torch_geometric.loader import DataLoader

from src.circuit_dem import (
    build_circuit_and_topology,
    compute_exact_complementary_gap,
)
from src.graph_builder import run_corr_mwpm_and_build_graph
from src.model import SyndromeCorrArbiter


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    p = k / max(n, 1)
    denom = 1.0 + z**2 / max(n, 1)
    center = (p + z**2 / (2.0 * max(n, 1))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z**2 / (4.0 * max(n, 1))) / max(n, 1))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


class StreamingSyndromeDataset(IterableDataset):
    """
    On-the-fly Stim + 2-pass CorrMWPM PyG graph stream.
    Constant CPU RAM regardless of shot count; safe for multi-worker cluster execution.
    """

    def __init__(
        self,
        distance: int,
        rounds: int,
        total_p: float,
        shots_per_epoch: int,
        base_seed: int = 42,
        chunk_size: int = 4096,
    ):
        super().__init__()
        self.distance = distance
        self.rounds = rounds
        self.total_p = total_p
        self.shots_per_epoch = shots_per_epoch
        self.base_seed = base_seed
        self.chunk_size = chunk_size
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        worker_info = get_worker_info()
        if worker_info is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers

        # Build lightweight circuit/matcher inside each worker for spawn/fork safety
        circuit, matcher, _, topo = build_circuit_and_topology(
            self.distance, self.total_p, rounds=self.rounds, verify=False
        )
        worker_shots = self.shots_per_epoch // num_workers + (
            1 if worker_id < (self.shots_per_epoch % num_workers) else 0
        )
        worker_seed = self.base_seed + self.epoch * 10_000 + worker_id * 97
        sampler = circuit.compile_detector_sampler(seed=worker_seed)

        remaining = worker_shots
        while remaining > 0:
            n_now = min(self.chunk_size, remaining)
            syndromes, obs = sampler.sample(shots=n_now, separate_observables=True)
            obs_bits = obs[:, 0]
            for i in range(n_now):
                g, _, routed = run_corr_mwpm_and_build_graph(
                    syndromes[i], matcher, topo, true_obs=int(obs_bits[i])
                )
                if routed and g is not None:
                    yield g
            remaining -= n_now


def build_fixed_eval_set(distance: int, rounds: int, total_p: float, n_shots: int, seed: int):
    """Build a fixed, reproducible validation or holdout split."""
    circuit, matcher, m_gap, topo = build_circuit_and_topology(
        distance, total_p, rounds=rounds, verify=True
    )
    sampler = circuit.compile_detector_sampler(seed=seed)
    syndromes, obs = sampler.sample(shots=n_shots, separate_observables=True)
    obs_bits = obs[:, 0].astype(np.uint8)

    vanilla_preds = matcher.decode_batch(syndromes)[:, 0].astype(np.uint8)
    _, _, comp_gaps = compute_exact_complementary_gap(m_gap, syndromes, topo.x_list)

    corr_preds = np.zeros(n_shots, dtype=np.uint8)
    graphs = []
    routed_indices = []
    for i in range(n_shots):
        g, c_pred, routed = run_corr_mwpm_and_build_graph(
            syndromes[i], matcher, topo, true_obs=int(obs_bits[i])
        )
        corr_preds[i] = c_pred
        if routed and g is not None:
            graphs.append(g)
            routed_indices.append(i)

    return {
        "obs_bits": obs_bits,
        "vanilla_preds": vanilla_preds,
        "corr_preds": corr_preds,
        "comp_gaps": comp_gaps,
        "graphs": graphs,
        "routed_indices": np.array(routed_indices, dtype=np.int64),
    }


@torch.no_grad()
def predict_graph_probs(model: nn.Module, graphs: List, batch_size: int, device: torch.device) -> np.ndarray:
    if not graphs:
        return np.array([], dtype=np.float32)
    model.eval()
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    chunks = []
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        chunks.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(chunks)


def calibrate_threshold(val_probs: np.ndarray, val_targets: np.ndarray) -> Tuple[float, int]:
    best_thresh = 0.50
    best_net = -10**9
    for thresh in np.round(np.arange(0.45, 0.86, 0.05), 2):
        flips = val_probs >= thresh
        tp = int(np.sum(flips & (val_targets == 1)))
        fp = int(np.sum(flips & (val_targets == 0)))
        net = tp - fp
        if net > best_net:
            best_net = net
            best_thresh = float(thresh)
    if best_net <= 0:
        best_thresh = 0.50
    return best_thresh, best_net


def main():
    parser = argparse.ArgumentParser(description="Train and benchmark SYNDROME-on-CorrMWPM.")
    parser.add_argument("--distance", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=None, help="Defaults to distance")
    parser.add_argument("--p", type=float, default=0.045, help="Total depolarizing error rate")
    parser.add_argument("--train-shots", type=int, default=150_000, help="Fresh shots streamed per epoch")
    parser.add_argument("--val-shots", type=int, default=25_000)
    parser.add_argument("--holdout-shots", type=int, default=100_000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=None, help="Defaults to 4 (d=3) or 6 (d>=5)")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gap-quantile", type=float, default=0.25)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-seed", type=int, default=1001)
    parser.add_argument("--holdout-seed", type=int, default=2026)
    parser.add_argument("--out-dir", type=str, default="results/cluster_run")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint to resume/eval")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    rounds = args.rounds if args.rounds is not None else args.distance
    num_layers = args.num_layers if args.num_layers is not None else (4 if args.distance <= 3 else 6)
    os.makedirs(args.out_dir, exist_ok=True)
    set_all_seeds(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | d={args.distance}, r={rounds}, p={args.p} | layers={num_layers}")

    model = SyndromeCorrArbiter(
        node_dim=7,
        edge_dim=6,
        hidden_dim=args.hidden_dim,
        num_layers=num_layers,
        dropout=args.dropout,
    ).to(device)

    ckpt_path = args.checkpoint or os.path.join(args.out_dir, f"d{args.distance}_p{args.p:.3f}_model.pt")
    if args.checkpoint and os.path.exists(args.checkpoint):
        model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
        print(f"Loaded checkpoint: {args.checkpoint}")

    print(f"Building fixed validation set ({args.val_shots:,} shots)...")
    val_data = build_fixed_eval_set(args.distance, rounds, args.p, args.val_shots, args.val_seed)
    val_loader = DataLoader(val_data["graphs"], batch_size=args.batch_size * 2, shuffle=False)
    val_targets = np.array([g.y.item() for g in val_data["graphs"]], dtype=np.float32)
    gap_cutoff = float(np.quantile(val_data["comp_gaps"], args.gap_quantile))

    criterion = nn.BCEWithLogitsLoss()

    if not args.eval_only:
        stream_ds = StreamingSyndromeDataset(
            distance=args.distance,
            rounds=rounds,
            total_p=args.p,
            shots_per_epoch=args.train_shots,
            base_seed=args.seed,
        )
        train_loader = DataLoader(
            stream_ds,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_val_loss = float("inf")
        no_improve = 0

        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            stream_ds.set_epoch(epoch)
            model.train()
            train_loss_sum, train_count = 0.0, 0

            for batch in train_loader:
                batch = batch.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch)
                loss = criterion(logits, batch.y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                train_loss_sum += loss.item() * batch.num_graphs
                train_count += batch.num_graphs

            model.eval()
            val_loss_sum, val_count = 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(device, non_blocking=True)
                    logits = model(batch)
                    val_loss_sum += criterion(logits, batch.y).item() * batch.num_graphs
                    val_count += batch.num_graphs

            scheduler.step()
            tr_bce = train_loss_sum / max(train_count, 1)
            va_bce = val_loss_sum / max(val_count, 1)
            print(
                f"Epoch {epoch:02d} ({time.perf_counter() - t0:.1f}s) | "
                f"Graphs: {train_count:,} | Train BCE: {tr_bce:.5f} | Val BCE: {va_bce:.5f}"
            )

            if va_bce < best_val_loss - 1e-4:
                best_val_loss = va_bce
                no_improve = 0
                torch.save(model.state_dict(), ckpt_path)
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(f"Early stopping at epoch {epoch} (best Val BCE: {best_val_loss:.5f})")
                    break

        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    # Validation threshold calibration
    val_probs = predict_graph_probs(model, val_data["graphs"], args.batch_size * 2, device)
    best_thresh, best_val_net = calibrate_threshold(val_probs, val_targets)
    print(f"Selected override threshold: {best_thresh:.2f} (val net fixed: {best_val_net:+d}) | Gap cutoff (q{int(args.gap_quantile*100)}): {gap_cutoff:.4f}")

    # Fresh holdout benchmark
    print(f"\nEvaluating on {args.holdout_shots:,} fresh holdout shots (seed={args.holdout_seed})...")
    ho = build_fixed_eval_set(args.distance, rounds, args.p, args.holdout_shots, args.holdout_seed)
    ho_probs = predict_graph_probs(model, ho["graphs"], args.batch_size * 2, device)

    obs_bits = ho["obs_bits"]
    van_preds = ho["vanilla_preds"]
    cor_preds = ho["corr_preds"]

    syn_full_preds = cor_preds.copy()
    syn_gated_preds = cor_preds.copy()
    for idx, prob in zip(ho["routed_indices"], ho_probs):
        if prob >= best_thresh:
            syn_full_preds[idx] ^= 1
            if ho["comp_gaps"][idx] <= gap_cutoff:
                syn_gated_preds[idx] ^= 1

    def summarize(name: str, preds: np.ndarray):
        err = preds != obs_bits
        k = int(np.sum(err))
        ler = k / args.holdout_shots
        ci = wilson_ci(k, args.holdout_shots)
        return {"name": name, "errors": k, "ler": ler, "ci_95": [ci[0], ci[1]]}

    van_s = summarize("Vanilla MWPM", van_preds)
    cor_s = summarize("2-Pass Correlated MWPM", cor_preds)
    syn_s = summarize("SYNDROME-on-CorrMWPM (Full)", syn_full_preds)
    gat_s = summarize("SYNDROME-on-CorrMWPM (Delta-W Gated)", syn_gated_preds)

    cor_err = cor_preds != obs_bits
    syn_err = syn_full_preds != obs_bits
    tp = int(np.sum(cor_err & (~syn_err)))
    fp = int(np.sum((~cor_err) & syn_err))
    p_val = (
        float(stats.binomtest(tp, tp + fp, p=0.5, alternative="two-sided").pvalue)
        if (tp + fp) > 0
        else 1.0
    )

    rel_vs_van = (van_s["ler"] - syn_s["ler"]) / max(van_s["ler"], 1e-12) * 100.0
    rel_vs_cor = (cor_s["ler"] - syn_s["ler"]) / max(cor_s["ler"], 1e-12) * 100.0

    print("\n================ HOLDOUT BENCHMARK ================")
    for s in [van_s, cor_s, syn_s, gat_s]:
        print(f"{s['name']:38s}: LER {s['ler']:.5f} (95% CI [{s['ci_95'][0]:.5f}, {s['ci_95'][1]:.5f}])")
    print(f"vs Vanilla MWPM  : {rel_vs_van:+.2f}%")
    print(f"vs CorrMWPM      : {rel_vs_cor:+.2f}% | TP={tp}, FP={fp}, Net={tp - fp:+d}, McNemar p={p_val:.4g}")

    out_json = os.path.join(args.out_dir, f"d{args.distance}_p{args.p:.3f}_results.json")
    with open(out_json, "w") as f:
        json.dump(
            {
                "config": vars(args),
                "rounds": rounds,
                "num_layers": num_layers,
                "selected_threshold": best_thresh,
                "gap_cutoff": gap_cutoff,
                "vanilla": van_s,
                "corr_mwpm": cor_s,
                "syndrome_full": syn_s,
                "syndrome_gated": gat_s,
                "tp": tp,
                "fp": fp,
                "mcnemar_p_vs_corr": p_val,
                "rel_vs_vanilla_pct": rel_vs_van,
                "rel_vs_corr_pct": rel_vs_cor,
            },
            f,
            indent=2,
        )
    print(f"Saved results -> {out_json}")


if __name__ == "__main__":
    main()

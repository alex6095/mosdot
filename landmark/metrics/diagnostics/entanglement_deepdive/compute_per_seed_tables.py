#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


_REPO     = Path(__file__).resolve().parents[2]
NPZ_ROOT  = _REPO / "artifacts" / "noise_partition_samples"
JAC_CSV   = _REPO / "artifacts" / "hidden_entanglement" / "mlp_jacobian_summary.csv"
CF_CSV    = _REPO / "artifacts" / "hidden_entanglement" / "mlp_counterfactual_summary.csv"
OUT_DIR   = Path(__file__).resolve().parent

METHODS = [("flow", "Flow"), ("imle", "IMLE"), ("drift", "Drift"), ("mosdot", r"\textbf{MoSDOT}")]
SEEDS   = [0, 1, 2, 3]
AGENTS  = [0, 1, 2]
MAIN_BINS = 10
MAIN_KNN_K = 20
MAIN_MIN_CELL_N = 20
SENSITIVITY_MIN_CELL_N = 4


def binary_entropy_bits(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))


def quantile_edges(values: np.ndarray, bins: int) -> np.ndarray:
    edges = np.quantile(values, np.linspace(0.0, 1.0, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def bin_ids(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


def own_cell_stats(noises, modes, agent, bins, min_cell_n):
    labels = modes[:, agent]
    valid  = (labels == 0) | (labels == 1)
    z = noises[valid, agent, :]
    y = labels[valid]
    if z.shape[0] == 0:
        return 0.0, 0.0
    xe = quantile_edges(z[:, 0], bins)
    ye = quantile_edges(z[:, 1], bins)
    xb = bin_ids(z[:, 0], xe)
    yb = bin_ids(z[:, 1], ye)
    total, entropy, mix = 0, 0.0, 0.0
    for ix in range(bins):
        for iy in range(bins):
            mask = (xb == ix) & (yb == iy)
            n = int(mask.sum())
            if n < min_cell_n:
                continue
            p = float(y[mask].mean())
            total   += n
            entropy += n * binary_entropy_bits(p)
            mix     += n * min(p, 1.0 - p)
    denom = max(total, 1)
    return entropy / denom, mix / denom


def own_cell_entropy(noises, modes, agent, bins, min_cell_n=SENSITIVITY_MIN_CELL_N):
    return own_cell_stats(noises, modes, agent, bins, min_cell_n)[0]


def rank_auc(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    pos = labels == 1
    neg = labels == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.shape[0], dtype=np.float64)
    start = 0
    while start < scores.shape[0]:
        end = start + 1
        while end < scores.shape[0] and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + 1 + end)
        start = end
    return (float(ranks[pos].sum()) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def lda_auc_symmetric(z, labels):
    labels = np.asarray(labels, dtype=np.int32)
    valid = (labels == 0) | (labels == 1)
    z = np.asarray(z[valid], dtype=np.float64)
    y = labels[valid]
    if z.shape[0] < 4 or int((y == 0).sum()) < 2 or int((y == 1).sum()) < 2:
        return 0.5
    z0, z1 = z[y == 0], z[y == 1]
    cov = 0.5 * (np.cov(z0.T) + np.cov(z1.T))
    cov = np.atleast_2d(cov) + np.eye(z.shape[1]) * 1e-5
    delta = z1.mean(axis=0) - z0.mean(axis=0)
    try:
        w = np.linalg.solve(cov, delta)
    except np.linalg.LinAlgError:
        w = np.linalg.pinv(cov) @ delta
    auc = rank_auc(z @ w, y)
    return max(float(auc), 1.0 - float(auc))


def offdiag_auc_excess(noises, modes, agent):
    labels = modes[:, agent]
    best = 0.5
    for other in range(noises.shape[1]):
        if other == agent:
            continue
        best = max(best, lda_auc_symmetric(noises[:, other, :], labels))
    return best - 0.5


def knn_flip(noises: np.ndarray, modes: np.ndarray, agent: int, k: int) -> float:
    labels = modes[:, agent]
    valid  = np.where((labels == 0) | (labels == 1))[0]
    if valid.shape[0] <= 1:
        return 0.0
    z = noises[valid, agent, :].astype(np.float64)
    y = labels[valid]
    n_neighbors = min(k + 1, z.shape[0])
    try:
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=n_neighbors, algorithm="auto").fit(z)
        indices = nn.kneighbors(z, return_distance=False)[:, 1:]
    except Exception:
        chunks = []
        for start in range(0, z.shape[0], 512):
            q = z[start:start + 512]
            d2 = ((q[:, None] - z[None]) ** 2).sum(-1)
            nn_idx = np.argpartition(d2, n_neighbors - 1, axis=1)[:, :n_neighbors]
            order  = np.take_along_axis(d2, nn_idx, axis=1).argsort(axis=1)
            nn_idx = np.take_along_axis(nn_idx, order, axis=1)
            chunks.append(nn_idx[:, 1:])
        indices = np.concatenate(chunks, axis=0)
    return float((y[indices] != y[:, None]).mean())


def load_npz(method: str, seed: int):
    path = NPZ_ROOT / f"seed_{seed:03d}" / method / f"noise_partition_samples_{method}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"missing artifact: {path}\n"
            "All four methods and seeds 0-3 are required. If you are on Windows, "
            "check that long paths are enabled or extract the archive closer to the drive root."
        )
    return np.load(path)


def compute_sensitivity() -> Dict[str, Dict[str, List[float]]]:
    bins_list = [5, 10, 20]
    knn_list  = [10, 20, 50]
    results: Dict[str, Dict[str, List[float]]] = {}

    for m_key, _ in METHODS:
        results[m_key] = {f"H_b{b}": [] for b in bins_list}
        results[m_key].update({f"KNN_k{k}": [] for k in knn_list})

        for seed in SEEDS:
            data = load_npz(m_key, seed)
            noises = np.asarray(data["noises"], dtype=np.float64)
            modes  = np.asarray(data["mode_label"], dtype=np.int32)
            for agent in AGENTS:
                for b in bins_list:
                    results[m_key][f"H_b{b}"].append(own_cell_entropy(noises, modes, agent, b))
                for k in knn_list:
                    results[m_key][f"KNN_k{k}"].append(knn_flip(noises, modes, agent, k))

    return results


def compute_entanglement_perseed() -> Dict[str, Dict[str, List[float]]]:
    cols = ["own_cell_entropy_bits", "own_cell_mix_rate", "knn_flip_rate", "offdiag_auc_max"]
    result: Dict[str, Dict[str, List[float]]] = {m: {c: [] for c in cols} for m, _ in METHODS}
    for m_key, _ in METHODS:
        for seed in SEEDS:
            data = load_npz(m_key, seed)
            noises = np.asarray(data["noises"], dtype=np.float64)
            modes  = np.asarray(data["mode_label"], dtype=np.int32)
            for agent in AGENTS:
                entropy, mix = own_cell_stats(noises, modes, agent, MAIN_BINS, MAIN_MIN_CELL_N)
                result[m_key]["own_cell_entropy_bits"].append(entropy)
                result[m_key]["own_cell_mix_rate"].append(mix)
                result[m_key]["knn_flip_rate"].append(knn_flip(noises, modes, agent, MAIN_KNN_K))
                result[m_key]["offdiag_auc_max"].append(offdiag_auc_excess(noises, modes, agent))
    return result


def load_jacobian_perseed() -> Dict[str, List[float]]:
    result: Dict[str, List[float]] = {m: [] for m, _ in METHODS}
    with JAC_CSV.open() as f:
        for row in csv.DictReader(f):
            m = row["method"]
            if m not in result:
                continue
            if row["source"] != "teacher_unclipped_endpoint":
                continue
            result[m].append(float(row["offdiag_ratio"]))
    return result


def load_cf_perseed() -> Dict[str, List[float]]:
    result: Dict[str, List[float]] = {m: [] for m, _ in METHODS}
    with CF_CSV.open() as f:
        for row in csv.DictReader(f):
            m = row["method"]
            if m not in result:
                continue
            if row["action_agent"] != row["fixed_noise_agent"]:
                continue
            result[m].append(float(row["mode_flip_rate"]))
    return result


def mean_std(vals: List[float]) -> Tuple[float, float]:
    a = np.asarray(vals, dtype=np.float64)
    return float(np.mean(a)), float(np.std(a, ddof=1)) if len(a) > 1 else 0.0


def fmt(mu: float, sigma: float, decimals: int = 3) -> str:
    d = decimals
    return f"{mu:.{d}f}\\,{{\\scriptsize$\\pm${sigma:.{d}f}}}"


def latex_sensitivity_table(sens: Dict[str, Dict[str, List[float]]]) -> str:
    bins_list = [5, 10, 20]
    knn_list  = [10, 20, 50]

    header_H   = " & ".join(f"$H,\\,b{{=}}{b}$" for b in bins_list)
    header_KNN = " & ".join(f"KNN $k{{=}}{k}$" for k in knn_list)

    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabularx}{\linewidth}{@{}l*{6}{>{\centering\arraybackslash}X}@{}}",
        r"\toprule",
        f"Method & {header_H} & {header_KNN} \\\\",
        r"\midrule",
    ]

    for m_key, m_disp in METHODS:
        row_vals = []
        for b in bins_list:
            mu, sd = mean_std(sens[m_key][f"H_b{b}"])
            row_vals.append(fmt(mu, sd))
        for k in knn_list:
            mu, sd = mean_std(sens[m_key][f"KNN_k{k}"])
            row_vals.append(fmt(mu, sd))
        lines.append(f"{m_disp} & " + " & ".join(row_vals) + r" \\")

    n_pts = len(sens["flow"]["H_b10"])
    lines += [
        r"\bottomrule",
        r"\end{tabularx}",
        rf"\caption{{Route-locality sensitivity (per-seed, {n_pts} points per method:"
        r" 4\,seeds\,$\times$\,3\,agents, mean\,$\pm$\,std)."
        r" The relative ranking is preserved across all bin counts and neighbourhood sizes.}",
        r"\label{tab:metric_sensitivity_perseed}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def latex_full_locality_table(
    ent:  Dict[str, Dict[str, List[float]]],
    jac:  Dict[str, List[float]],
    cf:   Dict[str, List[float]],
) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.2}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\multirow{2}{*}{Method}"
        r" & \multicolumn{4}{c}{\textit{Sample-level (12 pts: 4 seeds $\times$ 3 agents)}}"
        r" & \multicolumn{2}{c}{\textit{MLP-level}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}",
        r" & $H(m_i\mid z_i\,\text{cell})$ & Mix rate"
        r" & KNN flip & AUC excess"
        r" & Jac.\ ratio & CF flip \\",
        r" & \multicolumn{4}{c}{\scriptsize(lower is better)}"
        r" & \multicolumn{2}{c}{\scriptsize(lower is better)} \\",
        r"\midrule",
    ]

    for m_key, m_disp in METHODS:
        h_mu,   h_sd   = mean_std(ent[m_key]["own_cell_entropy_bits"])
        mix_mu, mix_sd = mean_std(ent[m_key]["own_cell_mix_rate"])
        knn_mu, knn_sd = mean_std(ent[m_key]["knn_flip_rate"])
        auc_mu, auc_sd = mean_std(ent[m_key]["offdiag_auc_max"])
        j_mu,   j_sd   = mean_std(jac[m_key])
        c_mu,   c_sd   = mean_std(cf[m_key])

        row = " & ".join([
            m_disp,
            fmt(h_mu,   h_sd),
            fmt(mix_mu, mix_sd),
            fmt(knn_mu, knn_sd),
            fmt(auc_mu, auc_sd),
            fmt(j_mu,   j_sd),
            fmt(c_mu,   c_sd),
        ])
        lines.append(row + r" \\")

    n_jac = len(jac["flow"])
    n_cf  = len(cf["flow"])
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{Full route-locality diagnostics."
        rf" Sample-level metrics: {len(ent['flow']['own_cell_entropy_bits'])} points per method"
        rf" (4\,seeds\,$\times$\,3\,agents)."
        rf" $H$: own-noise cell entropy (bins\,=\,10); Mix: own-cell mix rate;"
        r" KNN flip: $k=20$; AUC excess: max off-diagonal LDA AUC minus 0.5."
        rf" MLP-level metrics: Jac.\ ratio has {n_jac} points (4\,seeds, agent-averaged);"
        rf" CF flip has {n_cf} points (4\,seeds\,$\times$\,3\,agents)."
        r" All values mean\,$\pm$\,std.}",
        r"\label{tab:full_route_locality}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def dump_sensitivity_csv(sens: Dict[str, Dict[str, List[float]]], path: Path) -> None:
    bins_list = [5, 10, 20]
    knn_list  = [10, 20, 50]
    fieldnames = ["method", "display"] \
        + [f"H_b{b}_mean" for b in bins_list] \
        + [f"H_b{b}_std"  for b in bins_list] \
        + [f"KNN_k{k}_mean" for k in knn_list] \
        + [f"KNN_k{k}_std"  for k in knn_list] \
        + ["n_points"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for m_key, m_disp in METHODS:
            row: Dict[str, object] = {"method": m_key, "display": m_disp}
            for b in bins_list:
                mu, sd = mean_std(sens[m_key][f"H_b{b}"])
                row[f"H_b{b}_mean"] = mu;  row[f"H_b{b}_std"] = sd
            for k in knn_list:
                mu, sd = mean_std(sens[m_key][f"KNN_k{k}"])
                row[f"KNN_k{k}_mean"] = mu; row[f"KNN_k{k}_std"] = sd
            row["n_points"] = len(sens[m_key]["H_b10"])
            w.writerow(row)


def check_inputs() -> None:
    missing = []
    for m_key, _ in METHODS:
        for seed in SEEDS:
            p = NPZ_ROOT / f"seed_{seed:03d}" / m_key / f"noise_partition_samples_{m_key}.npz"
            if not p.exists():
                missing.append(p)
    for p in (JAC_CSV, CF_CSV):
        if not p.exists():
            missing.append(p)
    if missing:
        listed = "\n  ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"missing {len(missing)} required input file(s):\n  {listed}\n"
            "All four methods and seeds 0-3 are required. If you are on Windows, check that "
            "long paths are enabled or extract the archive closer to the drive root."
        )


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", default=str(NPZ_ROOT),
                        help="Root containing seed_###/<method>/noise_partition_samples_<method>.npz")
    parser.add_argument("--jacobian-csv", default=str(JAC_CSV),
                        help="Per-seed MLP Jacobian summary CSV")
    parser.add_argument("--counterfactual-csv", default=str(CF_CSV),
                        help="Per-seed MLP counterfactual summary CSV")
    parser.add_argument("--out-dir", default=str(OUT_DIR),
                        help="Directory for the generated tables")
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv)
    global NPZ_ROOT, JAC_CSV, CF_CSV, OUT_DIR
    NPZ_ROOT = Path(args.npz_root)
    JAC_CSV = Path(args.jacobian_csv)
    CF_CSV = Path(args.counterfactual_csv)
    OUT_DIR = Path(args.out_dir)
    check_inputs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Computing per-seed sensitivity (bins + KNN)...")
    sens = compute_sensitivity()
    dump_sensitivity_csv(sens, OUT_DIR / "per_seed_sensitivity.csv")

    print("Loading entanglement summary (per-seed rows)...")
    ent = compute_entanglement_perseed()

    print("Loading Jacobian and counterfactual (per-seed)...")
    jac = load_jacobian_perseed()
    cf  = load_cf_perseed()

    tex_sens = latex_sensitivity_table(sens)
    tex_full = latex_full_locality_table(ent, jac, cf)

    (OUT_DIR / "table_metric_sensitivity_perseed.tex").write_text(tex_sens, newline="\n")
    (OUT_DIR / "table_full_route_locality.tex").write_text(tex_full, newline="\n")

    print("\n===== METRIC SENSITIVITY TABLE =====")
    print(tex_sens)
    print("\n===== FULL ROUTE LOCALITY TABLE =====")
    print(tex_full)
    print(f"\nFiles written to {OUT_DIR}")


if __name__ == "__main__":
    main()

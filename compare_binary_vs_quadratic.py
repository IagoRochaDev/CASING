"""
Comparação sistemática entre o CASING Binário (original) e o CASING com
Penalidade Quadrática de Orientação (casing_penality_quadrad.py).

Avalia ambos os métodos em três frentes:
1. Formas geométricas sintéticas variadas (poliedros, superfícies mistas,
   curvas suaves e modelo orgânico Galinha 3D) geradas por input.py,
   expondo 5 valores distintos de lambda;
2. Robustez sob ruído gaussiano aplicado aos vetores normais no cubo,
   incluindo variações dos parâmetros da penalidade binária (tau e gamma);
3. Conjunto de nuvens de pontos 3D de referência (Stanford Bunny,
   Stanford Armadillo, Trefoil Knot e Redwood Indoor Fragment), exportado
   de forma reprodutível em datasets/*.ply via Open3D, incluindo variações
   da penalidade binária.

Gera figuras comparativas em alta resolução em artigo_overleaf/images/.
"""

import argparse
import os
import random
import numpy as np
import open3d as o3d
from scipy.sparse.csgraph import connected_components

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from casing_geometry import computeCASINGDistances
from casing_penality_quadrad import (
    computeCASINGDistancesQuadratic,
)
from input import generateShapePointCloud, readPointCloud
from main import extractSINGEdges
from utils import add_gaussian_noise


SEED = 1335
EPSILON = 2.1
DENSITY = 0.0
BINARY_THRESHOLD = 0.85
BINARY_PENALTY = 10.0

# 5 valores distintos de lambda para a penalidade quadrática
LAMBDA_GRID = [0.5, 5.0, 10.0, 20.0, 36.0]

# Configurações adicionais da penalidade binária (tau, gamma) para avaliar
# fragmentação e pontos isolados
BINARY_VARIANTS = [
    ("b_t085_g2",  r"Bin. ($\tau=0.85,\ \gamma=2$)",  0.85, 2.0),
    ("b_t085_g5",  r"Bin. ($\tau=0.85,\ \gamma=5$)",  0.85, 5.0),
    ("b_t085_g10", r"Bin. ($\tau=0.85,\ \gamma=10$)", 0.85, 10.0),
    ("b_t085_g20", r"Bin. ($\tau=0.85,\ \gamma=20$)", 0.85, 20.0),
    ("b_t070_g10", r"Bin. ($\tau=0.70,\ \gamma=10$)", 0.70, 10.0),
    ("b_t095_g10", r"Bin. ($\tau=0.95,\ \gamma=10$)", 0.95, 10.0),
]

DATASETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")
IMAGES_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "artigo_overleaf", "images"
)

# Paleta coerente com drawCasingGraph (casing_main.py)
COMPONENT_COLORS = np.array([
    [0.86, 0.16, 0.16],  # vermelho
    [0.14, 0.40, 0.86],  # azul
    [0.14, 0.65, 0.26],  # verde
    [0.90, 0.54, 0.06],  # laranja
    [0.58, 0.24, 0.76],  # roxo
    [0.06, 0.64, 0.66],  # ciano
    [0.74, 0.34, 0.16],  # marrom
    [0.84, 0.24, 0.58],  # magenta
    [0.42, 0.58, 0.12],  # oliva
    [0.32, 0.34, 0.46],  # cinza-azulado
])


def reset_seeds(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    o3d.utility.random.seed(seed)


def evaluate_graph(dist_mat: np.ndarray, epsilon: float = EPSILON, region_labels=None):
    edges, adj_mat = extractSINGEdges(dist_mat, epsilon=epsilon)
    n_components, labels = connected_components(
        csgraph=adj_mat, directed=False, return_labels=True
    )
    counts = np.bincount(labels)
    order = np.argsort(-counts)
    # Reindexa labels por tamanho decrescente da componente (cores estáveis entre painéis)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    sorted_labels = remap[labels]
    sizes = counts[order].tolist()
    n_singletons = int(np.sum(counts == 1))
    largest_ratio = float(sizes[0] / len(labels)) if len(labels) > 0 else 0.0

    cross_region = None
    intra_region = None
    if region_labels is not None:
        cross_region = sum(
            1 for i, j in edges if region_labels[i] != region_labels[j]
        )
        intra_region = len(edges) - cross_region

    return {
        "edges": edges,
        "n_edges": len(edges),
        "n_components": int(n_components),
        "labels": sorted_labels,
        "sizes": sizes,
        "n_singletons": n_singletons,
        "largest_ratio": largest_ratio,
        "intra_region": intra_region,
        "cross_region": cross_region,
    }


def get_synthetic_region_labels(shape: str, n_points: int, n_points_per_face: int = 150):
    """Retorna rótulos analíticos de face/região para formas com partição conhecida."""
    if shape in ("cube", "tetrahedron", "pyramid", "octahedron", "prism", "l_block"):
        return np.arange(n_points) // n_points_per_face
    if shape == "cylinder":
        n_b = n_points // 6
        n_t = n_points // 6
        n_l = n_points - n_b - n_t
        return np.concatenate([
            np.zeros(n_b, dtype=int),
            np.ones(n_t, dtype=int),
            np.full(n_l, 2, dtype=int),
        ])
    if shape == "cone":
        radius, height = 0.5, 1.0
        slant = np.hypot(radius, height)
        weights = np.array([radius, slant])
        weights = weights / weights.sum()
        n_base = int(np.floor(weights[0] * n_points))
        n_lat = n_points - n_base
        rem = weights * n_points - np.floor(weights * n_points)
        if np.argmax(rem) == 0 and (n_base + int(np.floor(weights[1] * n_points)) < n_points):
            n_base += 1
            n_lat = n_points - n_base
        return np.concatenate([
            np.zeros(n_base, dtype=int),
            np.ones(n_lat, dtype=int),
        ])
    return None


def prepare_benchmark_datasets(n_points: int = 1000, force: bool = False):
    """
    Gera e salva localmente em datasets/*.ply quatro nuvens de pontos 3D
    de benchmarks amplamente adotados na literatura (via Open3D):
      - stanford_bunny.ply      (Stanford 3D Scanning Repository)
      - stanford_armadillo.ply  (Stanford 3D Scanning Repository)
      - trefoil_knot.ply        (Open3D KnotMesh)
      - redwood_fragment.ply    (Redwood Indoor RGB-D Scan)
    """
    os.makedirs(DATASETS_DIR, exist_ok=True)
    specs = [
        ("stanford_bunny", "Stanford Bunny", "mesh", o3d.data.BunnyMesh),
        ("stanford_armadillo", "Stanford Armadillo", "mesh", o3d.data.ArmadilloMesh),
        ("trefoil_knot", "Trefoil Knot", "mesh", o3d.data.KnotMesh),
        ("redwood_fragment", "Redwood Fragment", "pcd", o3d.data.PLYPointCloud),
    ]

    prepared = []
    for slug, display_name, kind, ds_cls in specs:
        out_path = os.path.join(DATASETS_DIR, f"{slug}.ply")
        if force or not os.path.exists(out_path):
            reset_seeds(SEED)
            ds = ds_cls()
            if kind == "mesh":
                mesh = o3d.io.read_triangle_mesh(ds.path)
                mesh.compute_vertex_normals()
                pcd = mesh.sample_points_poisson_disk(
                    number_of_points=n_points, init_factor=3
                )
            else:
                raw_pcd = o3d.io.read_point_cloud(ds.path)
                raw_pcd = raw_pcd.voxel_down_sample(voxel_size=0.05)
                pts = np.asarray(raw_pcd.points)
                norms = np.asarray(raw_pcd.normals)
                if len(pts) > n_points:
                    idx = np.random.choice(len(pts), size=n_points, replace=False)
                    idx.sort()
                    pts = pts[idx]
                    norms = norms[idx]
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(pts)
                pcd.normals = o3d.utility.Vector3dVector(norms)
            o3d.io.write_point_cloud(out_path, pcd, write_ascii=False)
            print(f"[Dataset] Salvo {out_path} ({len(pcd.points)} pontos)")
        prepared.append((slug, display_name, out_path))
    return prepared


def run_synthetic_benchmark():
    shapes = [
        ("cube", "Cubo", 6),
        ("tetrahedron", "Tetraedro", 4),
        ("l_block", "Bloco em L", 8),
        ("cylinder", "Cilindro", 3),
        ("cone", "Cone", 2),
        ("sphere", "Esfera", 1),
        ("torus", "Toro", 1),
        ("chicken", "Galinha 3D", None),
    ]
    results = {}
    cached_clouds = {}

    print("\n" + "=" * 96)
    print("EXPERIMENTO 1: FORMAS GEOMÉTRICAS SINTÉTICAS (seed=1335, eps=2.1, 5 valores de lambda)")
    print("=" * 96)
    for shape, label_pt, ideal_comp in shapes:
        reset_seeds(SEED)
        pts, norms, _ = generateShapePointCloud(shape=shape, n_points_per_face=150)
        regions = get_synthetic_region_labels(shape, len(pts), n_points_per_face=150)

        dist_bin, _ = computeCASINGDistances(
            pts, norms, density=DENSITY,
            threshold=BINARY_THRESHOLD, penalty_val=BINARY_PENALTY,
        )
        res_bin = evaluate_graph(dist_bin, epsilon=EPSILON, region_labels=regions)

        quad_results = {}
        for lam in LAMBDA_GRID:
            dist_q, _ = computeCASINGDistancesQuadratic(
                pts, norms, density=DENSITY, lambda_val=lam
            )
            quad_results[lam] = evaluate_graph(
                dist_q, epsilon=EPSILON, region_labels=regions
            )

        results[shape] = {
            "label": label_pt,
            "n_points": len(pts),
            "ideal_components": ideal_comp,
            "binary": res_bin,
            "quadratic": quad_results,
        }
        if shape in ("cube", "cylinder", "chicken"):
            cached_clouds[shape] = (pts, norms, res_bin, quad_results)

        def _fmt(r):
            cf = f"({r['cross_region']})" if r["cross_region"] is not None else ""
            return f"{r['n_edges']}/{r['n_components']}{cf}"

        print(
            f"{label_pt:11s} (N={len(pts):4d}) | "
            f"Bin: {_fmt(res_bin):13s} | "
            + " | ".join(f"L={lam:g}: {_fmt(quad_results[lam]):13s}" for lam in LAMBDA_GRID)
        )

    return results, cached_clouds


def run_normal_noise_benchmark():
    sigmas = [0.0, 0.10, 0.20, 0.30, 0.40]
    results = {}

    print("\n" + "=" * 96)
    print("EXPERIMENTO 2: RUÍDO GAUSSIANO NAS NORMAIS DO CUBO — VARIAÇÕES BINÁRIAS VS. QUADRÁTICA")
    print("=" * 96)
    for sig in sigmas:
        reset_seeds(SEED)
        pts, norms, pcd = generateShapePointCloud(shape="cube", n_points_per_face=150)
        if sig > 0.0:
            pcd = add_gaussian_noise(pcd, std_dev=sig)
            norms = np.asarray(pcd.normals)
        regions = get_synthetic_region_labels("cube", len(pts), n_points_per_face=150)

        bin_results = {}
        for key, _lbl, tau, gamma in BINARY_VARIANTS:
            dist_b, _ = computeCASINGDistances(
                pts, norms, density=DENSITY,
                threshold=tau, penalty_val=gamma,
            )
            bin_results[key] = evaluate_graph(dist_b, epsilon=EPSILON, region_labels=regions)

        quad_results = {}
        for lam in LAMBDA_GRID:
            dist_q, _ = computeCASINGDistancesQuadratic(
                pts, norms, density=DENSITY, lambda_val=lam
            )
            quad_results[lam] = evaluate_graph(
                dist_q, epsilon=EPSILON, region_labels=regions
            )

        results[sig] = {
            "binary": bin_results["b_t085_g10"],
            "binary_variants": bin_results,
            "quadratic": quad_results,
        }
        print(f"sigma={sig:.2f}:")
        print(
            "  Binárias   : "
            + " | ".join(
                f"{k}: c={bin_results[k]['n_components']}, s1={bin_results[k]['n_singletons']}, cf={bin_results[k]['cross_region']}"
                for k, _, _, _ in BINARY_VARIANTS
            )
        )
        print(
            "  Quadrática : "
            + " | ".join(
                f"L={lam:g}: c={quad_results[lam]['n_components']}, s1={quad_results[lam]['n_singletons']}, cf={quad_results[lam]['cross_region']}"
                for lam in LAMBDA_GRID
            )
        )
    return results


def run_dataset_benchmark(prepared_datasets):
    results = {}
    cached_clouds = {}

    print("\n" + "=" * 96)
    print("EXPERIMENTO 3: DATASET DE NUVENS DE PONTOS 3D — VARIAÇÕES BINÁRIAS VS. QUADRÁTICA")
    print("=" * 96)
    for slug, display_name, path in prepared_datasets:
        pts, norms, _ = readPointCloud(path)

        bin_results = {}
        for key, _lbl, tau, gamma in BINARY_VARIANTS:
            dist_b, _ = computeCASINGDistances(
                pts, norms, density=DENSITY,
                threshold=tau, penalty_val=gamma,
            )
            bin_results[key] = evaluate_graph(dist_b, epsilon=EPSILON)

        quad_results = {}
        for lam in LAMBDA_GRID:
            dist_q, _ = computeCASINGDistancesQuadratic(
                pts, norms, density=DENSITY, lambda_val=lam
            )
            quad_results[lam] = evaluate_graph(dist_q, epsilon=EPSILON)

        results[slug] = {
            "label": display_name,
            "n_points": len(pts),
            "binary": bin_results["b_t085_g10"],
            "binary_variants": bin_results,
            "quadratic": quad_results,
        }
        if slug in ("trefoil_knot", "stanford_armadillo", "redwood_fragment"):
            cached_clouds[slug] = (display_name, pts, norms, bin_results["b_t085_g10"], quad_results)

        print(f"{display_name} (N={len(pts)}):")
        print(
            "  Binárias   : "
            + " | ".join(
                f"{k}: e={bin_results[k]['n_edges']}, c={bin_results[k]['n_components']}, s1={bin_results[k]['n_singletons']}"
                for k, _, _, _ in BINARY_VARIANTS
            )
        )
        print(
            "  Quadrática : "
            + " | ".join(
                f"L={lam:g}: e={quad_results[lam]['n_edges']}, c={quad_results[lam]['n_components']}, s1={quad_results[lam]['n_singletons']}"
                for lam in LAMBDA_GRID
            )
        )
    return results, cached_clouds


# =============================================================================
# GERAÇÃO DE FIGURAS DE ALTA DEFINIÇÃO COM ESCALA EQUILIBRADA PONTOS/ARESTAS
# =============================================================================

def _plot_3d_graph(
    ax,
    points: np.ndarray,
    edges,
    labels: np.ndarray,
    title: str,
    elev: float = 22,
    azim: float = 35,
    point_size: float = 2.0,
    edge_alpha: float = 0.46,
    edge_lw: float = 0.45,
    max_edges_draw: int = 12000,
    lim: float = 0.85,
    title_fontsize: float = 7.6,
):
    pts = points - points.mean(axis=0)
    scale = np.max(np.abs(pts))
    if scale > 0:
        pts = pts / scale

    colors = COMPONENT_COLORS[labels % len(COMPONENT_COLORS)]

    if len(edges) > 0:
        edges_arr = np.asarray(edges, dtype=np.int32)
        n_total_edges = len(edges_arr)
        if n_total_edges > max_edges_draw:
            step = max(1, n_total_edges // max_edges_draw)
            edges_arr = edges_arr[::step]
        # Ajusta transparência para manter nitidez mesmo em grafos muito densos (ex.: lambda=0.5)
        alpha_eff = edge_alpha * min(1.0, 6500.0 / max(1, n_total_edges))
        alpha_eff = float(np.clip(alpha_eff, 0.14, edge_alpha))
        lw_eff = edge_lw * (0.78 if n_total_edges > 12000 else 1.0)
        segments = np.stack([pts[edges_arr[:, 0]], pts[edges_arr[:, 1]]], axis=1)
        edge_colors = COMPONENT_COLORS[labels[edges_arr[:, 0]] % len(COMPONENT_COLORS)] * 0.90
        lc = Line3DCollection(
            segments, colors=edge_colors, linewidths=lw_eff, alpha=alpha_eff
        )
        ax.add_collection3d(lc)

    ax.scatter(
        pts[:, 0], pts[:, 1], pts[:, 2],
        c=colors, s=point_size, depthshade=True, edgecolors="none", alpha=0.95,
    )

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_title(title, fontsize=title_fontsize, pad=1.5, fontweight="bold")


def generate_teaser_chicken_figure(cached_clouds):
    """
    Figura teaser (logo acima do Resumo): Galinha 3D sob 5 valores distintos de lambda.
    """
    os.makedirs(IMAGES_DIR, exist_ok=True)
    pts, _norms, _res_bin, quad_res = cached_clouds["chicken"]

    fig = plt.figure(figsize=(10.5, 2.25), dpi=400, facecolor="white")
    for idx, lam in enumerate(LAMBDA_GRID):
        res = quad_res[lam]
        ax = fig.add_subplot(1, 5, idx + 1, projection="3d")
        title = (
            f"$\\lambda = {lam:g}$\n"
            f"{res['n_components']} comp. | {res['n_edges']} ar. ({res['n_singletons']} isol.)"
        )
        _plot_3d_graph(
            ax, pts, res["edges"], res["labels"], title=title,
            elev=14, azim=-70, point_size=2.2, edge_alpha=0.46, edge_lw=0.48,
            lim=0.66, title_fontsize=7.6,
        )

    plt.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.84, wspace=0.01)
    out = os.path.join(IMAGES_DIR, "figura0_teaser_galinha.png")
    fig.savefig(out, dpi=400, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print(f"[Figura] Salva {out}")


def generate_penalty_curve_figure():
    os.makedirs(IMAGES_DIR, exist_ok=True)
    angles = np.linspace(0.0, 180.0, 721)
    theta_norm = angles / 180.0
    dots = np.cos(np.deg2rad(angles))

    p_bin = np.where(dots > BINARY_THRESHOLD, 1.0, BINARY_PENALTY)
    lam_styles = [
        (0.5,  "#2563eb", r"$\lambda=0.5$ (padrão)"),
        (5.0,  "#16a34a", r"$\lambda=5.0$"),
        (10.0, "#9333ea", r"$\lambda=10.0$"),
        (20.0, "#ea580c", r"$\lambda=20.0$"),
        (36.0, "#dc2626", r"$\lambda=36.0$"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 2.85), dpi=350)

    # Painel (a): Visão geral 0-180°
    ax1.plot(angles, p_bin, color="#1f2937", lw=1.9, ls="--", label=r"Binária ($\tau=0.85,\ \gamma=10$)")
    for lam, color, lbl in lam_styles:
        ax1.plot(angles, 1.0 + lam * (theta_norm ** 2), color=color, lw=1.65, label=lbl)

    ax1.axvline(np.rad2deg(np.arccos(BINARY_THRESHOLD)), color="#6b7280", ls=":", lw=0.9)
    ax1.axvline(90.0, color="#9ca3af", ls=":", lw=0.9)
    ax1.scatter([90.0, 90.0, 90.0], [1.125, 6.0, 10.0], color=["#2563eb", "#ea580c", "#dc2626"], s=20, zorder=5)
    ax1.annotate(r"$\theta_\tau \approx 31.8^\circ$", xy=(31.8, 5.2), xytext=(36, 5.4), fontsize=7.2, color="#374151")
    ax1.annotate(r"$90^\circ$: $P=10$", xy=(90, 10.0), xytext=(98, 10.7), fontsize=7.2, color="#dc2626")
    ax1.annotate(r"$90^\circ$: $P=6$", xy=(90, 6.0), xytext=(98, 5.4), fontsize=7.2, color="#ea580c")
    ax1.annotate(r"$90^\circ$: $P=1.125$", xy=(90, 1.125), xytext=(98, 1.65), fontsize=7.2, color="#2563eb")
    ax1.set_xlim(0, 180)
    ax1.set_ylim(0.5, 13.0)
    ax1.set_xticks([0, 45, 90, 135, 180])
    ax1.set_xlabel(r"Ângulo entre normais $\theta$ (graus)", fontsize=8.3)
    ax1.set_ylabel(r"Fator de penalidade $P(\theta)$", fontsize=8.3)
    ax1.set_title(r"(a) Comparação global ($0^\circ$ a $180^\circ$)", fontsize=8.8, fontweight="bold")
    ax1.grid(True, alpha=0.3, lw=0.6)
    ax1.legend(fontsize=6.5, loc="upper left", frameon=True, framealpha=0.92)

    # Painel (b): Zoom 0-95°
    ax2.plot(angles, p_bin, color="#1f2937", lw=1.9, ls="--", label="Binária")
    for lam, color, _ in lam_styles:
        ax2.plot(angles, 1.0 + lam * (theta_norm ** 2), color=color, lw=1.65, label=rf"$\lambda={lam:g}$")

    ax2.axvspan(0, 31.8, color="#e0f2fe", alpha=0.45, label="Zona plana/suave")
    ax2.axvspan(31.8, 55.0, color="#fef3c7", alpha=0.45, label="Curvatura moderada")
    ax2.set_xlim(0, 95)
    ax2.set_ylim(0.5, 11.2)
    ax2.set_xticks([0, 15, 31.8, 45, 60, 90])
    ax2.set_xticklabels(["0°", "15°", "31.8°", "45°", "60°", "90°"], fontsize=7.3)
    ax2.set_xlabel(r"Ângulo entre normais $\theta$ (graus)", fontsize=8.3)
    ax2.set_ylabel(r"Fator de penalidade $P(\theta)$", fontsize=8.3)
    ax2.set_title(r"(b) Transição em curvatura moderada vs. quina de $90^\circ$", fontsize=8.8, fontweight="bold")
    ax2.grid(True, alpha=0.3, lw=0.6)
    ax2.legend(fontsize=6.4, loc="upper left", ncol=2, frameon=True, framealpha=0.92)

    plt.tight_layout()
    out = os.path.join(IMAGES_DIR, "figura4_curva_penalidade.png")
    fig.savefig(out, dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Figura] Salva {out}")


def generate_synthetic_comparison_figure(cached_clouds):
    """
    Comparação visual 3x6: Cubo, Cilindro e Galinha 3D para Binário + 5 valores de lambda.
    Escala fina de pontos e arestas nítidas em 400 DPI.
    """
    os.makedirs(IMAGES_DIR, exist_ok=True)
    rows = [
        ("cube", "Cubo", 24, 38, 0.90),
        ("cylinder", "Cilindro", 20, 35, 0.82),
        ("chicken", "Galinha 3D", 14, -70, 0.66),
    ]
    n_cols = 1 + len(LAMBDA_GRID)
    fig = plt.figure(figsize=(11.6, 5.75), dpi=400, facecolor="white")

    for r_idx, (shape, row_label, elev, azim, lim) in enumerate(rows):
        pts, _norms, res_bin, quad_res = cached_clouds[shape]
        panels = [(f"{row_label} — Binário\n{res_bin['n_components']} comp., {res_bin['n_edges']} ar.", res_bin)]
        for lam in LAMBDA_GRID:
            qr = quad_res[lam]
            header = f"$\\lambda={lam:g}$" if r_idx > 0 else f"Quad. ($\\lambda={lam:g}$)"
            panels.append((f"{header}\n{qr['n_components']} comp., {qr['n_edges']} ar.", qr))

        for c_idx, (title, res) in enumerate(panels):
            ax = fig.add_subplot(len(rows), n_cols, r_idx * n_cols + c_idx + 1, projection="3d")
            _plot_3d_graph(
                ax, pts, res["edges"], res["labels"], title=title,
                elev=elev, azim=azim, point_size=1.7, edge_alpha=0.45, edge_lw=0.40,
                lim=lim, title_fontsize=7.2,
            )

    plt.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.94, wspace=0.01, hspace=0.22)
    out = os.path.join(IMAGES_DIR, "figura5_comparacao_formas_sinteticas.png")
    fig.savefig(out, dpi=400, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    print(f"[Figura] Salva {out}")


def generate_dataset_comparison_figure(cached_clouds):
    """
    Comparação visual 3x3 sobre o dataset 3D com pontos menores e arestas bem definidas.
    """
    os.makedirs(IMAGES_DIR, exist_ok=True)
    rows = [
        ("trefoil_knot", "Trefoil Knot", 26, 35, 0.76),
        ("stanford_armadillo", "Stanford Armadillo", 14, -75, 0.65),
        ("redwood_fragment", "Redwood Fragment", 25, -60, 0.65),
    ]
    fig = plt.figure(figsize=(8.2, 5.9), dpi=400, facecolor="white")

    for r_idx, (slug, row_title, elev, azim, lim) in enumerate(rows):
        _, pts, _norms, res_bin, quad_res = cached_clouds[slug]
        pts_plot = pts.copy()
        if slug == "stanford_armadillo":
            pts_plot = pts[:, [0, 2, 1]]
        elif slug == "redwood_fragment":
            pts_plot = pts[:, [0, 2, 1]]
            pts_plot[:, 2] = -pts_plot[:, 2]

        cols = [
            (
                f"{row_title} — Binário\n{res_bin['n_components']} comp. ({res_bin['n_singletons']} isol.)",
                res_bin,
            ),
            (
                f"Quadrático ($\\lambda=0.5$)\n{quad_res[0.5]['n_components']} comp. ({quad_res[0.5]['n_singletons']} isol.)",
                quad_res[0.5],
            ),
            (
                f"Quadrático ($\\lambda=20.0$)\n{quad_res[20.0]['n_components']} comp. ({quad_res[20.0]['n_singletons']} isol.)",
                quad_res[20.0],
            ),
        ]
        for c_idx, (title, res) in enumerate(cols):
            ax = fig.add_subplot(3, 3, r_idx * 3 + c_idx + 1, projection="3d")
            _plot_3d_graph(
                ax, pts_plot, res["edges"], res["labels"], title=title,
                elev=elev, azim=azim, point_size=2.0, edge_alpha=0.45, edge_lw=0.44,
                lim=lim, title_fontsize=7.6,
            )

    plt.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.93, wspace=-0.12, hspace=0.16)
    out = os.path.join(IMAGES_DIR, "figura6_comparacao_datasets_reais.png")
    fig.savefig(out, dpi=400, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    print(f"[Figura] Salva {out}")


def generate_normal_noise_figure(noise_results):
    """
    Compara múltiplas configurações da penalidade binária (tau e gamma) com a
    penalidade quadrática sob ruído gaussiano nas normais do cubo.
    """
    os.makedirs(IMAGES_DIR, exist_ok=True)
    sigmas = sorted(noise_results.keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.25), dpi=350)

    series = [
        (
            [noise_results[s]["binary_variants"]["b_t095_g10"]["n_components"] for s in sigmas],
            [noise_results[s]["binary_variants"]["b_t095_g10"]["n_singletons"] for s in sigmas],
            "v--", "#6b7280", 1.5, 4.2, r"Bin. ($\tau=0.95,\ \gamma=10$)",
        ),
        (
            [noise_results[s]["binary_variants"]["b_t085_g10"]["n_components"] for s in sigmas],
            [noise_results[s]["binary_variants"]["b_t085_g10"]["n_singletons"] for s in sigmas],
            "o--", "#111827", 1.9, 4.6, r"Bin. ($\tau=0.85,\ \gamma\in\{5,10,20\}$)",
        ),
        (
            [noise_results[s]["binary_variants"]["b_t070_g10"]["n_components"] for s in sigmas],
            [noise_results[s]["binary_variants"]["b_t070_g10"]["n_singletons"] for s in sigmas],
            "x:", "#4b5563", 1.5, 4.6, r"Bin. ($\tau=0.70,\ \gamma=10$; vazam.)",
        ),
        (
            [noise_results[s]["binary_variants"]["b_t085_g2"]["n_components"] for s in sigmas],
            [noise_results[s]["binary_variants"]["b_t085_g2"]["n_singletons"] for s in sigmas],
            "+:", "#9ca3af", 1.4, 5.0, r"Bin. ($\tau=0.85,\ \gamma=2$; vazam.)",
        ),
        (
            [noise_results[s]["quadratic"][10.0]["n_components"] for s in sigmas],
            [noise_results[s]["quadratic"][10.0]["n_singletons"] for s in sigmas],
            "s-", "#9333ea", 1.6, 4.2, r"Quad. ($\lambda=10.0$)",
        ),
        (
            [noise_results[s]["quadratic"][20.0]["n_components"] for s in sigmas],
            [noise_results[s]["quadratic"][20.0]["n_singletons"] for s in sigmas],
            "^-", "#ea580c", 1.9, 4.8, r"Quad. ($\lambda=20.0$)",
        ),
        (
            [noise_results[s]["quadratic"][36.0]["n_components"] for s in sigmas],
            [noise_results[s]["quadratic"][36.0]["n_singletons"] for s in sigmas],
            "d-", "#dc2626", 1.6, 4.2, r"Quad. ($\lambda=36.0$)",
        ),
    ]

    for comp_vals, sing_vals, fmt, color, lw, ms, label in series:
        ax1.plot(sigmas, comp_vals, fmt, color=color, lw=lw, ms=ms, label=label)
        ax2.plot(sigmas, sing_vals, fmt, color=color, lw=lw, ms=ms, label=label)

    ax1.axhline(6, color="#16a34a", ls="-.", lw=1.0, label="Ideal (6 faces)")
    ax1.set_yscale("symlog", linthresh=10)
    ax2.set_yscale("symlog", linthresh=10)
    ax1.set_ylim(-0.2, 360)
    ax2.set_ylim(-0.2, 290)

    ax1.set_yticks([0, 2, 6, 10, 25, 75, 300])
    ax1.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_yticks([0, 2, 5, 10, 25, 62, 237])
    ax2.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())

    ax1.set_xlabel(r"Desvio padrão do ruído nas normais ($\sigma_n$)", fontsize=8.3)
    ax1.set_ylabel("Componentes conexas (symlog)", fontsize=8.1)
    ax1.set_title("(a) Fragmentação: variações binárias vs. quadrática", fontsize=8.6, fontweight="bold")
    ax1.grid(True, alpha=0.3, lw=0.6)

    ax2.set_xlabel(r"Desvio padrão do ruído nas normais ($\sigma_n$)", fontsize=8.3)
    ax2.set_ylabel("Pontos isolados (symlog)", fontsize=8.1)
    ax2.set_title("(b) Explosão de pontos isolados sob ruído", fontsize=8.6, fontweight="bold")
    ax2.grid(True, alpha=0.3, lw=0.6)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, fontsize=6.5,
        frameon=True, framealpha=0.95, bbox_to_anchor=(0.5, 1.01),
    )

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.87])
    out = os.path.join(IMAGES_DIR, "figura7_ruido_normais.png")
    fig.savefig(out, dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Figura] Salva {out}")


def main():
    parser = argparse.ArgumentParser(
        description="Comparação CASING Binário vs. Quadrático em formas sintéticas, ruído e datasets 3D."
    )
    parser.add_argument(
        "--forceDatasets",
        action="store_true",
        help="Regera os arquivos datasets/*.ply a partir do Open3D.",
    )
    parser.add_argument(
        "--skipFigures",
        action="store_true",
        help="Executa apenas os cálculos quantitativos sem salvar imagens.",
    )
    args = parser.parse_args()

    prepared = prepare_benchmark_datasets(n_points=1000, force=args.forceDatasets)
    _synth_res, synth_clouds = run_synthetic_benchmark()
    noise_res = run_normal_noise_benchmark()
    _ds_res, ds_clouds = run_dataset_benchmark(prepared)

    if not args.skipFigures:
        generate_teaser_chicken_figure(synth_clouds)
        generate_penalty_curve_figure()
        generate_synthetic_comparison_figure(synth_clouds)
        generate_dataset_comparison_figure(ds_clouds)
        generate_normal_noise_figure(noise_res)

    print("\nConcluído com sucesso.")


if __name__ == "__main__":
    main()

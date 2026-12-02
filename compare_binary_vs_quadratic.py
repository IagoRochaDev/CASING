"""
Comparação sistemática entre o CASING Binário (original) e o CASING com
Penalidade Quadrática de Orientação (casing_penality_quadrad.py).

Avalia ambos os métodos em três frentes:
1. Formas geométricas sintéticas variadas (poliedros, superfícies mistas,
   curvas suaves e modelos orgânicos) geradas por input.py;
2. Robustez sob ruído gaussiano aplicado aos vetores normais no cubo;
3. Conjunto de nuvens de pontos 3D de referência (Stanford Bunny,
   Stanford Armadillo, Trefoil Knot e Redwood Indoor Fragment), exportado
   de forma reprodutível em datasets/*.ply via Open3D.

Gera figuras comparativas em alta resolução em artigo_overleaf/images/.
"""

import argparse
import os
import random
import json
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
    computeQuadraticOrientationPenalty,
)
from input import generateShapePointCloud, readPointCloud
from main import extractSINGEdges
from utils import add_gaussian_noise


SEED = 1335
EPSILON = 2.1
DENSITY = 0.0
BINARY_THRESHOLD = 0.85
BINARY_PENALTY = 10.0
LAMBDA_GRID = [0.5, 5.0, 20.0, 36.0]

DATASETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")
IMAGES_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "artigo_overleaf", "images"
)

# Paleta coerente com drawCasingGraph (casing_main.py)
COMPONENT_COLORS = np.array([
    [0.88, 0.18, 0.18],  # vermelho
    [0.16, 0.42, 0.88],  # azul
    [0.16, 0.68, 0.28],  # verde
    [0.92, 0.58, 0.08],  # laranja
    [0.62, 0.26, 0.78],  # roxo
    [0.08, 0.68, 0.68],  # ciano
    [0.78, 0.36, 0.18],  # marrom
    [0.86, 0.28, 0.62],  # magenta
    [0.45, 0.62, 0.15],  # oliva
    [0.35, 0.35, 0.45],  # cinza-azulado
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
        # generateCylinderPointCloud usa pesos [1, 1, 4] sobre 6 * n_points_per_face
        n_b = n_points // 6
        n_t = n_points // 6
        n_l = n_points - n_b - n_t
        return np.concatenate([
            np.zeros(n_b, dtype=int),
            np.ones(n_t, dtype=int),
            np.full(n_l, 2, dtype=int),
        ])
    if shape == "cone":
        # generateConePointCloud usa pesos [radius=0.5, slant=hypot(0.5, 1.0)]
        radius, height = 0.5, 1.0
        slant = np.hypot(radius, height)
        weights = np.array([radius, slant])
        weights = weights / weights.sum()
        n_base = int(np.floor(weights[0] * n_points))
        n_lat = n_points - n_base
        # Verifica ajuste de resto idêntico a _distribute_counts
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
        ("cat", "Gato", None),
    ]
    results = {}
    cached_clouds = {}

    print("\n" + "=" * 78)
    print("EXPERIMENTO 1: FORMAS GEOMÉTRICAS SINTÉTICAS (seed=1335, eps=2.1)")
    print("=" * 78)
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
        if shape in ("cube", "cylinder", "cat"):
            cached_clouds[shape] = (pts, norms, res_bin, quad_results)

        cf_b = res_bin["cross_region"] if res_bin["cross_region"] is not None else "-"
        cf_q05 = quad_results[0.5]["cross_region"] if quad_results[0.5]["cross_region"] is not None else "-"
        cf_q20 = quad_results[20.0]["cross_region"] if quad_results[20.0]["cross_region"] is not None else "-"
        print(
            f"{label_pt:11s} (N={len(pts):4d}) | "
            f"Bin: e={res_bin['n_edges']:5d}, c={res_bin['n_components']:2d}, cf={str(cf_b):>4s} | "
            f"Q(0.5): e={quad_results[0.5]['n_edges']:5d}, c={quad_results[0.5]['n_components']:2d}, cf={str(cf_q05):>4s} | "
            f"Q(20): e={quad_results[20.0]['n_edges']:5d}, c={quad_results[20.0]['n_components']:2d}, cf={str(cf_q20):>4s} | "
            f"Q(36): e={quad_results[36.0]['n_edges']:5d}, c={quad_results[36.0]['n_components']:2d}"
        )

    return results, cached_clouds


def run_normal_noise_benchmark():
    sigmas = [0.0, 0.10, 0.20, 0.30, 0.40]
    results = {}

    print("\n" + "=" * 78)
    print("EXPERIMENTO 2: RUÍDO GAUSSIANO NAS NORMAIS DO CUBO (seed=1335, eps=2.1)")
    print("=" * 78)
    for sig in sigmas:
        reset_seeds(SEED)
        pts, norms, pcd = generateShapePointCloud(shape="cube", n_points_per_face=150)
        if sig > 0.0:
            pcd = add_gaussian_noise(pcd, std_dev=sig)
            norms = np.asarray(pcd.normals)
        regions = get_synthetic_region_labels("cube", len(pts), n_points_per_face=150)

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

        results[sig] = {"binary": res_bin, "quadratic": quad_results}
        print(
            f"sigma={sig:.2f} | "
            f"Bin: e={res_bin['n_edges']:4d}, c={res_bin['n_components']:3d}, cf={res_bin['cross_region']:4d}, s1={res_bin['n_singletons']:2d} | "
            f"Q(0.5): c={quad_results[0.5]['n_components']:2d}, cf={quad_results[0.5]['cross_region']:4d} | "
            f"Q(20): e={quad_results[20.0]['n_edges']:4d}, c={quad_results[20.0]['n_components']:3d}, cf={quad_results[20.0]['cross_region']:4d}, s1={quad_results[20.0]['n_singletons']:2d} | "
            f"Q(36): c={quad_results[36.0]['n_components']:3d}, s1={quad_results[36.0]['n_singletons']:2d}"
        )
    return results


def run_dataset_benchmark(prepared_datasets):
    results = {}
    cached_clouds = {}

    print("\n" + "=" * 78)
    print("EXPERIMENTO 3: DATASET DE NUVENS DE PONTOS 3D (eps=2.1)")
    print("=" * 78)
    for slug, display_name, path in prepared_datasets:
        pts, norms, _ = readPointCloud(path)
        dist_bin, _ = computeCASINGDistances(
            pts, norms, density=DENSITY,
            threshold=BINARY_THRESHOLD, penalty_val=BINARY_PENALTY,
        )
        res_bin = evaluate_graph(dist_bin, epsilon=EPSILON)

        quad_results = {}
        for lam in LAMBDA_GRID:
            dist_q, _ = computeCASINGDistancesQuadratic(
                pts, norms, density=DENSITY, lambda_val=lam
            )
            quad_results[lam] = evaluate_graph(dist_q, epsilon=EPSILON)

        results[slug] = {
            "label": display_name,
            "n_points": len(pts),
            "binary": res_bin,
            "quadratic": quad_results,
        }
        if slug in ("trefoil_knot", "stanford_armadillo", "redwood_fragment"):
            cached_clouds[slug] = (display_name, pts, norms, res_bin, quad_results)

        print(
            f"{display_name:18s} (N={len(pts):4d}) | "
            f"Bin: e={res_bin['n_edges']:5d}, c={res_bin['n_components']:3d}, s1={res_bin['n_singletons']:3d} | "
            f"Q(0.5): e={quad_results[0.5]['n_edges']:5d}, c={quad_results[0.5]['n_components']:3d} | "
            f"Q(20): e={quad_results[20.0]['n_edges']:5d}, c={quad_results[20.0]['n_components']:3d}, s1={quad_results[20.0]['n_singletons']:3d} | "
            f"Q(36): e={quad_results[36.0]['n_edges']:5d}, c={quad_results[36.0]['n_components']:3d}, s1={quad_results[36.0]['n_singletons']:3d}"
        )
    return results, cached_clouds


# =============================================================================
# GERAÇÃO DE FIGURAS DE QUALIDADE PUBLICÁVEL
# =============================================================================

def _plot_3d_graph(
    ax,
    points: np.ndarray,
    edges,
    labels: np.ndarray,
    title: str,
    elev: float = 22,
    azim: float = 35,
    point_size: float = 7.0,
    edge_alpha: float = 0.28,
    edge_lw: float = 0.45,
    max_edges_draw: int = 8500,
    lim: float = 0.88,
):
    pts = points - points.mean(axis=0)
    scale = np.max(np.abs(pts))
    if scale > 0:
        pts = pts / scale

    colors = COMPONENT_COLORS[labels % len(COMPONENT_COLORS)]

    if len(edges) > 0:
        edges_arr = np.asarray(edges, dtype=np.int32)
        if len(edges_arr) > max_edges_draw:
            step = max(1, len(edges_arr) // max_edges_draw)
            edges_arr = edges_arr[::step]
        segments = np.stack([pts[edges_arr[:, 0]], pts[edges_arr[:, 1]]], axis=1)
        edge_colors = COMPONENT_COLORS[labels[edges_arr[:, 0]] % len(COMPONENT_COLORS)]
        lc = Line3DCollection(
            segments, colors=edge_colors, linewidths=edge_lw, alpha=edge_alpha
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
    ax.set_title(title, fontsize=8.8, pad=1, fontweight="bold")


def generate_penalty_curve_figure():
    os.makedirs(IMAGES_DIR, exist_ok=True)
    angles = np.linspace(0.0, 180.0, 721)
    theta_norm = angles / 180.0
    dots = np.cos(np.deg2rad(angles))

    p_bin = np.where(dots > BINARY_THRESHOLD, 1.0, BINARY_PENALTY)
    p_q05 = 1.0 + 0.5 * (theta_norm ** 2)
    p_q5 = 1.0 + 5.0 * (theta_norm ** 2)
    p_q20 = 1.0 + 20.0 * (theta_norm ** 2)
    p_q36 = 1.0 + 36.0 * (theta_norm ** 2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.1), dpi=300)

    # Painel (a): Visão geral 0-180°
    ax1.plot(angles, p_bin, color="#1f2937", lw=2.0, ls="--", label=r"Binária ($\tau=0.85,\ \gamma=10$)")
    ax1.plot(angles, p_q05, color="#2563eb", lw=1.8, label=r"Quadrática ($\lambda=0.5$, padrão)")
    ax1.plot(angles, p_q5, color="#16a34a", lw=1.8, label=r"Quadrática ($\lambda=5.0$)")
    ax1.plot(angles, p_q20, color="#ea580c", lw=1.9, label=r"Quadrática ($\lambda=20.0$)")
    ax1.plot(angles, p_q36, color="#dc2626", lw=1.9, label=r"Quadrática ($\lambda=36.0$)")
    ax1.axvline(np.rad2deg(np.arccos(BINARY_THRESHOLD)), color="#6b7280", ls=":", lw=1.0)
    ax1.axvline(90.0, color="#9ca3af", ls=":", lw=1.0)
    ax1.scatter([90.0, 90.0, 90.0], [1.125, 6.0, 10.0], color=["#2563eb", "#ea580c", "#dc2626"], s=24, zorder=5)
    ax1.annotate(r"$\theta_\tau \approx 31.8^\circ$", xy=(31.8, 5.2), xytext=(36, 5.4), fontsize=7.5, color="#374151")
    ax1.annotate(r"$90^\circ$: $P=10$", xy=(90, 10.0), xytext=(98, 10.8), fontsize=7.5, color="#dc2626")
    ax1.annotate(r"$90^\circ$: $P=6$", xy=(90, 6.0), xytext=(98, 5.5), fontsize=7.5, color="#ea580c")
    ax1.annotate(r"$90^\circ$: $P=1.125$", xy=(90, 1.125), xytext=(98, 1.8), fontsize=7.5, color="#2563eb")
    ax1.set_xlim(0, 180)
    ax1.set_ylim(0.5, 13.0)
    ax1.set_xticks([0, 45, 90, 135, 180])
    ax1.set_xlabel(r"Ângulo entre normais $\theta$ (graus)", fontsize=8.5)
    ax1.set_ylabel(r"Fator de penalidade $P(\theta)$", fontsize=8.5)
    ax1.set_title(r"(a) Comparação global ($0^\circ$ a $180^\circ$)", fontsize=9, fontweight="bold")
    ax1.grid(True, alpha=0.3, lw=0.6)
    ax1.legend(fontsize=6.9, loc="upper left", frameon=True, framealpha=0.92)

    # Painel (b): Zoom na região de curvatura suave e quina (0-95°)
    ax2.plot(angles, p_bin, color="#1f2937", lw=2.0, ls="--", label="Binária")
    ax2.plot(angles, p_q05, color="#2563eb", lw=1.8, label=r"$\lambda=0.5$")
    ax2.plot(angles, p_q5, color="#16a34a", lw=1.8, label=r"$\lambda=5.0$")
    ax2.plot(angles, p_q20, color="#ea580c", lw=1.9, label=r"$\lambda=20.0$")
    ax2.plot(angles, p_q36, color="#dc2626", lw=1.9, label=r"$\lambda=36.0$")
    ax2.axvspan(0, 31.8, color="#e0f2fe", alpha=0.45, label="Zona plana/suave")
    ax2.axvspan(31.8, 55.0, color="#fef3c7", alpha=0.45, label="Curvatura moderada")
    ax2.set_xlim(0, 95)
    ax2.set_ylim(0.5, 11.2)
    ax2.set_xticks([0, 15, 31.8, 45, 60, 90])
    ax2.set_xticklabels(["0°", "15°", "31.8°", "45°", "60°", "90°"], fontsize=7.5)
    ax2.set_xlabel(r"Ângulo entre normais $\theta$ (graus)", fontsize=8.5)
    ax2.set_ylabel(r"Fator de penalidade $P(\theta)$", fontsize=8.5)
    ax2.set_title(r"(b) Transição em curvatura moderada vs. quina de $90^\circ$", fontsize=9, fontweight="bold")
    ax2.grid(True, alpha=0.3, lw=0.6)
    ax2.legend(fontsize=6.8, loc="upper left", ncol=2, frameon=True, framealpha=0.92)

    plt.tight_layout()
    out = os.path.join(IMAGES_DIR, "figura4_curva_penalidade.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Figura] Salva {out}")


def generate_synthetic_comparison_figure(cached_clouds):
    os.makedirs(IMAGES_DIR, exist_ok=True)
    rows = [
        ("cube", "Cubo (900 pts)", 24, 38, 0.88),
        ("cylinder", "Cilindro (900 pts)", 20, 35, 0.82),
        ("cat", "Gato 3D (1050 pts)", 18, 40, 0.68),
    ]
    fig = plt.figure(figsize=(8.6, 8.0), dpi=300, facecolor="white")

    for r_idx, (shape, row_title, elev, azim, lim) in enumerate(rows):
        pts, norms, res_bin, quad_res = cached_clouds[shape]
        cols = [
            (f"{row_title}\nBinário: {res_bin['n_components']} comp., {res_bin['n_edges']} ar.", res_bin),
            (f"Quadrático ($\\lambda=0.5$)\n{quad_res[0.5]['n_components']} comp., {quad_res[0.5]['n_edges']} ar.", quad_res[0.5]),
            (f"Quadrático ($\\lambda=20.0$)\n{quad_res[20.0]['n_components']} comp., {quad_res[20.0]['n_edges']} ar.", quad_res[20.0]),
        ]
        for c_idx, (title, res) in enumerate(cols):
            ax = fig.add_subplot(3, 3, r_idx * 3 + c_idx + 1, projection="3d")
            _plot_3d_graph(
                ax, pts, res["edges"], res["labels"], title=title,
                elev=elev, azim=azim, point_size=7.5, edge_alpha=0.25, edge_lw=0.40,
                lim=lim,
            )

    plt.subplots_adjust(wspace=0.01, hspace=0.12)
    out = os.path.join(IMAGES_DIR, "figura5_comparacao_formas_sinteticas.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Figura] Salva {out}")


def generate_dataset_comparison_figure(cached_clouds):
    os.makedirs(IMAGES_DIR, exist_ok=True)
    rows = [
        ("trefoil_knot", "Trefoil Knot (1000 pts)", 26, 35, 0.78),
        ("stanford_armadillo", "Stanford Armadillo (1000 pts)", 14, -75, 0.68),
        ("redwood_fragment", "Redwood Fragment (1000 pts)", 25, -60, 0.68),
    ]
    fig = plt.figure(figsize=(8.6, 8.0), dpi=300, facecolor="white")

    for r_idx, (slug, row_title, elev, azim, lim) in enumerate(rows):
        _, pts, norms, res_bin, quad_res = cached_clouds[slug]
        # Ajusta eixos para orientação vertical intuitiva do Armadillo / Redwood
        pts_plot = pts.copy()
        if slug == "stanford_armadillo":
            pts_plot = pts[:, [0, 2, 1]]
        elif slug == "redwood_fragment":
            pts_plot = pts[:, [0, 2, 1]]
            pts_plot[:, 2] = -pts_plot[:, 2]

        cols = [
            (
                f"{row_title}\nBinário: {res_bin['n_components']} comp. ({res_bin['n_singletons']} isol.)",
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
                elev=elev, azim=azim, point_size=8.0, edge_alpha=0.22, edge_lw=0.38,
                lim=lim,
            )

    plt.subplots_adjust(wspace=0.01, hspace=0.12)
    out = os.path.join(IMAGES_DIR, "figura6_comparacao_datasets_reais.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Figura] Salva {out}")


def generate_normal_noise_figure(noise_results):
    os.makedirs(IMAGES_DIR, exist_ok=True)
    sigmas = sorted(noise_results.keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.1), dpi=300)

    # Painel (a): Componentes conexas vs sigma
    ax1.plot(
        sigmas, [noise_results[s]["binary"]["n_components"] for s in sigmas],
        "o--", color="#1f2937", lw=2.0, ms=5, label=r"Binário ($\tau=0.85,\ \gamma=10$)"
    )
    ax1.plot(
        sigmas, [noise_results[s]["quadratic"][0.5]["n_components"] for s in sigmas],
        "s-", color="#2563eb", lw=1.7, ms=4.5, label=r"Quadrático ($\lambda=0.5$)"
    )
    ax1.plot(
        sigmas, [noise_results[s]["quadratic"][20.0]["n_components"] for s in sigmas],
        "^-", color="#ea580c", lw=1.9, ms=5, label=r"Quadrático ($\lambda=20.0$)"
    )
    ax1.plot(
        sigmas, [noise_results[s]["quadratic"][36.0]["n_components"] for s in sigmas],
        "d-", color="#dc2626", lw=1.7, ms=4.5, label=r"Quadrático ($\lambda=36.0$)"
    )
    ax1.axhline(6, color="#16a34a", ls=":", lw=1.2, label="Ideal (6 faces)")
    ax1.set_xlabel(r"Desvio padrão do ruído nas normais ($\sigma_n$)", fontsize=8.5)
    ax1.set_ylabel("Componentes conexas", fontsize=8.5)
    ax1.set_title("(a) Fragmentação sob ruído nas normais", fontsize=9, fontweight="bold")
    ax1.grid(True, alpha=0.3, lw=0.6)
    ax1.legend(fontsize=7.0, loc="upper left", frameon=True)

    # Painel (b): Pontos isolados (singletons) vs sigma
    ax2.plot(
        sigmas, [noise_results[s]["binary"]["n_singletons"] for s in sigmas],
        "o--", color="#1f2937", lw=2.0, ms=5, label="Binário"
    )
    ax2.plot(
        sigmas, [noise_results[s]["quadratic"][0.5]["n_singletons"] for s in sigmas],
        "s-", color="#2563eb", lw=1.7, ms=4.5, label=r"Quadrático ($\lambda=0.5$)"
    )
    ax2.plot(
        sigmas, [noise_results[s]["quadratic"][20.0]["n_singletons"] for s in sigmas],
        "^-", color="#ea580c", lw=1.9, ms=5, label=r"Quadrático ($\lambda=20.0$)"
    )
    ax2.plot(
        sigmas, [noise_results[s]["quadratic"][36.0]["n_singletons"] for s in sigmas],
        "d-", color="#dc2626", lw=1.7, ms=4.5, label=r"Quadrático ($\lambda=36.0$)"
    )
    ax2.set_xlabel(r"Desvio padrão do ruído nas normais ($\sigma_n$)", fontsize=8.5)
    ax2.set_ylabel("Pontos isolados (singletons)", fontsize=8.5)
    ax2.set_title("(b) Explosão de pontos isolados sob ruído", fontsize=9, fontweight="bold")
    ax2.grid(True, alpha=0.3, lw=0.6)
    ax2.legend(fontsize=7.0, loc="upper left", frameon=True)

    plt.tight_layout()
    out = os.path.join(IMAGES_DIR, "figura7_ruido_normais.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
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
    synth_res, synth_clouds = run_synthetic_benchmark()
    noise_res = run_normal_noise_benchmark()
    ds_res, ds_clouds = run_dataset_benchmark(prepared)

    if not args.skipFigures:
        generate_penalty_curve_figure()
        generate_synthetic_comparison_figure(synth_clouds)
        generate_dataset_comparison_figure(ds_clouds)
        generate_normal_noise_figure(noise_res)

    print("\nConcluído com sucesso.")


if __name__ == "__main__":
    main()

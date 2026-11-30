import random
import numpy as np

from input import generateCubePointCloud
from casing_geometry import computeCASINGDistances
from experimental_utils import (
    apply_pairwise_feature_modulation,
    compute_local_pca,
    compute_surface_variation,
    count_cross_face_edges,
    evaluate_casing_graph,
    print_components_per_face,
    print_distribution_statistics,
    print_metric_by_face,
)


SEED = 1335
POINTS_PER_FACE = 150

K_NEIGHBORS = 15

EPSILON = 2.1

DENSITY = 0.0
THRESHOLD = 0.85
PENALTY_VAL = 10.0

NOISE_VALUES = [0.0, 0.10]
ALPHA_VALUES = [1.0, 2.0]

SV_PERCENTILE = 90


def compute_local_surface_variation(points, k_neighbors=15):
    """
    Calcula a Surface Variation local de cada ponto através de PCA
    (excluindo o próprio ponto): lambda_3 / (lambda_1 + lambda_2 + lambda_3).
    """
    eigenvalues, _ = compute_local_pca(points, k_neighbors=k_neighbors)
    return compute_surface_variation(eigenvalues)


def compute_surface_variation_distance(
    points,
    normals,
    surface_variation,
    alpha=1.0,
    original_dist_mat=None
):
    """
    Calcula a matriz de distância CASING modulada pela Surface Variation:
    d'ij = dij * (1 + alpha * (SV_i + SV_j) / 2).
    """
    return apply_pairwise_feature_modulation(
        points,
        normals,
        surface_variation,
        alpha=alpha,
        original_dist_mat=original_dist_mat,
        density=DENSITY,
        threshold=THRESHOLD,
        penalty_val=PENALTY_VAL,
    )


def compute_localized_surface_variation_distance(
    points,
    normals,
    surface_variation,
    alpha=1.0,
    percentile=90,
    original_dist_mat=None
):
    """
    Calcula a matriz de distância CASING aplicando Surface Variation apenas
    aos pontos no percentil informado ou acima dele.
    """
    cutoff = np.percentile(surface_variation, percentile)
    localized_sv = np.where(surface_variation >= cutoff, surface_variation, 0.0)

    original_dist_mat, modified_dist_mat, lower_tri = apply_pairwise_feature_modulation(
        points,
        normals,
        localized_sv,
        alpha=alpha,
        original_dist_mat=original_dist_mat,
        density=DENSITY,
        threshold=THRESHOLD,
        penalty_val=PENALTY_VAL,
    )
    return original_dist_mat, modified_dist_mat, lower_tri, cutoff


def analyze_components(points, dist_mat, name, epsilon=2.1):
    """Analisa arestas mantidas e componentes conexas para uma matriz de distância."""
    edges, adj_mat, n_components, labels = evaluate_casing_graph(dist_mat, epsilon=epsilon)

    print("\n" + "=" * 60)
    print(f"ANÁLISE — {name}")
    print("=" * 60)
    print(f"-> Epsilon: {epsilon}")
    print(f"-> Arestas mantidas: {len(edges)}")
    print(f"-> Componentes identificadas: {n_components}")

    return edges, adj_mat, n_components, labels


def analyze_cross_face_edges(edges, points_per_face=150):
    """Verifica quantas arestas conectam pontos da mesma face ou de faces diferentes."""
    same_face, cross_face = count_cross_face_edges(edges, points_per_face=points_per_face)
    total = same_face + cross_face

    print("\nAnálise das arestas:")
    print(f"-> Arestas intra-face: {same_face}")
    print(f"-> Arestas entre faces: {cross_face}")
    if total > 0:
        percentage = 100.0 * cross_face / total
        print(f"-> Percentual entre faces: {percentage:.4f}%")

    return cross_face


def analyze_components_per_face(labels, points_per_face=150):
    """Exibe os tamanhos das componentes dentro de cada face do cubo."""
    print_components_per_face(labels, points_per_face=points_per_face)


def print_surface_variation_statistics(surface_variation):
    """Exibe estatísticas descritivas da Surface Variation."""
    print_distribution_statistics(surface_variation, "ANÁLISE DA SURFACE VARIATION")


def analyze_surface_variation_by_face(surface_variation, points_per_face=150):
    """Exibe estatísticas da Surface Variation separadamente para cada face."""
    print_metric_by_face(
        surface_variation,
        "SURFACE VARIATION POR FACE",
        points_per_face=points_per_face,
    )


def main():
    print("\n" + "=" * 60)
    print("CASING — ETAPA 4")
    print("EXPERIMENTO DE SURFACE VARIATION")
    print("=" * 60)

    print("\nConfiguração:")
    print(f"-> Cubo: {POINTS_PER_FACE * 6} pontos")
    print(f"-> Pontos por face: {POINTS_PER_FACE}")
    print(f"-> KNN para PCA: {K_NEIGHBORS}")
    print(f"-> Epsilon: {EPSILON}")
    print(f"-> Ruído testado: {NOISE_VALUES}")
    print(f"-> Alpha testados: {ALPHA_VALUES}")
    print(f"-> Percentil da SV localizada: {SV_PERCENTILE}")
    print("\n-> CASING original será comparado com CASING + Surface Variation.")
    print("-> A implementação principal do CASING não será modificada.")

    for noise in NOISE_VALUES:
        print("\n" + "=" * 60)
        print(f"TESTE COM RUÍDO = {noise}")
        print("=" * 60)

        print("\n" + "=" * 60)
        print("GERAÇÃO DO CUBO")
        print("=" * 60)

        random.seed(SEED)
        np.random.seed(SEED)

        points, normals, _ = generateCubePointCloud(
            n_points_per_face=POINTS_PER_FACE,
            noise_std=noise,
        )
        print(f"-> Ruído gaussiano aplicado: {noise}")
        print("-> Normais fornecidas pelo cubo sintético.")

        print("\n" + "=" * 60)
        print("CÁLCULO DA SURFACE VARIATION")
        print("=" * 60)

        surface_variation = compute_local_surface_variation(points, k_neighbors=K_NEIGHBORS)
        print("-> PCA local calculada para todos os pontos.")

        print_surface_variation_statistics(surface_variation)
        analyze_surface_variation_by_face(surface_variation, points_per_face=POINTS_PER_FACE)

        print("\n" + "=" * 60)
        print("CASING ORIGINAL")
        print("=" * 60)

        original_dist_mat, _ = computeCASINGDistances(
            points,
            normals,
            density=DENSITY,
            threshold=THRESHOLD,
            penalty_val=PENALTY_VAL,
        )

        original_edges, _, original_components, original_labels = analyze_components(
            points, original_dist_mat, "CASING ORIGINAL", epsilon=EPSILON
        )
        original_cross_face = analyze_cross_face_edges(
            original_edges, points_per_face=POINTS_PER_FACE
        )
        analyze_components_per_face(original_labels, points_per_face=POINTS_PER_FACE)

        print("\n" + "=" * 60)
        print("RESULTADOS DA SURFACE VARIATION")
        print("=" * 60)
        print("\nAlpha | Arestas | Componentes | Cross-face")
        print("-" * 45)

        for alpha in ALPHA_VALUES:
            _, modified_dist_mat, _ = compute_surface_variation_distance(
                points,
                normals,
                surface_variation,
                alpha=alpha,
                original_dist_mat=original_dist_mat,
            )
            modified_edges, _, modified_components, modified_labels = analyze_components(
                points,
                modified_dist_mat,
                f"CASING + SURFACE VARIATION (alpha={alpha})",
                epsilon=EPSILON,
            )
            cross_face = analyze_cross_face_edges(
                modified_edges, points_per_face=POINTS_PER_FACE
            )
            analyze_components_per_face(modified_labels, points_per_face=POINTS_PER_FACE)
            print(
                f"{alpha:5.1f} | {len(modified_edges):7d} | "
                f"{modified_components:12d} | {cross_face:10d}"
            )

        print("\n" + "=" * 60)
        print("SURFACE VARIATION LOCALIZADA")
        print("=" * 60)
        print(
            f"-> Apenas os {100 - SV_PERCENTILE:.0f}% maiores valores "
            "de Surface Variation serão utilizados."
        )
        print("\nAlpha | Arestas | Componentes | Cross-face")
        print("-" * 45)

        for alpha in ALPHA_VALUES:
            _, localized_dist_mat, _, cutoff = compute_localized_surface_variation_distance(
                points,
                normals,
                surface_variation,
                alpha=alpha,
                percentile=SV_PERCENTILE,
                original_dist_mat=original_dist_mat,
            )
            localized_edges, _, localized_components, localized_labels = analyze_components(
                points,
                localized_dist_mat,
                f"CASING + SV LOCALIZADA (alpha={alpha})",
                epsilon=EPSILON,
            )
            localized_cross_face = analyze_cross_face_edges(
                localized_edges, points_per_face=POINTS_PER_FACE
            )
            analyze_components_per_face(localized_labels, points_per_face=POINTS_PER_FACE)
            print(
                f"{alpha:5.1f} | {len(localized_edges):7d} | "
                f"{localized_components:12d} | {localized_cross_face:10d}"
            )
            print(f"-> Cutoff SV: {cutoff:.6f}")

        print("\n" + "=" * 60)
        print("RESUMO DO TESTE")
        print("=" * 60)
        print(f"-> Ruído: {noise}")
        print(
            f"-> CASING original: {len(original_edges)} arestas | "
            f"{original_components} componentes | {original_cross_face} cross-face"
        )
        print("-> Surface Variation foi testada sem alterar a implementação principal.")
        print(
            f"-> Surface Variation localizada utiliza apenas o percentil {SV_PERCENTILE} ou superior."
        )

    print("\n" + "=" * 60)
    print("FIM DO EXPERIMENTO")
    print("=" * 60)
    print(
        "-> Objetivo: verificar se a Surface Variation localizada aumenta "
        "a robustez do CASING sob ruído elevado."
    )
    print("-> Nenhuma alteração foi feita na implementação principal do CASING.")
    print("=" * 60)


if __name__ == "__main__":
    main()
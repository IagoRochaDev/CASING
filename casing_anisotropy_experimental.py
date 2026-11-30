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


# ======================================================================
# CONFIGURAÇÃO
# ======================================================================

SEED = 1335
POINTS_PER_FACE = 150
K_NEIGHBORS = 15

EPSILON = 2.1

DENSITY = 0.0
THRESHOLD = 0.85
PENALTY_VAL = 10.0

ALPHA_VALUES = [1.0, 2.0]


# ======================================================================
# PCA LOCAL E MEDIDAS GEOMÉTRICAS
# ======================================================================

def computeLocalPCA(points, k_neighbors=15):
    """Calcula a PCA local (autovalores e autovetores) via experimental_utils."""
    return compute_local_pca(points, k_neighbors=k_neighbors)


def printStatistics(values, name):
    """Exibe estatísticas descritivas de um vetor de métricas."""
    print_distribution_statistics(values, name)


def computeSurfaceVariation(eigenvalues):
    """Calcula a Surface Variation com proteção contra divisão por zero."""
    return compute_surface_variation(eigenvalues)


def computeAnisotropy(eigenvalues):
    """Calcula a anisotropia tradicional (lambda_1 - lambda_2) / lambda_1."""
    lambda_1 = eigenvalues[:, 0]
    lambda_2 = eigenvalues[:, 1]
    return np.divide(
        lambda_1 - lambda_2,
        lambda_1,
        out=np.zeros(len(eigenvalues), dtype=float),
        where=lambda_1 > 1e-12
    )


def computeOrientationIndicator(eigenvectors):
    """
    Mede o desvio do primeiro autovetor em relação ao eixo cartesiano mais próximo.

    Valor próximo de 0: forte alinhamento.
    Valor maior: maior desvio da orientação principal local.
    """
    principal_vectors = eigenvectors[:, :, 0]
    maximum_alignment = np.max(np.abs(principal_vectors), axis=1)
    return 1.0 - maximum_alignment


# ======================================================================
# DISTÂNCIA ATÉ A QUINA (12 ARESTAS DE 90° DO CUBO [0, 1]^3)
# ======================================================================

def computeDistanceToNearestCorner(points):
    """
    Calcula a distância euclidiana de cada ponto até a aresta (quina de 90°)
    mais próxima entre as 12 arestas do cubo unitário [0, 1]^3.
    """
    edges = np.array([
        # 4 arestas paralelas ao eixo X
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]],
        [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
        # 4 arestas paralelas ao eixo Y
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[0.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
        [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
        [[1.0, 0.0, 1.0], [1.0, 1.0, 1.0]],
        # 4 arestas paralelas ao eixo Z
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.0, 1.0, 0.0], [0.0, 1.0, 1.0]],
        [[1.0, 0.0, 0.0], [1.0, 0.0, 1.0]],
        [[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]],
    ])

    a = edges[:, 0, :]
    ab = edges[:, 1, :] - a
    ab_sq = np.sum(ab * ab, axis=1)

    distances = np.zeros(len(points))
    for i, point in enumerate(points):
        ap = point - a
        t = np.clip(np.sum(ap * ab, axis=1) / ab_sq, 0.0, 1.0)
        proj = a + t[:, np.newaxis] * ab
        distances[i] = np.min(np.linalg.norm(point - proj, axis=1))

    return distances


# ======================================================================
# ANÁLISES EXPLORATÓRIAS
# ======================================================================

def analyzeByFace(values, name):
    """Exibe estatísticas por face do cubo sintético."""
    print_metric_by_face(values, f"ANÁLISE POR FACE — {name}", points_per_face=POINTS_PER_FACE)


def analyzeByCornerDistance(values, corner_distances, name):
    """Agrupa uma métrica por faixas de distância à aresta mais próxima."""
    print("\n" + "=" * 60)
    print(f"ANÁLISE — {name} POR DISTÂNCIA À QUINA")
    print("=" * 60)

    bins = [
        (0.00, 0.05),
        (0.05, 0.10),
        (0.10, 0.20),
        (0.20, 0.30),
        (0.30, np.inf),
    ]

    for lower, upper in bins:
        mask = (corner_distances >= lower) & (corner_distances < upper)
        count = int(np.sum(mask))
        if count == 0:
            continue
        selected = values[mask]
        print(
            f"{lower:.2f} - {upper:.2f}: {count:4d} pontos | "
            f"{name.lower()} média = {np.mean(selected):.6f} | "
            f"mediana = {np.median(selected):.6f}"
        )


def analyzeEigenvaluesByCornerDistance(eigenvalues, corner_distances):
    """Agrupa os autovalores da PCA por faixas de distância à aresta mais próxima."""
    print("\n" + "=" * 60)
    print("AUTOVALORES POR DISTÂNCIA À QUINA")
    print("=" * 60)

    bins = [
        (0.00, 0.05),
        (0.05, 0.10),
        (0.10, 0.20),
        (0.20, 0.30),
        (0.30, np.inf),
    ]

    print("\nFaixa de distância | Pontos | lambda_1 | lambda_2 | lambda_3")
    print("-" * 60)

    for lower, upper in bins:
        mask = (corner_distances >= lower) & (corner_distances < upper)
        count = int(np.sum(mask))
        if count == 0:
            continue
        vals = eigenvalues[mask]
        l1, l2, l3 = vals[:, 0], vals[:, 1], vals[:, 2]
        print(
            f"{lower:.2f} - {upper:.2f}: {count:6d} | "
            f"{np.mean(l1):.6f} | {np.mean(l2):.6f} | {np.mean(l3):.6f}"
        )
        print(
            f"                   mediana:           "
            f"{np.median(l1):.6f} | {np.median(l2):.6f} | {np.median(l3):.6f}"
        )


def analyzeExtremePoints(points, values, corner_distances, name):
    """Lista os 10 pontos com maior valor para a métrica especificada."""
    print("\n" + "=" * 60)
    print(f"PONTOS COM MAIOR {name.upper()}")
    print("=" * 60)

    indices = np.argsort(values)[::-1]
    for rank, index in enumerate(indices[:10], start=1):
        print(
            f"#{rank:02d} -> ponto = {index} | "
            f"{name.lower()} = {values[index]:.6f} | "
            f"distância até quina = {corner_distances[index]:.6f} | "
            f"ponto = {points[index]}"
        )


# ======================================================================
# DISTÂNCIAS MODIFICADAS (LAMBDA_3 E ORIENTAÇÃO)
# ======================================================================

def computeLambda3Distance(points, normals, eigenvalues, alpha=1.0, original_dist_mat=None):
    """Testa lambda_3 diretamente na distância CASING: d'ij = dij * (1 + alpha * (l3_i + l3_j) / 2)."""
    return apply_pairwise_feature_modulation(
        points,
        normals,
        eigenvalues[:, 2],
        alpha=alpha,
        original_dist_mat=original_dist_mat,
        density=DENSITY,
        threshold=THRESHOLD,
        penalty_val=PENALTY_VAL,
    )


def computeOrientationDistance(
    points, normals, orientation_indicator, alpha=1.0, original_dist_mat=None
):
    """Testa o indicador de orientação na distância CASING: d'ij = dij * (1 + alpha * (oi + oj) / 2)."""
    return apply_pairwise_feature_modulation(
        points,
        normals,
        orientation_indicator,
        alpha=alpha,
        original_dist_mat=original_dist_mat,
        density=DENSITY,
        threshold=THRESHOLD,
        penalty_val=PENALTY_VAL,
    )


# ======================================================================
# ANÁLISE DE CONECTIVIDADE
# ======================================================================

def analyzeCasingDistance(dist_mat, name, epsilon=2.1):
    """Avalia arestas mantidas, componentes conexas, arestas entre faces e componentes por face."""
    edges, _, n_components, labels = evaluate_casing_graph(dist_mat, epsilon=epsilon)
    _, cross_face = count_cross_face_edges(edges, points_per_face=POINTS_PER_FACE)

    print("\n" + "=" * 60)
    print(f"ANÁLISE — {name}")
    print("=" * 60)
    print(f"-> Epsilon: {epsilon}")
    print(f"-> Arestas mantidas: {len(edges)}")
    print(f"-> Componentes: {n_components}")
    print(f"-> Arestas entre faces: {cross_face}")
    print_components_per_face(labels, points_per_face=POINTS_PER_FACE)

    return edges, n_components, cross_face


# ======================================================================
# MAIN
# ======================================================================

def main():
    print("\n" + "=" * 60)
    print("CASING — ETAPA 4")
    print("CONSOLIDAÇÃO DOS EXPERIMENTOS DE ANISOTROPIA")
    print("=" * 60)

    print("\nConfiguração:")
    print(f"-> Cubo: {POINTS_PER_FACE * 6} pontos")
    print(f"-> Pontos por face: {POINTS_PER_FACE}")
    print(f"-> KNN para PCA: {K_NEIGHBORS}")
    print(f"-> Epsilon de referência: {EPSILON}")
    print("\n-> Esta etapa investiga medidas geométricas locais derivadas da PCA.")
    print("-> Nenhuma medida experimental altera a implementação principal do CASING.")

    print("\n" + "=" * 60)
    print("GERAÇÃO DO MODELO SINTÉTICO")
    print("=" * 60)

    random.seed(SEED)
    np.random.seed(SEED)

    points, normals, _ = generateCubePointCloud(n_points_per_face=POINTS_PER_FACE)
    print(f"-> Modelo sintético gerado: {len(points)} pontos.")
    print("-> Modelo composto por seis superfícies planas.")
    print("-> Normais analíticas fornecidas.")

    print("\n" + "=" * 60)
    print("CÁLCULO DA PCA LOCAL")
    print("=" * 60)

    eigenvalues, eigenvectors = computeLocalPCA(points, k_neighbors=K_NEIGHBORS)
    print("-> PCA local calculada para todos os pontos.")

    printStatistics(eigenvalues[:, 0], "lambda_1")
    printStatistics(eigenvalues[:, 1], "lambda_2")
    printStatistics(eigenvalues[:, 2], "lambda_3")

    surface_variation = computeSurfaceVariation(eigenvalues)
    printStatistics(surface_variation, "SURFACE VARIATION")

    anisotropy = computeAnisotropy(eigenvalues)
    printStatistics(anisotropy, "ANISOTROPIA LOCAL")

    orientation_indicator = computeOrientationIndicator(eigenvectors)
    printStatistics(orientation_indicator, "INDICADOR DE ORIENTAÇÃO LOCAL")

    analyzeByFace(surface_variation, "SURFACE VARIATION")
    analyzeByFace(anisotropy, "ANISOTROPIA")
    analyzeByFace(orientation_indicator, "ORIENTAÇÃO LOCAL")

    print("\n" + "=" * 60)
    print("DISTÂNCIA À QUINA MAIS PRÓXIMA")
    print("=" * 60)

    corner_distances = computeDistanceToNearestCorner(points)
    print(f"-> Mínimo:  {np.min(corner_distances):.6f}")
    print(f"-> Máximo:  {np.max(corner_distances):.6f}")
    print(f"-> Média:   {np.mean(corner_distances):.6f}")
    print(f"-> Mediana: {np.median(corner_distances):.6f}")

    analyzeByCornerDistance(anisotropy, corner_distances, "ANISOTROPIA")
    analyzeByCornerDistance(surface_variation, corner_distances, "SURFACE VARIATION")
    analyzeByCornerDistance(orientation_indicator, corner_distances, "ORIENTAÇÃO")
    analyzeEigenvaluesByCornerDistance(eigenvalues, corner_distances)

    analyzeExtremePoints(points, anisotropy, corner_distances, "ANISOTROPIA")
    analyzeExtremePoints(points, surface_variation, corner_distances, "SURFACE VARIATION")
    analyzeExtremePoints(points, orientation_indicator, corner_distances, "DESVIO DE ORIENTAÇÃO")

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
    analyzeCasingDistance(original_dist_mat, "CASING ORIGINAL", epsilon=EPSILON)

    print("\n" + "=" * 60)
    print("CASING + LAMBDA_3")
    print("=" * 60)
    print("\nAlpha | Arestas | Componentes | Cross-face")
    print("-" * 45)

    for alpha in ALPHA_VALUES:
        _, lambda3_dist_mat, _ = computeLambda3Distance(
            points, normals, eigenvalues, alpha=alpha, original_dist_mat=original_dist_mat
        )
        lambda3_edges, lambda3_components, lambda3_cross_face = analyzeCasingDistance(
            lambda3_dist_mat, f"CASING + LAMBDA_3 (alpha={alpha})", epsilon=EPSILON
        )
        print(
            f"{alpha:5.1f} | {len(lambda3_edges):7d} | "
            f"{lambda3_components:12d} | {lambda3_cross_face:10d}"
        )

    print("\n" + "=" * 60)
    print("CASING + ORIENTAÇÃO LOCAL")
    print("=" * 60)
    print("\nAlpha | Arestas | Componentes | Cross-face")
    print("-" * 45)

    for alpha in ALPHA_VALUES:
        _, orientation_dist_mat, _ = computeOrientationDistance(
            points,
            normals,
            orientation_indicator,
            alpha=alpha,
            original_dist_mat=original_dist_mat,
        )
        orientation_edges, orientation_components, orientation_cross_face = analyzeCasingDistance(
            orientation_dist_mat, f"CASING + ORIENTAÇÃO (alpha={alpha})", epsilon=EPSILON
        )
        print(
            f"{alpha:5.1f} | {len(orientation_edges):7d} | "
            f"{orientation_components:12d} | {orientation_cross_face:10d}"
        )

    print("\n" + "=" * 60)
    print("CONCLUSÃO EXPERIMENTAL")
    print("=" * 60)
    print("-> A PCA local foi utilizada para caracterizar a estrutura geométrica local do cubo.")
    print("-> Foram analisados lambda_1, lambda_2 e lambda_3.")
    print("-> A Surface Variation apresentou sensibilidade à proximidade das quinas.")
    print(
        "-> A anisotropia tradicional (lambda_1 - lambda_2) / lambda_1 "
        "não apresentou comportamento claramente relacionado às quinas."
    )
    print(
        "-> lambda_3 apresentou comportamento sensível à proximidade das quinas, "
        "mas sua incorporação direta à distância CASING produziu efeito praticamente nulo "
        "na conectividade."
    )
    print(
        "-> O indicador baseado na orientação do primeiro autovetor também não "
        "apresentou tendência clara em relação à proximidade das quinas."
    )
    print(
        "-> A orientação com alpha=1 e alpha=2 reduziu consideravelmente o número de arestas "
        "e provocou fragmentação da Face 3 (7 componentes)."
    )
    print(
        "-> Portanto, nenhuma das medidas testadas apresentou ganho de segmentação "
        "sobre o CASING original no cubo sintético."
    )
    print("-> As modificações permanecem exclusivamente experimentais.")
    print("-> A implementação principal do CASING não foi modificada.")
    print("=" * 60)


if __name__ == "__main__":
    main()
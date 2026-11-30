"""
Utilitários compartilhados exclusivamente pelos scripts experimentais do CASING.

Mantido separado de `utils.py` para preservar o isolamento entre a implementação
principal do CASING e as rotinas de investigação experimental.
"""

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from casing_geometry import computeCASINGDistances
from main import extractSINGEdges


def compute_local_pca(points: np.ndarray, k_neighbors: int = 15):
    """
    Calcula a PCA local (autovalores e autovetores ordenados de forma decrescente:
    lambda_1 >= lambda_2 >= lambda_3) para cada ponto usando os k vizinhos mais próximos,
    excluindo o próprio ponto.
    """
    n_points = len(points)
    tree = cKDTree(points)

    eigenvalues = np.zeros((n_points, 3), dtype=float)
    eigenvectors = np.zeros((n_points, 3, 3), dtype=float)

    for i in range(n_points):
        _, indices = tree.query(points[i], k=k_neighbors + 1)
        neighborhood = points[indices[1:]]
        centered = neighborhood - np.mean(neighborhood, axis=0)
        covariance = np.cov(centered, rowvar=False)

        values, vectors = np.linalg.eigh(covariance)
        order = np.argsort(values)[::-1]
        eigenvalues[i] = values[order]
        eigenvectors[i] = vectors[:, order]

    return eigenvalues, eigenvectors


def compute_surface_variation(eigenvalues: np.ndarray) -> np.ndarray:
    """
    Calcula a Surface Variation: lambda_3 / (lambda_1 + lambda_2 + lambda_3),
    com proteção contra divisão por zero.
    """
    total = np.sum(eigenvalues, axis=1)
    return np.divide(
        eigenvalues[:, 2],
        total,
        out=np.zeros(len(eigenvalues), dtype=float),
        where=total > 1e-12
    )


def apply_pairwise_feature_modulation(
    points: np.ndarray,
    normals: np.ndarray,
    feature_values: np.ndarray,
    alpha: float = 1.0,
    original_dist_mat: np.ndarray | None = None,
    density: float = 0.0,
    threshold: float = 0.85,
    penalty_val: float = 10.0
):
    """
    Modula a matriz de distâncias CASING pelo fator simétrico:

        d'_ij = d_ij * (1 + alpha * (f_i + f_j) / 2)

    Reutiliza `original_dist_mat` quando fornecida e retorna
    `(original_dist_mat, modified_dist_mat, lower_tri)`.
    """
    if original_dist_mat is None:
        original_dist_mat, _ = computeCASINGDistances(
            points,
            normals,
            density=density,
            threshold=threshold,
            penalty_val=penalty_val
        )

    n_points = len(points)
    pair_mean = 0.5 * (feature_values[:, np.newaxis] + feature_values[np.newaxis, :])
    modified_dist_mat = original_dist_mat * (1.0 + alpha * pair_mean)
    np.fill_diagonal(modified_dist_mat, 0.0)

    lower_tri = [
        modified_dist_mat[i, :i].tolist()
        for i in range(n_points)
    ]

    return original_dist_mat, modified_dist_mat, lower_tri


def evaluate_casing_graph(dist_mat: np.ndarray, epsilon: float = 2.1):
    """
    Extrai as arestas estáveis do grafo CASING e identifica as componentes conexas.
    """
    edges, adj_mat = extractSINGEdges(dist_mat, epsilon=epsilon)
    n_components, labels = connected_components(
        csgraph=adj_mat,
        directed=False,
        return_labels=True
    )
    return edges, adj_mat, n_components, labels


def count_cross_face_edges(edges, points_per_face: int = 150):
    """
    Conta quantas arestas conectam pontos da mesma face e de faces diferentes
    no cubo sintético de referência.
    """
    same_face = 0
    cross_face = 0
    for i, j in edges:
        if (i // points_per_face) == (j // points_per_face):
            same_face += 1
        else:
            cross_face += 1
    return same_face, cross_face


def get_components_per_face(
    labels: np.ndarray,
    points_per_face: int = 150,
    n_faces: int = 6
):
    """
    Retorna, para cada face do cubo sintético, a lista ordenada (decrescente)
    dos tamanhos das componentes conexas presentes naquela face.
    """
    per_face = []
    for face in range(n_faces):
        start = face * points_per_face
        end = start + points_per_face
        face_labels = labels[start:end]
        _, counts = np.unique(face_labels, return_counts=True)
        per_face.append([int(c) for c in sorted(counts, reverse=True)])
    return per_face


def print_components_per_face(
    labels: np.ndarray,
    points_per_face: int = 150,
    n_faces: int = 6
):
    """Exibe os tamanhos das componentes conexas por face do cubo sintético."""
    print("\nComponentes por face:")
    for face, sizes in enumerate(get_components_per_face(labels, points_per_face, n_faces)):
        print(f"Face {face}: {sizes}")


def print_distribution_statistics(values: np.ndarray, title: str):
    """Exibe estatísticas descritivas (min, max, média, mediana e percentis)."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(f"-> Mínimo:  {np.min(values):.6f}")
    print(f"-> Máximo:  {np.max(values):.6f}")
    print(f"-> Média:   {np.mean(values):.6f}")
    print(f"-> Mediana: {np.median(values):.6f}")
    print(f"-> P25:     {np.percentile(values, 25):.6f}")
    print(f"-> P75:     {np.percentile(values, 75):.6f}")
    print(f"-> P90:     {np.percentile(values, 90):.6f}")
    print(f"-> P95:     {np.percentile(values, 95):.6f}")


def print_metric_by_face(
    values: np.ndarray,
    title: str,
    points_per_face: int = 150,
    n_faces: int = 6
):
    """Exibe estatísticas descritivas de uma métrica separadamente por face do cubo."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    for face in range(n_faces):
        start = face * points_per_face
        end = start + points_per_face
        face_values = values[start:end]
        print(f"\nFace {face}:")
        print(f"-> Pontos:   {len(face_values)}")
        print(f"-> Mínimo:   {np.min(face_values):.6f}")
        print(f"-> Máximo:   {np.max(face_values):.6f}")
        print(f"-> Média:    {np.mean(face_values):.6f}")
        print(f"-> Mediana:  {np.median(face_values):.6f}")

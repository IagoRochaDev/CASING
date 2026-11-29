import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

from input import generateCubePointCloud
from casing_geometry import computeCASINGDistances
from main import extractSINGEdges


# ======================================================================
# CONFIGURAÇÃO
# ======================================================================

POINTS_PER_FACE = 150
K_NEIGHBORS = 15

EPSILON = 2.1

DENSITY = 0.0
THRESHOLD = 0.85
PENALTY_VAL = 10.0

ALPHA_VALUES = [1.0, 2.0]


# ======================================================================
# PCA LOCAL
# ======================================================================

def computeLocalPCA(
    points,
    k_neighbors=15
):
    """
    Calcula a PCA local para cada ponto.

    Retorna:

        eigenvalues:
            lambda_1, lambda_2, lambda_3

        eigenvectors:
            autovetores associados às três
            direções principais.
    """

    n_points = len(points)

    tree = cKDTree(points)

    eigenvalues = np.zeros(
        (n_points, 3)
    )

    eigenvectors = np.zeros(
        (n_points, 3, 3)
    )

    for i in range(n_points):

        _, indices = tree.query(
            points[i],
            k=k_neighbors + 1
        )

        indices = indices[
            1:
        ]

        neighborhood = points[
            indices
        ]

        centered = (
            neighborhood
            -
            np.mean(
                neighborhood,
                axis=0
            )
        )

        covariance = np.cov(
            centered,
            rowvar=False
        )

        values, vectors = np.linalg.eigh(
            covariance
        )

        order = np.argsort(
            values
        )[::-1]

        values = values[
            order
        ]

        vectors = vectors[
            :, order
        ]

        eigenvalues[i] = values
        eigenvectors[i] = vectors

    return (
        eigenvalues,
        eigenvectors
    )


# ======================================================================
# ESTATÍSTICAS
# ======================================================================

def printStatistics(
    values,
    name
):
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(
        f"-> Mínimo:  "
        f"{np.min(values):.6f}"
    )

    print(
        f"-> Máximo:  "
        f"{np.max(values):.6f}"
    )

    print(
        f"-> Média:   "
        f"{np.mean(values):.6f}"
    )

    print(
        f"-> Mediana: "
        f"{np.median(values):.6f}"
    )

    print(
        f"-> P25:     "
        f"{np.percentile(values, 25):.6f}"
    )

    print(
        f"-> P75:     "
        f"{np.percentile(values, 75):.6f}"
    )

    print(
        f"-> P90:     "
        f"{np.percentile(values, 90):.6f}"
    )

    print(
        f"-> P95:     "
        f"{np.percentile(values, 95):.6f}"
    )


# ======================================================================
# SURFACE VARIATION
# ======================================================================

def computeSurfaceVariation(
    eigenvalues
):
    total = np.sum(
        eigenvalues,
        axis=1
    )

    surface_variation = (
        eigenvalues[:, 2]
        /
        total
    )

    return surface_variation


# ======================================================================
# ANISOTROPIA
# ======================================================================

def computeAnisotropy(
    eigenvalues
):
    lambda_1 = eigenvalues[:, 0]
    lambda_2 = eigenvalues[:, 1]

    anisotropy = (
        lambda_1 -
        lambda_2
    ) / lambda_1

    return anisotropy


# ======================================================================
# INDICADOR DE ORIENTAÇÃO
# ======================================================================

def computeOrientationIndicator(
    eigenvectors
):
    """
    Mede o desvio do primeiro autovetor
    em relação ao eixo cartesiano mais próximo.

    Valor próximo de 0:
        forte alinhamento.

    Valor maior:
        maior desvio da orientação
        principal local.
    """

    principal_vectors = (
        eigenvectors[:, :, 0]
    )

    absolute_vectors = np.abs(
        principal_vectors
    )

    maximum_alignment = np.max(
        absolute_vectors,
        axis=1
    )

    orientation_indicator = (
        1.0 -
        maximum_alignment
    )

    return orientation_indicator


# ======================================================================
# DISTÂNCIA ATÉ A QUINA
# ======================================================================

def computeDistanceToNearestCorner(
    points
):
    corners = np.array([
        [0, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 1],
        [1, 0, 0],
        [1, 0, 1],
        [1, 1, 0],
        [1, 1, 1]
    ])

    distances = np.zeros(
        len(points)
    )

    for i, point in enumerate(points):

        distances[i] = np.min(
            np.linalg.norm(
                corners - point,
                axis=1
            )
        )

    return distances


# ======================================================================
# ANÁLISE POR FACE
# ======================================================================

def analyzeByFace(
    values,
    name
):
    print("\n" + "=" * 60)
    print(
        f"ANÁLISE POR FACE — {name}"
    )
    print("=" * 60)

    for face in range(6):

        start = (
            face *
            POINTS_PER_FACE
        )

        end = (
            start +
            POINTS_PER_FACE
        )

        face_values = values[
            start:end
        ]

        print(
            f"\nFace {face}:"
        )

        print(
            f"-> Pontos:   "
            f"{len(face_values)}"
        )

        print(
            f"-> Mínimo:   "
            f"{np.min(face_values):.6f}"
        )

        print(
            f"-> Máximo:   "
            f"{np.max(face_values):.6f}"
        )

        print(
            f"-> Média:    "
            f"{np.mean(face_values):.6f}"
        )

        print(
            f"-> Mediana:  "
            f"{np.median(face_values):.6f}"
        )


# ======================================================================
# ANÁLISE POR DISTÂNCIA À QUINA
# ======================================================================

def analyzeByCornerDistance(
    values,
    corner_distances,
    name
):
    print("\n" + "=" * 60)
    print(
        f"ANÁLISE — {name} POR DISTÂNCIA À QUINA"
    )
    print("=" * 60)

    bins = [
        (0.00, 0.05),
        (0.05, 0.10),
        (0.10, 0.20),
        (0.20, 0.30),
        (0.30, np.inf)
    ]

    for lower, upper in bins:

        mask = (
            (corner_distances >= lower)
            &
            (corner_distances < upper)
        )

        count = np.sum(
            mask
        )

        if count == 0:
            continue

        selected = values[
            mask
        ]

        print(
            f"{lower:.2f} - "
            f"{upper:.2f}: "
            f"{count:4d} pontos | "
            f"{name.lower()} média = "
            f"{np.mean(selected):.6f} | "
            f"mediana = "
            f"{np.median(selected):.6f}"
        )


# ======================================================================
# ANÁLISE DOS AUTOVALORES POR DISTÂNCIA À QUINA
# ======================================================================

def analyzeEigenvaluesByCornerDistance(
    eigenvalues,
    corner_distances
):
    print("\n" + "=" * 60)
    print(
        "AUTOVALORES POR DISTÂNCIA À QUINA"
    )
    print("=" * 60)

    bins = [
        (0.00, 0.05),
        (0.05, 0.10),
        (0.10, 0.20),
        (0.20, 0.30),
        (0.30, np.inf)
    ]

    print(
        "\nFaixa de distância | Pontos | "
        "lambda_1 | lambda_2 | lambda_3"
    )

    print(
        "------------------------------------------------------------"
    )

    for lower, upper in bins:

        mask = (
            (corner_distances >= lower)
            &
            (corner_distances < upper)
        )

        count = np.sum(
            mask
        )

        if count == 0:
            continue

        values = eigenvalues[
            mask
        ]

        lambda_1 = values[:, 0]
        lambda_2 = values[:, 1]
        lambda_3 = values[:, 2]

        print(
            f"{lower:.2f} - "
            f"{upper:.2f}: "
            f"{count:6d} | "
            f"{np.mean(lambda_1):.6f} | "
            f"{np.mean(lambda_2):.6f} | "
            f"{np.mean(lambda_3):.6f}"
        )

        print(
            f"                   "
            f"mediana:           "
            f"{np.median(lambda_1):.6f} | "
            f"{np.median(lambda_2):.6f} | "
            f"{np.median(lambda_3):.6f}"
        )


# ======================================================================
# PONTOS EXTREMOS
# ======================================================================

def analyzeExtremePoints(
    points,
    values,
    corner_distances,
    name
):
    print("\n" + "=" * 60)
    print(
        f"PONTOS COM MAIOR {name.upper()}"
    )
    print("=" * 60)

    indices = np.argsort(
        values
    )[::-1]

    for rank, index in enumerate(
        indices[:10],
        start=1
    ):

        print(
            f"#{rank:02d} -> "
            f"ponto = {index} | "
            f"{name.lower()} = "
            f"{values[index]:.6f} | "
            f"distância até quina = "
            f"{corner_distances[index]:.6f} | "
            f"ponto = "
            f"{points[index]}"
        )


# ======================================================================
# DISTÂNCIA CASING + LAMBDA_3
# ======================================================================

def computeLambda3Distance(
    points,
    normals,
    eigenvalues,
    alpha=1.0
):
    """
    Testa lambda_3 diretamente na distância CASING.

    Fórmula:

        d'ij =
        dij *
        (1 + alpha *
        (lambda_3_i + lambda_3_j) / 2)
    """

    original_dist_mat, lower_tri = (
        computeCASINGDistances(
            points,
            normals,
            density=DENSITY,
            threshold=THRESHOLD,
            penalty_val=PENALTY_VAL
        )
    )

    lambda_3 = eigenvalues[:, 2]

    modified_dist_mat = (
        original_dist_mat.copy()
    )

    n_points = len(
        points
    )

    for i in range(
        n_points
    ):

        for j in range(
            i + 1,
            n_points
        ):

            lambda3_pair = (
                lambda_3[i]
                +
                lambda_3[j]
            ) / 2.0

            factor = (
                1.0 +
                alpha *
                lambda3_pair
            )

            modified_dist_mat[i, j] *= (
                factor
            )

            modified_dist_mat[j, i] *= (
                factor
            )

    return (
        original_dist_mat,
        modified_dist_mat,
        lower_tri
    )


# ======================================================================
# DISTÂNCIA CASING + ORIENTAÇÃO
# ======================================================================

def computeOrientationDistance(
    points,
    normals,
    orientation_indicator,
    alpha=1.0
):
    """
    Testa o indicador de orientação
    diretamente na distância CASING.

    Fórmula:

        d'ij =
        dij *
        (1 + alpha *
        (oi + oj) / 2)
    """

    original_dist_mat, lower_tri = (
        computeCASINGDistances(
            points,
            normals,
            density=DENSITY,
            threshold=THRESHOLD,
            penalty_val=PENALTY_VAL
        )
    )

    modified_dist_mat = (
        original_dist_mat.copy()
    )

    n_points = len(
        points
    )

    for i in range(
        n_points
    ):

        for j in range(
            i + 1,
            n_points
        ):

            orientation_pair = (
                orientation_indicator[i]
                +
                orientation_indicator[j]
            ) / 2.0

            factor = (
                1.0 +
                alpha *
                orientation_pair
            )

            modified_dist_mat[i, j] *= (
                factor
            )

            modified_dist_mat[j, i] *= (
                factor
            )

    return (
        original_dist_mat,
        modified_dist_mat,
        lower_tri
    )


# ======================================================================
# ANÁLISE DE CONECTIVIDADE
# ======================================================================

def analyzeCasingDistance(
    dist_mat,
    name,
    epsilon=2.1
):
    edges, adj_mat = extractSINGEdges(
        dist_mat,
        epsilon=epsilon
    )

    n_components, labels = (
        connected_components(
            csgraph=adj_mat,
            directed=False,
            return_labels=True
        )
    )

    cross_face = 0

    for edge in edges:

        i, j = edge

        face_i = (
            i //
            POINTS_PER_FACE
        )

        face_j = (
            j //
            POINTS_PER_FACE
        )

        if face_i != face_j:

            cross_face += 1

    print("\n" + "=" * 60)
    print(
        f"ANÁLISE — {name}"
    )
    print("=" * 60)

    print(
        f"-> Epsilon: "
        f"{epsilon}"
    )

    print(
        f"-> Arestas mantidas: "
        f"{len(edges)}"
    )

    print(
        f"-> Componentes: "
        f"{n_components}"
    )

    print(
        f"-> Arestas entre faces: "
        f"{cross_face}"
    )

    print(
        "\nComponentes por face:"
    )

    for face in range(6):

        start = (
            face *
            POINTS_PER_FACE
        )

        end = (
            start +
            POINTS_PER_FACE
        )

        face_labels = labels[
            start:end
        ]

        _, counts = np.unique(
            face_labels,
            return_counts=True
        )

        sizes = sorted(
            counts,
            reverse=True
        )

        print(
            f"Face {face}: "
            f"{sizes}"
        )

    return (
        edges,
        n_components,
        cross_face
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("\n" + "=" * 60)
    print(
        "CASING — ETAPA 4"
    )
    print(
        "CONSOLIDAÇÃO DOS EXPERIMENTOS DE ANISOTROPIA"
    )
    print("=" * 60)

    print(
        "\nConfiguração:"
    )

    print(
        f"-> Cubo: "
        f"{POINTS_PER_FACE * 6} pontos"
    )

    print(
        f"-> Pontos por face: "
        f"{POINTS_PER_FACE}"
    )

    print(
        f"-> KNN para PCA: "
        f"{K_NEIGHBORS}"
    )

    print(
        f"-> Epsilon de referência: "
        f"{EPSILON}"
    )

    print(
        "\n-> Esta etapa investiga medidas geométricas "
        "locais derivadas da PCA."
    )

    print(
        "-> Nenhuma medida experimental altera "
        "a implementação principal do CASING."
    )

    # --------------------------------------------------------------
    # GERAÇÃO DO MODELO
    # --------------------------------------------------------------

    print("\n" + "=" * 60)
    print(
        "GERAÇÃO DO MODELO SINTÉTICO"
    )
    print("=" * 60)

    points, normals, pcd = (
        generateCubePointCloud(
            n_points_per_face=
            POINTS_PER_FACE
        )
    )

    print(
        f"-> Modelo sintético gerado: "
        f"{len(points)} pontos."
    )

    print(
        "-> Modelo composto por seis "
        "superfícies planas."
    )

    print(
        "-> Normais analíticas fornecidas."
    )

    # --------------------------------------------------------------
    # PCA
    # --------------------------------------------------------------

    print("\n" + "=" * 60)
    print(
        "CÁLCULO DA PCA LOCAL"
    )
    print("=" * 60)

    (
        eigenvalues,
        eigenvectors
    ) = computeLocalPCA(
        points,
        k_neighbors=K_NEIGHBORS
    )

    print(
        "-> PCA local calculada "
        "para todos os pontos."
    )

    # --------------------------------------------------------------
    # AUTOVALORES
    # --------------------------------------------------------------

    printStatistics(
        eigenvalues[:, 0],
        "lambda_1"
    )

    printStatistics(
        eigenvalues[:, 1],
        "lambda_2"
    )

    printStatistics(
        eigenvalues[:, 2],
        "lambda_3"
    )

    # --------------------------------------------------------------
    # SURFACE VARIATION
    # --------------------------------------------------------------

    surface_variation = (
        computeSurfaceVariation(
            eigenvalues
        )
    )

    printStatistics(
        surface_variation,
        "SURFACE VARIATION"
    )

    # --------------------------------------------------------------
    # ANISOTROPIA
    # --------------------------------------------------------------

    anisotropy = (
        computeAnisotropy(
            eigenvalues
        )
    )

    printStatistics(
        anisotropy,
        "ANISOTROPIA LOCAL"
    )

    # --------------------------------------------------------------
    # ORIENTAÇÃO
    # --------------------------------------------------------------

    orientation_indicator = (
        computeOrientationIndicator(
            eigenvectors
        )
    )

    printStatistics(
        orientation_indicator,
        "INDICADOR DE ORIENTAÇÃO LOCAL"
    )

    # --------------------------------------------------------------
    # ANÁLISES POR FACE
    # --------------------------------------------------------------

    analyzeByFace(
        surface_variation,
        "SURFACE VARIATION"
    )

    analyzeByFace(
        anisotropy,
        "ANISOTROPIA"
    )

    analyzeByFace(
        orientation_indicator,
        "ORIENTAÇÃO LOCAL"
    )

    # --------------------------------------------------------------
    # DISTÂNCIA À QUINA
    # --------------------------------------------------------------

    print("\n" + "=" * 60)
    print(
        "DISTÂNCIA À QUINA MAIS PRÓXIMA"
    )
    print("=" * 60)

    corner_distances = (
        computeDistanceToNearestCorner(
            points
        )
    )

    print(
        f"-> Mínimo:  "
        f"{np.min(corner_distances):.6f}"
    )

    print(
        f"-> Máximo:  "
        f"{np.max(corner_distances):.6f}"
    )

    print(
        f"-> Média:   "
        f"{np.mean(corner_distances):.6f}"
    )

    print(
        f"-> Mediana: "
        f"{np.median(corner_distances):.6f}"
    )

    # --------------------------------------------------------------
    # ANÁLISES POR DISTÂNCIA À QUINA
    # --------------------------------------------------------------

    analyzeByCornerDistance(
        anisotropy,
        corner_distances,
        "ANISOTROPIA"
    )

    analyzeByCornerDistance(
        surface_variation,
        corner_distances,
        "SURFACE VARIATION"
    )

    analyzeByCornerDistance(
        orientation_indicator,
        corner_distances,
        "ORIENTAÇÃO"
    )

    analyzeEigenvaluesByCornerDistance(
        eigenvalues,
        corner_distances
    )

    # --------------------------------------------------------------
    # PONTOS EXTREMOS
    # --------------------------------------------------------------

    analyzeExtremePoints(
        points,
        anisotropy,
        corner_distances,
        "ANISOTROPIA"
    )

    analyzeExtremePoints(
        points,
        surface_variation,
        corner_distances,
        "SURFACE VARIATION"
    )

    analyzeExtremePoints(
        points,
        orientation_indicator,
        corner_distances,
        "DESVIO DE ORIENTAÇÃO"
    )

    # --------------------------------------------------------------
    # CASING ORIGINAL
    # --------------------------------------------------------------

    print("\n" + "=" * 60)
    print(
        "CASING ORIGINAL"
    )
    print("=" * 60)

    (
        original_dist_mat,
        _
    ) = computeCASINGDistances(
        points,
        normals,
        density=DENSITY,
        threshold=THRESHOLD,
        penalty_val=PENALTY_VAL
    )

    analyzeCasingDistance(
        original_dist_mat,
        "CASING ORIGINAL",
        epsilon=EPSILON
    )

    # --------------------------------------------------------------
    # CASING + LAMBDA_3
    # --------------------------------------------------------------

    print("\n" + "=" * 60)
    print(
        "CASING + LAMBDA_3"
    )
    print("=" * 60)

    print(
        "\nAlpha | Arestas | Componentes | Cross-face"
    )

    print(
        "---------------------------------------------"
    )

    for alpha in ALPHA_VALUES:

        (
            _,
            lambda3_dist_mat,
            _
        ) = computeLambda3Distance(
            points,
            normals,
            eigenvalues,
            alpha=alpha
        )

        (
            lambda3_edges,
            lambda3_components,
            lambda3_cross_face
        ) = analyzeCasingDistance(
            lambda3_dist_mat,
            (
                "CASING + LAMBDA_3 "
                f"(alpha={alpha})"
            ),
            epsilon=EPSILON
        )

        print(
            f"{alpha:5.1f} | "
            f"{len(lambda3_edges):7d} | "
            f"{lambda3_components:12d} | "
            f"{lambda3_cross_face:10d}"
        )

    # --------------------------------------------------------------
    # CASING + ORIENTAÇÃO
    # --------------------------------------------------------------

    print("\n" + "=" * 60)
    print(
        "CASING + ORIENTAÇÃO LOCAL"
    )
    print("=" * 60)

    print(
        "\nAlpha | Arestas | Componentes | Cross-face"
    )

    print(
        "---------------------------------------------"
    )

    for alpha in ALPHA_VALUES:

        (
            _,
            orientation_dist_mat,
            _
        ) = computeOrientationDistance(
            points,
            normals,
            orientation_indicator,
            alpha=alpha
        )

        (
            orientation_edges,
            orientation_components,
            orientation_cross_face
        ) = analyzeCasingDistance(
            orientation_dist_mat,
            (
                "CASING + ORIENTAÇÃO "
                f"(alpha={alpha})"
            ),
            epsilon=EPSILON
        )

        print(
            f"{alpha:5.1f} | "
            f"{len(orientation_edges):7d} | "
            f"{orientation_components:12d} | "
            f"{orientation_cross_face:10d}"
        )

    # --------------------------------------------------------------
    # CONCLUSÃO
    # --------------------------------------------------------------

    print("\n" + "=" * 60)
    print(
        "CONCLUSÃO EXPERIMENTAL"
    )
    print("=" * 60)

    print(
        "-> A PCA local foi utilizada para "
        "caracterizar a estrutura geométrica "
        "local do cubo."
    )

    print(
        "-> Foram analisados lambda_1, lambda_2 "
        "e lambda_3."
    )

    print(
        "-> A Surface Variation apresentou "
        "sensibilidade à proximidade das quinas."
    )

    print(
        "-> A anisotropia tradicional "
        "(lambda_1 - lambda_2) / lambda_1 "
        "não apresentou comportamento "
        "claramente relacionado às quinas."
    )

    print(
        "-> lambda_3 apresentou comportamento "
        "sensível à proximidade das quinas, "
        "mas sua incorporação direta à distância "
        "CASING produziu efeito praticamente nulo "
        "na conectividade."
    )

    print(
        "-> O indicador baseado na orientação "
        "do primeiro autovetor também não "
        "apresentou tendência clara em relação "
        "à proximidade das quinas."
    )

    print(
        "-> A orientação com alpha=1 preservou "
        "as seis faces, mas reduziu "
        "consideravelmente o número de arestas."
    )

    print(
        "-> A orientação com alpha=2 provocou "
        "fragmentação de algumas faces."
    )

    print(
        "-> Portanto, nenhuma das medidas "
        "testadas apresentou ganho de segmentação "
        "sobre o CASING original no cubo sintético."
    )

    print(
        "-> As modificações permanecem "
        "exclusivamente experimentais."
    )

    print(
        "-> A implementação principal do CASING "
        "não foi modificada."
    )

    print("=" * 60)


if __name__ == "__main__":
    main()
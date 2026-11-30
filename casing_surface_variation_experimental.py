import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

from input import generateCubePointCloud
from casing_geometry import computeCASINGDistances
from main import extractSINGEdges


POINTS_PER_FACE = 150

K_NEIGHBORS = 15

EPSILON = 2.1

DENSITY = 0.0
THRESHOLD = 0.85
PENALTY_VAL = 10.0

NOISE_VALUES = [0.10]
ALPHA_VALUES = [1.0, 2.0]

SV_PERCENTILE = 90


def compute_local_surface_variation(
    points,
    k_neighbors=15
):
    """
    Calcula a Surface Variation local de cada ponto
    através de PCA.

    O próprio ponto não é utilizado na PCA.

    Surface Variation:

        lambda_3 /
        (lambda_1 + lambda_2 + lambda_3)

    lambda_1 >= lambda_2 >= lambda_3
    """

    tree = cKDTree(points)

    surface_variation = np.zeros(
        len(points)
    )

    for i in range(len(points)):

        _, indices = tree.query(
            points[i],
            k=k_neighbors + 1
        )

        neighbors = points[
            indices[1:]
        ]

        centroid = np.mean(
            neighbors,
            axis=0
        )

        centered = (
            neighbors
            - centroid
        )

        covariance = np.cov(
            centered,
            rowvar=False
        )

        eigenvalues = np.linalg.eigvalsh(
            covariance
        )

        eigenvalues = np.sort(
            eigenvalues
        )[::-1]

        lambda_1 = eigenvalues[0]
        lambda_2 = eigenvalues[1]
        lambda_3 = eigenvalues[2]

        total = (
            lambda_1 +
            lambda_2 +
            lambda_3
        )

        if total > 1e-12:

            surface_variation[i] = (
                lambda_3 /
                total
            )

        else:

            surface_variation[i] = 0.0

    return surface_variation


def compute_surface_variation_distance(
    points,
    normals,
    surface_variation,
    alpha=1.0
):
    """
    Calcula uma nova matriz de distância CASING
    modificada pela Surface Variation.

    Fator aplicado:

        1 + alpha * ((SV_i + SV_j) / 2)

    """

    original_dist_mat, lower_tri = computeCASINGDistances(
        points,
        normals,
        density=DENSITY,
        threshold=THRESHOLD,
        penalty_val=PENALTY_VAL
    )

    modified_dist_mat = (
        original_dist_mat.copy()
    )

    n_points = len(points)

    for i in range(n_points):

        for j in range(i + 1, n_points):

            sv_pair = (
                surface_variation[i]
                +
                surface_variation[j]
            ) / 2.0

            sv_factor = (
                1.0 +
                alpha *
                sv_pair
            )

            modified_dist_mat[i, j] *= (
                sv_factor
            )

            modified_dist_mat[j, i] *= (
                sv_factor
            )

    return (
        original_dist_mat,
        modified_dist_mat,
        lower_tri
    )


def compute_localized_surface_variation_distance(
    points,
    normals,
    surface_variation,
    alpha=1.0,
    percentile=90
):
    """
    Calcula uma nova matriz de distância CASING
    utilizando apenas os maiores valores de
    Surface Variation.

    Somente os pontos acima do percentil informado
    recebem a modificação.

    Fator aplicado:

        1 + alpha * ((SV_i + SV_j) / 2)

    """

    original_dist_mat, lower_tri = computeCASINGDistances(
        points,
        normals,
        density=DENSITY,
        threshold=THRESHOLD,
        penalty_val=PENALTY_VAL
    )

    cutoff = np.percentile(
        surface_variation,
        percentile
    )

    localized_sv = np.where(
        surface_variation >= cutoff,
        surface_variation,
        0.0
    )

    modified_dist_mat = (
        original_dist_mat.copy()
    )

    n_points = len(points)

    for i in range(n_points):

        for j in range(i + 1, n_points):

            sv_pair = (
                localized_sv[i]
                +
                localized_sv[j]
            ) / 2.0

            sv_factor = (
                1.0 +
                alpha *
                sv_pair
            )

            modified_dist_mat[i, j] *= (
                sv_factor
            )

            modified_dist_mat[j, i] *= (
                sv_factor
            )

    return (
        original_dist_mat,
        modified_dist_mat,
        lower_tri,
        cutoff
    )


def analyze_components(
    points,
    dist_mat,
    name,
    epsilon=2.1
):
    """
    Analisa as componentes conexas produzidas
    por uma determinada matriz de distância.
    """

    edges, adj_mat = extractSINGEdges(
        dist_mat,
        epsilon=epsilon
    )

    n_components, labels = connected_components(
        csgraph=adj_mat,
        directed=False,
        return_labels=True
    )

    print("\n" + "=" * 60)
    print(f"ANÁLISE — {name}")
    print("=" * 60)

    print(
        f"-> Epsilon: {epsilon}"
    )

    print(
        f"-> Arestas mantidas: "
        f"{len(edges)}"
    )

    print(
        f"-> Componentes identificadas: "
        f"{n_components}"
    )

    return (
        edges,
        adj_mat,
        n_components,
        labels
    )


def analyze_cross_face_edges(
    edges,
    points_per_face=150
):
    """
    Verifica quantas arestas conectam
    pontos de faces diferentes.
    """

    cross_face = 0
    same_face = 0

    for edge in edges:

        i, j = edge

        face_i = (
            i //
            points_per_face
        )

        face_j = (
            j //
            points_per_face
        )

        if face_i == face_j:

            same_face += 1

        else:

            cross_face += 1

    total = (
        same_face +
        cross_face
    )

    print("\nAnálise das arestas:")

    print(
        f"-> Arestas intra-face: "
        f"{same_face}"
    )

    print(
        f"-> Arestas entre faces: "
        f"{cross_face}"
    )

    if total > 0:

        percentage = (
            100.0 *
            cross_face /
            total
        )

        print(
            f"-> Percentual entre faces: "
            f"{percentage:.4f}%"
        )

    return cross_face


def analyze_components_per_face(
    labels,
    points_per_face=150
):
    """
    Analisa a quantidade e o tamanho das
    componentes dentro de cada face do cubo.
    """

    print("\nComponentes por face:")

    for face in range(6):

        start = (
            face *
            points_per_face
        )

        end = (
            start +
            points_per_face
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


def print_surface_variation_statistics(
    surface_variation
):
    """
    Exibe estatísticas da Surface Variation.
    """

    print("\n" + "=" * 60)
    print("ANÁLISE DA SURFACE VARIATION")
    print("=" * 60)

    print("\nSurface variation:")

    print(
        f"-> Mínimo:  "
        f"{np.min(surface_variation):.6f}"
    )

    print(
        f"-> Máximo:  "
        f"{np.max(surface_variation):.6f}"
    )

    print(
        f"-> Média:   "
        f"{np.mean(surface_variation):.6f}"
    )

    print(
        f"-> Mediana: "
        f"{np.median(surface_variation):.6f}"
    )

    print(
        f"-> P25:     "
        f"{np.percentile(surface_variation, 25):.6f}"
    )

    print(
        f"-> P75:     "
        f"{np.percentile(surface_variation, 75):.6f}"
    )

    print(
        f"-> P90:     "
        f"{np.percentile(surface_variation, 90):.6f}"
    )

    print(
        f"-> P95:     "
        f"{np.percentile(surface_variation, 95):.6f}"
    )


def analyze_surface_variation_by_face(
    surface_variation,
    points_per_face=150
):
    """
    Calcula estatísticas da Surface Variation
    separadamente para cada face.
    """

    print("\n" + "=" * 60)
    print("SURFACE VARIATION POR FACE")
    print("=" * 60)

    for face in range(6):

        start = (
            face *
            points_per_face
        )

        end = (
            start +
            points_per_face
        )

        values = surface_variation[
            start:end
        ]

        print(
            f"\nFace {face}:"
        )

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


def main():

    print("\n" + "=" * 60)
    print("CASING — ETAPA 4")
    print("EXPERIMENTO DE SURFACE VARIATION")
    print("=" * 60)

    print("\nConfiguração:")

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
        f"-> Epsilon: "
        f"{EPSILON}"
    )

    print(
        f"-> Ruído testado: "
        f"{NOISE_VALUES}"
    )

    print(
        f"-> Alpha testados: "
        f"{ALPHA_VALUES}"
    )

    print(
        f"-> Percentil da SV localizada: "
        f"{SV_PERCENTILE}"
    )

    print(
        "\n-> CASING original será comparado "
        "com CASING + Surface Variation."
    )

    print(
        "-> A implementação principal do CASING "
        "não será modificada."
    )

    for noise in NOISE_VALUES:

        print("\n" + "=" * 60)
        print(
            f"TESTE COM RUÍDO = {noise}"
        )
        print("=" * 60)

        print("\n" + "=" * 60)
        print("GERAÇÃO DO CUBO")
        print("=" * 60)

        points, normals, pcd = (
            generateCubePointCloud(
                n_points_per_face=POINTS_PER_FACE,
                noise_std=noise
            )
        )

        print(
            f"-> Ruído gaussiano aplicado: "
            f"{noise}"
        )

        print(
            "-> Normais fornecidas pelo "
            "cubo sintético."
        )

        print("\n" + "=" * 60)
        print("CÁLCULO DA SURFACE VARIATION")
        print("=" * 60)

        surface_variation = (
            compute_local_surface_variation(
                points,
                k_neighbors=K_NEIGHBORS
            )
        )

        print(
            "-> PCA local calculada para "
            "todos os pontos."
        )

        print_surface_variation_statistics(
            surface_variation
        )

        analyze_surface_variation_by_face(
            surface_variation,
            points_per_face=POINTS_PER_FACE
        )

        print("\n" + "=" * 60)
        print("CASING ORIGINAL")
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

        (
            original_edges,
            original_adj,
            original_components,
            original_labels
        ) = analyze_components(
            points,
            original_dist_mat,
            "CASING ORIGINAL",
            epsilon=EPSILON
        )

        original_cross_face = (
            analyze_cross_face_edges(
                original_edges,
                points_per_face=POINTS_PER_FACE
            )
        )

        analyze_components_per_face(
            original_labels,
            points_per_face=POINTS_PER_FACE
        )

        print("\n" + "=" * 60)
        print("RESULTADOS DA SURFACE VARIATION")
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
                modified_dist_mat,
                _
            ) = compute_surface_variation_distance(
                points,
                normals,
                surface_variation,
                alpha=alpha
            )

            (
                modified_edges,
                modified_adj,
                modified_components,
                modified_labels
            ) = analyze_components(
                points,
                modified_dist_mat,
                f"CASING + SURFACE VARIATION "
                f"(alpha={alpha})",
                epsilon=EPSILON
            )

            cross_face = (
                analyze_cross_face_edges(
                    modified_edges,
                    points_per_face=POINTS_PER_FACE
                )
            )

            analyze_components_per_face(
                modified_labels,
                points_per_face=POINTS_PER_FACE
            )

            print(
                f"{alpha:5.1f} | "
                f"{len(modified_edges):7d} | "
                f"{modified_components:12d} | "
                f"{cross_face:10d}"
            )

        print("\n" + "=" * 60)
        print("SURFACE VARIATION LOCALIZADA")
        print("=" * 60)

        print(
            f"-> Apenas os "
            f"{100 - SV_PERCENTILE:.0f}% "
            "maiores valores de Surface Variation "
            "serão utilizados."
        )

        print(
            "\nAlpha | Arestas | Componentes | Cross-face"
        )

        print(
            "---------------------------------------------"
        )

        for alpha in ALPHA_VALUES:

            (
                _,
                localized_dist_mat,
                _,
                cutoff
            ) = (
                compute_localized_surface_variation_distance(
                    points,
                    normals,
                    surface_variation,
                    alpha=alpha,
                    percentile=SV_PERCENTILE
                )
            )

            (
                localized_edges,
                localized_adj,
                localized_components,
                localized_labels
            ) = analyze_components(
                points,
                localized_dist_mat,
                f"CASING + SV LOCALIZADA "
                f"(alpha={alpha})",
                epsilon=EPSILON
            )

            localized_cross_face = (
                analyze_cross_face_edges(
                    localized_edges,
                    points_per_face=POINTS_PER_FACE
                )
            )

            analyze_components_per_face(
                localized_labels,
                points_per_face=POINTS_PER_FACE
            )

            print(
                f"{alpha:5.1f} | "
                f"{len(localized_edges):7d} | "
                f"{localized_components:12d} | "
                f"{localized_cross_face:10d}"
            )

            print(
                f"-> Cutoff SV: "
                f"{cutoff:.6f}"
            )

        print("\n" + "=" * 60)
        print("RESUMO DO TESTE")
        print("=" * 60)

        print(
            f"-> Ruído: {noise}"
        )

        print(
            f"-> CASING original: "
            f"{len(original_edges)} arestas | "
            f"{original_components} componentes | "
            f"{original_cross_face} cross-face"
        )

        print(
            "-> Surface Variation foi testada "
            "sem alterar a implementação principal."
        )

        print(
            "-> Surface Variation localizada utiliza "
            f"apenas o percentil {SV_PERCENTILE} "
            "ou superior."
        )

    print("\n" + "=" * 60)
    print("FIM DO EXPERIMENTO")
    print("=" * 60)

    print(
        "-> Objetivo: verificar se a Surface Variation "
        "localizada aumenta a robustez do CASING "
        "sob ruído elevado."
    )

    print(
        "-> Nenhuma alteração foi feita "
        "na implementação principal do CASING."
    )

    print("=" * 60)


if __name__ == "__main__":
    main()
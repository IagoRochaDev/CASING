import argparse
import random
import numpy as np
import open3d as o3d
from scipy.sparse.csgraph import connected_components

# Reaproveitamento integral dos módulos existentes do projeto CASING/SING
from casing_geometry import computeCASINGDistances
from casing_main import drawCasingGraph
from compare import compute_persistence_diagram
from draw import drawPointCloudClusters
from input import (
    AVAILABLE_SHAPES,
    generateShapePointCloud,
    normalize_shape_name,
    readPointCloud,
)
from main import extractSINGEdges
from utils import add_gaussian_noise, prepare_casing_normals


def _normalize_normals(normals: np.ndarray) -> np.ndarray:
    """
    Normaliza os vetores normais para módulo unitário, garantindo que o
    produto escalar entre quaisquer dois vetores permaneça em [-1, 1].
    Vetores de norma nula (ou próxima de zero) são preservados como zeros
    sem gerar NaN.
    """
    normals_arr = np.asarray(normals, dtype=float)
    norms = np.linalg.norm(normals_arr, axis=1, keepdims=True)
    return np.divide(
        normals_arr,
        norms,
        out=np.zeros_like(normals_arr, dtype=float),
        where=norms > 1e-12,
    )


def computeQuadraticOrientationPenalty(
    normals: np.ndarray,
    lambda_val: float = 0.5,
) -> np.ndarray:
    """
    Calcula a matriz simétrica de penalidade quadrática baseada na diferença
    angular entre as normais unitárias dos pontos:

        dot(i, j)   = n_i · n_j
        theta(i, j) = arccos(clip(dot(i, j), -1, 1))
        theta_norm  = theta(i, j) / pi
        P(i, j)     = 1 + lambda * (theta_norm)^2

    Comportamento de referência:
        -   0° -> P = 1
        -  45° -> P = 1 + 0.0625 * lambda
        -  90° -> P = 1 + 0.2500 * lambda
        - 135° -> P = 1 + 0.5625 * lambda
        - 180° -> P = 1 + 1.0000 * lambda

    A proteção com np.clip(..., -1.0, 1.0) evita erros numéricos de domínio
    no cálculo de np.arccos, e np.maximum(..., 1.0) garante P(i, j) >= 1.0.
    """
    if lambda_val < 0.0:
        raise ValueError("O parâmetro lambda deve ser maior ou igual a 0.0.")

    unit_normals = _normalize_normals(normals)

    # Produto escalar protegido em [-1, 1] contra erros de ponto flutuante
    dot_mat = np.clip(unit_normals @ unit_normals.T, -1.0, 1.0)

    # Ângulo entre normais normalizado no intervalo [0, 1]
    theta = np.arccos(dot_mat)
    theta_norm = theta / np.pi

    # Penalidade quadrática contínua, sempre >= 1.0
    penalty_mat = 1.0 + lambda_val * (theta_norm ** 2)
    penalty_mat = np.maximum(penalty_mat, 1.0)
    np.fill_diagonal(penalty_mat, 1.0)
    return penalty_mat


def computeCASINGDistancesQuadratic(
    points: np.ndarray,
    normals: np.ndarray,
    density: float = 0.0,
    lambda_val: float = 0.5,
):
    """
    Calcula a matriz de distâncias CASING incorporando multiplicativamente
    a penalidade quadrática de orientação:

        D_CASING(i, j) = (d(i, j) * P(i, j)) / (nn_i + nn_j) * F_density

    Reutiliza computeCASINGDistances (casing_geometry.py) com penalidade neutra
    (threshold=-2.0, penalty_val=1.0), preservando integralmente o cálculo de
    vizinhos mais próximos (nn), a normalização por (nn_i + nn_j) e o fator de
    densidade F_density do CASING original.
    """
    # Penalidade neutra (= 1.0 para todo par) na distância base do CASING
    base_dist_mat, _ = computeCASINGDistances(
        points,
        normals,
        density=density,
        threshold=-2.0,
        penalty_val=1.0,
    )

    # Integração multiplicativa da penalidade quadrática angular
    penalty_mat = computeQuadraticOrientationPenalty(
        normals,
        lambda_val=lambda_val,
    )
    dist_mat = base_dist_mat * penalty_mat
    np.fill_diagonal(dist_mat, 0.0)

    n_points = len(points)
    lower_tri = [dist_mat[i, :i].tolist() for i in range(n_points)]
    return dist_mat, lower_tri


def processPointCloud(
    points: np.ndarray,
    normals: np.ndarray,
    pcd: o3d.geometry.PointCloud,
    epsilon: float = 2.1,
    density: float = 0.0,
    lambda_val: float = 0.5,
    shouldDraw: bool = True,
    showNormals: bool = False,
):
    """
    Executa o pipeline CASING com penalidade quadrática de orientação:
    1. Garantia/estimação dos vetores normais
    2. Cálculo da matriz de distâncias CASING com penalidade quadrática
    3. Extração das arestas estáveis pelo limiar epsilon
    4. Identificação das componentes conexas
    5. Cálculo do diagrama de persistência (compatibilidade com SING/CASING)
    6. Visualização 3D do grafo de arestas e dos clusters
    """
    if len(normals) == 0:
        pcd = prepare_casing_normals(pcd, k_neighbors=15)
        normals = np.asarray(pcd.normals)

    print(
        f"\n[CASING Quadrático] Calculando matriz com {len(points)} pontos "
        f"(density={density}, lambda={lambda_val})..."
    )
    dist_mat, lower_tri = computeCASINGDistancesQuadratic(
        points,
        normals,
        density=density,
        lambda_val=lambda_val,
    )

    edges, adj_mat = extractSINGEdges(dist_mat, epsilon=epsilon)
    n_components, labels = connected_components(
        csgraph=adj_mat,
        directed=False,
        return_labels=True,
    )

    print(f"-> Epsilon de corte: {epsilon}")
    print(f"-> Intensidade lambda: {lambda_val}")
    print(f"-> Arestas mantidas: {len(edges)}")
    print(f"-> Componentes/Faces identificadas: {n_components}")

    diag = compute_persistence_diagram(dist_mat)
    print(f"-> Homologia persistente calculada ({len(diag)} feições).")

    if shouldDraw:
        drawCasingGraph(
            points,
            edges,
            labels,
            n_components,
            window_name=(
                f"CASING Quadrático Graph - {n_components} componentes "
                f"(eps={epsilon}, lambda={lambda_val})"
            ),
        )
        drawPointCloudClusters(
            pcd,
            n_components,
            labels,
            window_name=(
                f"CASING Quadrático 3D - Clusters "
                f"({n_components} componentes, eps={epsilon}, lambda={lambda_val})"
            ),
            show_normals=showNormals,
        )

    return points, dist_mat, lower_tri, n_components, labels


def main():
    parser = argparse.ArgumentParser(
        description=(
            "CASING com Penalidade Quadrática de Orientação "
            "(Curvature-Aware Stability-Incorporated Neighborhood Graph)."
        )
    )
    parser.add_argument(
        "--filename",
        type=str,
        default=None,
        help="Caminho para o arquivo da nuvem de pontos (.ply, .pcd, .xyz)",
    )
    parser.add_argument(
        "--shape",
        type=normalize_shape_name,
        default="cube",
        choices=AVAILABLE_SHAPES,
        help=(
            "Modelo 3D sintético a gerar quando --filename não for informado "
            "(padrão: cube; aceita aliases em português como cubo, cubo4d, "
            "esfera, cilindro, gato, galinha, peixe, etc.)"
        ),
    )
    parser.add_argument(
        "--pointsPerFace",
        type=int,
        default=150,
        help="Número de pontos por face para figuras poliédricas (padrão: 150 = 900 pontos no cubo)",
    )
    parser.add_argument(
        "--numPoints",
        type=int,
        default=None,
        help="Número total de pontos para a figura gerada (opcional; sobrescreve a derivação por --pointsPerFace)",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help="Desvio padrão do ruído gaussiano a injetar nas coordenadas e nas normais dos pontos (padrão: 0.0)",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=2.1,
        help="Limiar epsilon do grafo CASING (padrão: 2.1)",
    )
    parser.add_argument(
        "--density",
        type=float,
        default=0.0,
        help="Expoente de densidade herdado do SING (padrão: 0.0)",
    )
    parser.add_argument(
        "--lambda",
        dest="lambda_val",
        type=float,
        default=0.5,
        help="Intensidade lambda da penalidade quadrática angular (padrão: 0.5)",
    )
    parser.add_argument(
        "--showNormals",
        action="store_true",
        help="Exibe os vetores normais na janela 3D do Open3D",
    )
    parser.add_argument(
        "--noDraw",
        action="store_true",
        help="Desativa a janela gráfica 3D do Open3D",
    )

    args = parser.parse_args()
    if args.pointsPerFace < 1:
        parser.error("--pointsPerFace deve ser maior ou igual a 1.")
    if args.numPoints is not None and args.numPoints < 1:
        parser.error("--numPoints deve ser maior ou igual a 1.")
    if args.noise < 0.0:
        parser.error("--noise deve ser maior ou igual a 0.0.")
    if args.lambda_val < 0.0:
        parser.error("--lambda deve ser maior ou igual a 0.0.")

    random.seed(1335)
    np.random.seed(1335)

    if args.filename:
        points, normals, pcd = readPointCloud(args.filename)
        if args.noise > 0.0:
            if not pcd.has_normals():
                pcd = prepare_casing_normals(pcd, k_neighbors=15)
            # Ruído gaussiano nas coordenadas e nas normais dos pontos
            points = points + np.random.normal(0.0, args.noise, size=points.shape)
            pcd.points = o3d.utility.Vector3dVector(points)
            pcd = add_gaussian_noise(pcd, std_dev=args.noise)
            normals = np.asarray(pcd.normals)
    else:
        points, normals, pcd = generateShapePointCloud(
            shape=args.shape,
            n_points_per_face=args.pointsPerFace,
            num_points=args.numPoints,
            noise_std=args.noise,
        )
        if args.noise > 0.0:
            # Aplica o mesmo desvio padrão de ruído gaussiano também sobre as normais
            pcd = add_gaussian_noise(pcd, std_dev=args.noise)
            normals = np.asarray(pcd.normals)

    processPointCloud(
        points,
        normals,
        pcd,
        epsilon=args.epsilon,
        density=args.density,
        lambda_val=args.lambda_val,
        shouldDraw=not args.noDraw,
        showNormals=args.showNormals,
    )


if __name__ == "__main__":
    main()

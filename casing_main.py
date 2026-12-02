import argparse
import random
import numpy as np
import open3d as o3d
from scipy.sparse.csgraph import connected_components

# Arquitetura modular preservada idêntica ao projeto original SING:
from input import (
    AVAILABLE_SHAPES,
    generateShapePointCloud,
    normalize_shape_name,
    readPointCloud,
)
from casing_geometry import computeCASINGDistances
from main import extractSINGEdges
from compare import compute_persistence_diagram
from draw import drawPointCloudClusters
from utils import prepare_casing_normals, add_gaussian_noise


def drawCasingGraph(
    points,
    edges,
    labels,
    n_components,
    window_name="CASING Graph"
):
    """
    Visualiza a nuvem de pontos junto com as arestas
    mantidas pelo grafo CASING.

    As cores dos pontos representam as componentes conexas.
    As arestas representam as conexões mantidas pelo CASING.
    """

    graph = o3d.geometry.LineSet()

    graph.points = o3d.utility.Vector3dVector(
        points
    )

    edges_arr = np.asarray(edges, dtype=np.int32)
    if edges_arr.size == 0:
        edges_arr = np.empty((0, 2), dtype=np.int32)
    graph.lines = o3d.utility.Vector2iVector(edges_arr)

    # Cores das componentes
    component_colors = np.array([
        [0.90, 0.20, 0.20],
        [0.20, 0.45, 0.90],
        [0.20, 0.70, 0.30],
        [0.90, 0.60, 0.10],
        [0.65, 0.30, 0.80],
        [0.10, 0.70, 0.70],
        [0.80, 0.40, 0.20],
        [0.50, 0.50, 0.50]
    ])

    point_colors = np.zeros(
        (len(points), 3)
    )

    for component in range(n_components):
        mask = labels == component

        point_colors[mask] = component_colors[
            component % len(component_colors)
        ]

    # Cada aresta recebe a cor da componente
    # à qual pertence seu primeiro ponto.
    edge_colors = np.zeros(
        (len(edges_arr), 3)
    )

    for i, edge in enumerate(edges_arr):
        component = labels[edge[0]]

        edge_colors[i] = component_colors[
            component % len(component_colors)
        ]

    graph.colors = o3d.utility.Vector3dVector(
        edge_colors
    )

    # Cria uma nuvem de pontos separada
    # para a visualização do grafo.
    point_cloud = o3d.geometry.PointCloud()

    point_cloud.points = o3d.utility.Vector3dVector(
        points
    )

    point_cloud.colors = o3d.utility.Vector3dVector(
        point_colors
    )

    # Visualização do grafo CASING
    o3d.visualization.draw_geometries(
        [point_cloud, graph],
        window_name=window_name,
        point_show_normal=False
    )


def processPointCloud(points: np.ndarray, normals: np.ndarray, pcd: o3d.geometry.PointCloud,
                      epsilon: float = 2.1, density: float = 0.0,
                      threshold: float = 0.85, penalty: float = 10.0,
                      shouldDraw: bool = True, showNormals: bool = False):
    """
    Executa o pipeline CASING completo sobre uma nuvem de pontos 3D:
    1. Preparação/garantia de vetores normais
    2. Cálculo da matriz de distâncias curvature-aware (CASING)
    3. Extração das arestas estáveis pelo limiar epsilon
    4. Agrupamento em componentes conexas (clusters / faces geométricas)
    5. Visualização 3D interativa
    """
    # 1. Garante que os pontos possuem normais estimadas se não fornecidas
    if len(normals) == 0:
        pcd = prepare_casing_normals(pcd, k_neighbors=15)
        normals = np.asarray(pcd.normals)

    # 2. Matriz de distâncias CASING
    print(f"\n[CASING] Calculando matriz com {len(points)} pontos (density={density}, threshold={threshold})...")
    dist_mat, lower_tri = computeCASINGDistances(
        points, normals, density=density, threshold=threshold, penalty_val=penalty
    )

    # 3. Extração das arestas estáveis e clustering
    edges, adj_mat = extractSINGEdges(dist_mat, epsilon=epsilon)
    n_components, labels = connected_components(csgraph=adj_mat, directed=False, return_labels=True)

    print(f"-> Epsilon de corte: {epsilon}")
    print(f"-> Arestas mantidas: {len(edges)}")
    print(f"-> Componentes/Faces identificadas: {n_components}")

    # 4. Análise de Homologia Persistente (TDA via Gudhi)
    diag = compute_persistence_diagram(dist_mat)
    print(f"-> Homologia persistente calculada ({len(diag)} feições).")

    # 5. Visualização do grafo CASING
    if shouldDraw:
        drawCasingGraph(
            points,
            edges,
            labels,
            n_components,
            window_name=f"CASING Graph - {n_components} componentes"
        )

    # 6. Visualização 3D original dos clusters
    if shouldDraw:
        drawPointCloudClusters(
            pcd, n_components, labels,
            window_name=f"CASING 3D - Clusters ({n_components} componentes, eps={epsilon})",
            show_normals=showNormals
        )

    return points, dist_mat, lower_tri, n_components, labels


def main():
    parser = argparse.ArgumentParser(description="CASING: Curvature-Aware Stability-Incorporated Neighborhood Graph for 3D Point Clouds.")
    parser.add_argument("--filename", type=str, default=None, help="Caminho para o arquivo da nuvem de pontos (.ply, .pcd, .xyz)")
    parser.add_argument(
        "--shape",
        type=normalize_shape_name,
        default="cube",
        choices=AVAILABLE_SHAPES,
        help="Modelo 3D sintético a gerar quando --filename não for informado (padrão: cube; aceita aliases em português como cubo, cubo4d, esfera, cilindro, gato, galinha, peixe, etc.)",
    )
    parser.add_argument("--pointsPerFace", type=int, default=150, help="Número de pontos por face para figuras poliédricas (padrão: 150 = 900 pontos no cubo)")
    parser.add_argument("--numPoints", type=int, default=None, help="Número total de pontos para a figura gerada (opcional; sobrescreve a derivação por --pointsPerFace)")
    parser.add_argument("--noise", type=float, default=0.0, help="Desvio padrão do ruído gaussiano a injetar nas coordenadas e nas normais dos pontos (padrão: 0.0)")
    parser.add_argument("--epsilon", type=float, default=2.1, help="Limiar epsilon do grafo CASING (padrão: 2.1)")
    parser.add_argument("--density", type=float, default=0.0, help="Expoente de densidade herdado do SING (padrão: 0.0)")
    parser.add_argument("--threshold", type=float, default=0.85, help="Threshold do produto escalar para descontinuidade normal (padrão: 0.85)")
    parser.add_argument("--penalty", type=float, default=10.0, help="Fator de penalidade para quinas/arestas vivas (padrão: 10.0)")
    parser.add_argument("--showNormals", action="store_true", help="Exibe os vetores normais na janela 3D do Open3D")
    parser.add_argument("--noDraw", action="store_true", help="Desativa a janela gráfica 3D do Open3D")

    args = parser.parse_args()
    if args.pointsPerFace < 1:
        parser.error("--pointsPerFace deve ser maior ou igual a 1.")
    if args.numPoints is not None and args.numPoints < 1:
        parser.error("--numPoints deve ser maior ou igual a 1.")
    if args.noise < 0.0:
        parser.error("--noise deve ser maior ou igual a 0.0.")

    random.seed(1335)
    np.random.seed(1335)

    if args.filename:
        points, normals, pcd = readPointCloud(args.filename)
        if args.noise > 0.0:
            if not pcd.has_normals():
                pcd = prepare_casing_normals(pcd, k_neighbors=15)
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
            pcd = add_gaussian_noise(pcd, std_dev=args.noise)
            normals = np.asarray(pcd.normals)

    processPointCloud(
        points, normals, pcd,
        epsilon=args.epsilon,
        density=args.density,
        threshold=args.threshold,
        penalty=args.penalty,
        shouldDraw=not args.noDraw,
        showNormals=args.showNormals
    )


if __name__ == "__main__":
    main()
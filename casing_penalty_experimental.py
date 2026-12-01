"""
======================================================================
CASING — ETAPA 3
EXPERIMENTO DE MODIFICAÇÃO DA PENALIDADE
======================================================================

OBJETIVO
--------
Investigar se uma penalidade contínua baseada em função sigmoide
pode substituir a penalidade binária utilizada atualmente pelo CASING.

O CASING original utiliza uma penalidade binária baseada no produto
escalar entre as normais:

    dot > threshold  -> penalty = 1.0
    dot <= threshold -> penalty = penalty_val

Nesta etapa, a penalidade é modificada para uma função contínua.

A distância CASING, a normalização pela vizinhança, o epsilon e os
demais componentes do pipeline permanecem inalterados.

HIPÓTESE
--------
Uma penalidade contínua poderia produzir uma transição mais suave
entre regiões com normais semelhantes e regiões próximas a mudanças
de orientação, evitando a mudança abrupta causada pela penalidade
binária.

FORMULAÇÃO TESTADA
------------------
A penalidade sigmoide utilizada é:

    x = (dot - threshold) / transition_width

    sigmoid = 1 / (1 + exp(-x))

    penalty =
        penalty_val - sigmoid * (penalty_val - 1)

Quanto maior o alinhamento entre as normais, menor tende a ser
a penalidade.

CRITÉRIOS DE AVALIAÇÃO
----------------------
A nova penalidade é comparada com a formulação binária original
utilizando:

1. Número de arestas mantidas;
2. Número de componentes conexas;
3. Número de arestas entre faces diferentes;
4. Preservação das 6 faces do cubo sintético.

Uma formulação só é considerada promissora se melhorar ou preservar
a conectividade sem prejudicar a separação entre as faces.

RESULTADO DO EXPERIMENTO
------------------------
Com:

    seed = 1335
    epsilon = 2.1
    threshold = 0.85
    penalty = 10.0
    transition_width = 0.05

a penalidade sigmoide produziu:

    2996 arestas
    11 componentes
    0 arestas entre faces diferentes

enquanto a formulação original produziu:

    5867 arestas
    6 componentes
    0 arestas entre faces diferentes

A sigmoide preservou a separação entre as faces, mas reduziu
significativamente a conectividade interna e aumentou a fragmentação.

CONCLUSÃO
----------
A penalidade sigmoide não apresentou vantagem sobre a formulação
binária original.

A formulação experimental é, portanto, REJEITADA para incorporação
ao CASING principal.

A penalidade binária permanece como referência para a Etapa 3.

======================================================================
"""

import argparse
import random
import numpy as np
from scipy.spatial import cKDTree

from input import (
    AVAILABLE_SHAPES,
    generateShapePointCloud,
    normalize_shape_name,
    readPointCloud,
)
from utils import prepare_casing_normals, add_gaussian_noise
from casing_geometry import computeCASINGDistances
from experimental_utils import evaluate_casing_graph, count_cross_face_edges


# ======================================================================
# CONFIGURAÇÃO DO EXPERIMENTO
# ======================================================================

SEED = 1335
POINTS_PER_FACE = 150

EPSILON = 2.1
DENSITY = 0.0
THRESHOLD = 0.85
PENALTY_VAL = 10.0

SIGMOID_WIDTH = 0.05


# ======================================================================
# ETAPA 3 — PENALIDADE SIGMOIDE
# ======================================================================

def computeSigmoidPenalty(
    dot_product,
    threshold=0.85,
    penalty_val=10.0,
    transition_width=0.05,
    normalize=False
):
    """
    Calcula uma penalidade contínua baseada em uma função sigmoide.

    Diferentemente da penalidade binária original, a penalidade
    não muda diretamente de 1 para penalty_val.

    A transição ocorre progressivamente em torno do threshold.

    Formulação:

        x = (dot - threshold) / transition_width

        sigmoid = 1 / (1 + exp(-x))

        penalty =
            penalty_val - sigmoid * (penalty_val - 1)

    Quando normalize=True, reescala a sigmoide no intervalo [-1, 1]
    para [0, 1], garantindo penalty(1.0) = 1.0 e penalty(-1.0) = penalty_val.

    Parâmetros
    ----------
    dot_product : float
        Produto escalar entre as normais dos dois pontos.

    threshold : float
        Limite utilizado como referência para a transição.

    penalty_val : float
        Penalidade máxima.

    transition_width : float
        Controla a largura da região de transição.

    normalize : bool
        Se True, normaliza a sigmoide no domínio [-1, 1] para [0, 1].

    Retorno
    -------
    float
        Penalidade contínua.
    """

    dot_product = np.clip(
        dot_product,
        -1.0,
        1.0
    )

    x = (
        dot_product - threshold
    ) / transition_width

    sigmoid = (
        1.0
        / (1.0 + np.exp(-x))
    )

    if normalize:
        s_min = 1.0 / (1.0 + np.exp(-((-1.0 - threshold) / transition_width)))
        s_max = 1.0 / (1.0 + np.exp(-((1.0 - threshold) / transition_width)))
        span = s_max - s_min
        if span > 1e-12:
            sigmoid = (sigmoid - s_min) / span

    penalty = (
        penalty_val
        - sigmoid * (penalty_val - 1.0)
    )

    return penalty


# ======================================================================
# ANÁLISE DA FUNÇÃO DE PENALIDADE
# ======================================================================

def analyzePenaltyFunction():
    """
    Exibe valores de referência da penalidade sigmoide (sem e com
    normalização no domínio [-1, 1]).

    Esta análise é realizada antes da aplicação da penalidade
    no grafo CASING para verificar o comportamento da função
    em diferentes níveis de alinhamento das normais.
    """

    print("\n" + "=" * 60)
    print("ANÁLISE DA PENALIDADE SIGMOIDE")
    print("=" * 60)

    reference_values = [
        1.00,
        0.95,
        0.90,
        0.85,
        0.80,
        0.70,
        0.50,
        0.25,
        0.00,
        -0.50,
        -1.00
    ]

    print("\nValores de referência:")

    for dot in reference_values:

        penalty = computeSigmoidPenalty(
            dot,
            threshold=THRESHOLD,
            penalty_val=PENALTY_VAL,
            transition_width=SIGMOID_WIDTH,
            normalize=False
        )

        penalty_norm = computeSigmoidPenalty(
            dot,
            threshold=THRESHOLD,
            penalty_val=PENALTY_VAL,
            transition_width=SIGMOID_WIDTH,
            normalize=True
        )

        print(
            f"-> dot = {dot:5.2f} | "
            f"penalty = {penalty:.4f} | "
            f"penalty (normalizada) = {penalty_norm:.4f}"
        )


# ======================================================================
# CÁLCULO EXPERIMENTAL DAS DISTÂNCIAS CASING
# ======================================================================

def computeCASINGDistancesSigmoid(
    points,
    normals,
    density=0.0,
    threshold=0.85,
    penalty_val=10.0,
    normalize=False
):
    """
    Versão experimental do cálculo das distâncias CASING.

    A estrutura da distância é mantida equivalente à formulação
    original do CASING.

    A única alteração experimental está no cálculo da penalidade,
    que passa da formulação binária para a formulação sigmoide.

    A distância utilizada é:

        distance =
            (euclidean_distance * penalty)
            / (nn[i] + nn[j])
            * density_factor

    onde:

        nn[i] e nn[j] são as distâncias dos pontos aos seus
        respectivos vizinhos mais próximos.

    Esta função existe exclusivamente para o experimento da Etapa 3.
    """

    n_points = len(points)

    dist_mat = np.zeros(
        (n_points, n_points),
        dtype=float
    )

    lower_tri = []

    # --------------------------------------------------------------
    # Cálculo das distâncias dos vizinhos mais próximos
    # --------------------------------------------------------------

    tree = cKDTree(points)

    nn = np.zeros(n_points)

    for i in range(n_points):

        distances, _ = tree.query(
            points[i],
            k=2
        )

        nn[i] = distances[1]

    # --------------------------------------------------------------
    # Cálculo das distâncias CASING (triangular inferior compatível
    # com casing_geometry.py e Gudhi)
    # --------------------------------------------------------------

    for i in range(n_points):
        dists = []

        for j in range(i):

            euclidean_distance = np.linalg.norm(
                points[i] - points[j]
            )

            dot_product = np.dot(
                normals[i],
                normals[j]
            )

            dot_product = np.clip(
                dot_product,
                -1.0,
                1.0
            )

            # ------------------------------------------------------
            # ALTERAÇÃO EXPERIMENTAL DA ETAPA 3
            # ------------------------------------------------------

            penalty = computeSigmoidPenalty(
                dot_product,
                threshold=threshold,
                penalty_val=penalty_val,
                transition_width=SIGMOID_WIDTH,
                normalize=normalize
            )

            # ------------------------------------------------------
            # Fator de densidade (SING/CASING original)
            # ------------------------------------------------------

            density_factor = 1.0
            if density > 0.0:
                min_nn = min(nn[i], nn[j])
                if min_nn > 1e-12:
                    density_factor = (
                        max(nn[i], nn[j]) / min_nn
                    ) ** density

            # ------------------------------------------------------
            # Distância CASING
            #
            # A estrutura permanece igual à utilizada pelo CASING.
            # Somente a penalidade foi modificada.
            # ------------------------------------------------------

            denom = nn[i] + nn[j]
            casing_distance = (
                ((euclidean_distance * penalty) / denom) * density_factor
                if denom > 1e-12
                else 0.0
            )

            dist_mat[i, j] = casing_distance
            dist_mat[j, i] = casing_distance

            dists.append(casing_distance)

        lower_tri.append(dists)

    return dist_mat, lower_tri


# ======================================================================
# ANÁLISE DE CONECTIVIDADE
# ======================================================================

def analyzeCasing(
    dist_mat,
    points_per_face=150,
    epsilon=2.1
):
    """
    Analisa a conectividade produzida pelo CASING.

    Retorna:
    - arestas mantidas;
    - matriz de adjacência;
    - número de componentes;
    - labels das componentes.
    """
    edges, adj_mat, n_components, labels = evaluate_casing_graph(
        dist_mat,
        epsilon=epsilon
    )

    print(f"-> Epsilon de corte: {epsilon}")
    print(f"-> Arestas mantidas: {len(edges)}")
    print(f"-> Componentes/Faces identificadas: {n_components}")

    return edges, adj_mat, n_components, labels


# ======================================================================
# ANÁLISE DE CONEXÕES ENTRE FACES
# ======================================================================

def analyzeCrossFaceEdges(
    edges,
    points_per_face=150
):
    """
    Verifica quantas arestas conectam pontos pertencentes
    a faces diferentes do cubo sintético.
    """
    _, cross_face_edges = count_cross_face_edges(
        edges,
        points_per_face=points_per_face
    )
    return cross_face_edges


# ======================================================================
# COMPARAÇÃO DAS PENALIDADES
# ======================================================================

def comparePenalties(
    points,
    normals,
    epsilon=2.1,
    density=0.0,
    threshold=0.85,
    penalty_val=10.0,
    points_per_face: int | None = POINTS_PER_FACE
):
    """
    Compara a penalidade binária original com a penalidade
    sigmoide experimental.

    O objetivo é verificar se a nova formulação:

    1. mantém as faces conectadas;
    2. evita conexões entre faces diferentes;
    3. aumenta ou preserva a quantidade de conexões úteis.

    A formulação original é utilizada como referência.
    """

    print("\n" + "=" * 60)
    print("COMPARAÇÃO — PENALIDADE BINÁRIA VS SIGMOIDE")
    print("=" * 60)

    print(
        f"-> Epsilon: {epsilon}"
    )

    print(
        f"-> Threshold original: {threshold}"
    )

    print(
        f"-> Penalidade máxima: {penalty_val}"
    )

    print(
        f"-> Largura da transição sigmoide: "
        f"{SIGMOID_WIDTH}"
    )

    # ==============================================================
    # CASING ORIGINAL
    # ==============================================================

    print("\n" + "-" * 60)
    print("CASING ORIGINAL — PENALIDADE BINÁRIA")
    print("-" * 60)

    original_dist_mat, _ = computeCASINGDistances(
        points,
        normals,
        density=density,
        threshold=threshold,
        penalty_val=penalty_val
    )

    (
        original_edges,
        original_adj_mat,
        original_components,
        original_labels
    ) = analyzeCasing(
        original_dist_mat,
        epsilon=epsilon
    )

    original_cross_face = (
        analyzeCrossFaceEdges(original_edges, points_per_face=points_per_face)
        if points_per_face is not None
        else None
    )

    if original_cross_face is not None:
        print(
            f"-> Arestas entre faces diferentes: "
            f"{original_cross_face}"
        )

    # ==============================================================
    # CASING EXPERIMENTAL — SIGMOIDE (NÃO NORMALIZADA)
    # ==============================================================

    print("\n" + "-" * 60)
    print("CASING EXPERIMENTAL — PENALIDADE SIGMOIDE")
    print("-" * 60)

    sigmoid_dist_mat, _ = computeCASINGDistancesSigmoid(
        points,
        normals,
        density=density,
        threshold=threshold,
        penalty_val=penalty_val,
        normalize=False
    )

    (
        sigmoid_edges,
        sigmoid_adj_mat,
        sigmoid_components,
        sigmoid_labels
    ) = analyzeCasing(
        sigmoid_dist_mat,
        epsilon=epsilon
    )

    sigmoid_cross_face = (
        analyzeCrossFaceEdges(sigmoid_edges, points_per_face=points_per_face)
        if points_per_face is not None
        else None
    )

    if sigmoid_cross_face is not None:
        print(
            f"-> Arestas entre faces diferentes: "
            f"{sigmoid_cross_face}"
        )

    # ==============================================================
    # CASING EXPERIMENTAL — SIGMOIDE NORMALIZADA EM [-1, 1]
    # ==============================================================

    print("\n" + "-" * 60)
    print("CASING EXPERIMENTAL — PENALIDADE SIGMOIDE NORMALIZADA")
    print("-" * 60)

    sigmoid_norm_dist_mat, _ = computeCASINGDistancesSigmoid(
        points,
        normals,
        density=density,
        threshold=threshold,
        penalty_val=penalty_val,
        normalize=True
    )

    (
        sigmoid_norm_edges,
        sigmoid_norm_adj_mat,
        sigmoid_norm_components,
        sigmoid_norm_labels
    ) = analyzeCasing(
        sigmoid_norm_dist_mat,
        epsilon=epsilon
    )

    sigmoid_norm_cross_face = (
        analyzeCrossFaceEdges(sigmoid_norm_edges, points_per_face=points_per_face)
        if points_per_face is not None
        else None
    )

    if sigmoid_norm_cross_face is not None:
        print(
            f"-> Arestas entre faces diferentes: "
            f"{sigmoid_norm_cross_face}"
        )

    # ==============================================================
    # RESUMO
    # ==============================================================

    print("\n" + "-" * 60)
    print("RESUMO DA COMPARAÇÃO")
    print("-" * 60)

    print(
        f"-> Penalidade binária: "
        f"{len(original_edges)} conexões"
    )

    print(
        f"-> Penalidade sigmoide: "
        f"{len(sigmoid_edges)} conexões"
    )

    print(
        f"-> Penalidade sigmoide normalizada: "
        f"{len(sigmoid_norm_edges)} conexões"
    )

    print(
        f"-> Componentes — binária: "
        f"{original_components}"
    )

    print(
        f"-> Componentes — sigmoide: "
        f"{sigmoid_components}"
    )

    print(
        f"-> Componentes — sigmoide normalizada: "
        f"{sigmoid_norm_components}"
    )

    if points_per_face is not None:
        print(
            f"-> Arestas entre faces — binária: "
            f"{original_cross_face}"
        )

        print(
            f"-> Arestas entre faces — sigmoide: "
            f"{sigmoid_cross_face}"
        )

        print(
            f"-> Arestas entre faces — sigmoide normalizada: "
            f"{sigmoid_norm_cross_face}"
        )

    # ==============================================================
    # CONCLUSÃO EXPERIMENTAL
    # ==============================================================

    print("\n" + "=" * 60)
    print("CONCLUSÃO EXPERIMENTAL")
    print("=" * 60)

    if (
        original_cross_face is not None
        and sigmoid_cross_face is not None
        and sigmoid_cross_face > original_cross_face
    ):

        print(
            "-> A penalidade sigmoide criou mais conexões "
            "entre faces diferentes."
        )

        print(
            "-> Isso indica perda de separação geométrica "
            "entre as faces."
        )

        print(
            "-> Portanto, a penalidade sigmoide NÃO deve "
            "ser incorporada ao CASING principal."
        )

    elif sigmoid_components > original_components:

        print(
            "-> A penalidade sigmoide aumentou a "
            "fragmentação das componentes."
        )

        print(
            "-> A formulação passou de "
            f"{original_components} para "
            f"{sigmoid_components} componentes."
        )

        print(
            "-> Embora não tenha criado conexões entre "
            "faces diferentes, a sigmoide removeu "
            "conexões internas importantes."
        )

        print(
            "-> Portanto, a penalidade sigmoide NÃO apresenta "
            "vantagem sobre a formulação original."
        )

    elif (
        sigmoid_components == original_components
        and (
            original_cross_face is None
            or sigmoid_cross_face == original_cross_face
        )
        and len(sigmoid_edges) > len(original_edges)
    ):

        print(
            "-> A penalidade sigmoide manteve a mesma "
            "separação entre as faces e aumentou "
            "a conectividade."
        )

        print(
            "-> A formulação apresenta resultado promissor "
            "e deve ser avaliada em testes adicionais."
        )

    else:

        print(
            "-> A penalidade sigmoide não apresentou "
            "vantagem suficiente sobre a formulação original."
        )

        print(
            "-> A penalidade binária deve ser mantida "
            "no CASING principal."
        )


# ======================================================================
# EXECUÇÃO DO EXPERIMENTO
# ======================================================================

def main():

    parser = argparse.ArgumentParser(
        description="CASING — Etapa 3: Comparação entre penalidade binária e sigmoide."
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
        default=POINTS_PER_FACE,
        help=f"Número de pontos por face para figuras poliédricas (padrão: {POINTS_PER_FACE})",
    )
    parser.add_argument(
        "--numPoints",
        type=int,
        default=None,
        help="Número total de pontos para a figura gerada (opcional; sobrescreve --pointsPerFace)",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help="Desvio padrão do ruído gaussiano a injetar (padrão: 0.0)",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=EPSILON,
        help=f"Limiar epsilon do grafo CASING (padrão: {EPSILON})",
    )
    parser.add_argument(
        "--density",
        type=float,
        default=DENSITY,
        help=f"Expoente de densidade herdado do SING (padrão: {DENSITY})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=THRESHOLD,
        help=f"Threshold do produto escalar para descontinuidade normal (padrão: {THRESHOLD})",
    )
    parser.add_argument(
        "--penalty",
        type=float,
        default=PENALTY_VAL,
        help=f"Fator de penalidade máxima (padrão: {PENALTY_VAL})",
    )

    args = parser.parse_args()
    if args.pointsPerFace < 1:
        parser.error("--pointsPerFace deve ser maior ou igual a 1.")
    if args.numPoints is not None and args.numPoints < 1:
        parser.error("--numPoints deve ser maior ou igual a 1.")

    print("\n" + "=" * 60)
    print("CASING — ETAPA 3")
    print("PENALIDADE SIGMOIDE — EXPERIMENTO")
    print("=" * 60)

    print("\nConfiguração:")
    if args.filename:
        print(f"-> Arquivo: {args.filename}")
    else:
        print(f"-> Figura: {args.shape}")
        print(f"-> Pontos por face: {args.pointsPerFace}")
        if args.numPoints is not None:
            print(f"-> Total de pontos solicitado: {args.numPoints}")

    print(f"-> Ruído: {args.noise}")
    print(f"-> Epsilon: {args.epsilon}")
    print(f"-> Density: {args.density}")
    print(f"-> Threshold original: {args.threshold}")
    print(f"-> Penalty: {args.penalty}")
    print(f"-> Transição sigmoide: {SIGMOID_WIDTH}")

    # --------------------------------------------------------------
    # Geração ou carregamento da nuvem de pontos
    # --------------------------------------------------------------

    random.seed(SEED)
    np.random.seed(SEED)

    uniform_face_shapes = {"cube", "tetrahedron", "pyramid", "octahedron", "prism", "l_block"}

    if args.filename:
        points, normals, pcd = readPointCloud(args.filename)
        if args.noise > 0.0:
            pcd = add_gaussian_noise(pcd, std_dev=args.noise)
            points = np.asarray(pcd.points)
        if len(normals) == 0:
            pcd = prepare_casing_normals(pcd, k_neighbors=15)
            normals = np.asarray(pcd.normals)
        points_per_face = None
    else:
        points, normals, pcd = generateShapePointCloud(
            shape=args.shape,
            n_points_per_face=args.pointsPerFace,
            num_points=args.numPoints,
            noise_std=args.noise,
        )
        if args.shape == "cube":
            points_per_face = (
                max(1, args.numPoints // 6)
                if args.numPoints is not None
                else args.pointsPerFace
            )
        elif args.shape in uniform_face_shapes and args.numPoints is None:
            points_per_face = args.pointsPerFace
        else:
            points_per_face = None

    print(f"\n-> Total de pontos carregados/gerados: {len(points)}.")

    # --------------------------------------------------------------
    # Análise isolada da penalidade
    # --------------------------------------------------------------

    analyzePenaltyFunction()

    # --------------------------------------------------------------
    # Comparação completa
    # --------------------------------------------------------------

    comparePenalties(
        points,
        normals,
        epsilon=args.epsilon,
        density=args.density,
        threshold=args.threshold,
        penalty_val=args.penalty,
        points_per_face=points_per_face,
    )


if __name__ == "__main__":
    main()
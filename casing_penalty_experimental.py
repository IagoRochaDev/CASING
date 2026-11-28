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

    epsilon = 2.1
    threshold = 0.85
    penalty = 10.0
    transition_width = 0.05

a penalidade sigmoide produziu:

    3154 arestas
    12 componentes
    0 arestas entre faces diferentes

enquanto a formulação original produziu:

    5909 arestas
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

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

from input import generateCubePointCloud
from casing_geometry import computeCASINGDistances
from main import extractSINGEdges


# ======================================================================
# CONFIGURAÇÃO DO EXPERIMENTO
# ======================================================================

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
    transition_width=0.05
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
    Exibe valores de referência da penalidade sigmoide.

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
            transition_width=SIGMOID_WIDTH
        )

        print(
            f"-> dot = {dot:5.2f} | "
            f"penalty = {penalty:.4f}"
        )


# ======================================================================
# CÁLCULO EXPERIMENTAL DAS DISTÂNCIAS CASING
# ======================================================================

def computeCASINGDistancesSigmoid(
    points,
    normals,
    density=0.0,
    threshold=0.85,
    penalty_val=10.0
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
    # Cálculo das distâncias CASING
    # --------------------------------------------------------------

    for i in range(n_points):

        for j in range(i + 1, n_points):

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
                transition_width=SIGMOID_WIDTH
            )

            # ------------------------------------------------------
            # Fator de densidade
            # ------------------------------------------------------

            density_factor = (
                (1.0 / euclidean_distance)
                ** density
                if density != 0.0
                else 1.0
            )

            # ------------------------------------------------------
            # Distância CASING
            #
            # A estrutura permanece igual à utilizada pelo CASING.
            # Somente a penalidade foi modificada.
            # ------------------------------------------------------

            casing_distance = (
                (euclidean_distance * penalty)
                / (nn[i] + nn[j])
            ) * density_factor

            dist_mat[i, j] = casing_distance
            dist_mat[j, i] = casing_distance

            lower_tri.append(casing_distance)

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

    edges, adj_mat = extractSINGEdges(
        dist_mat,
        epsilon=epsilon
    )

    n_components, labels = connected_components(
        csgraph=adj_mat,
        directed=False,
        return_labels=True
    )

    print(
        f"-> Epsilon de corte: {epsilon}"
    )

    print(
        f"-> Arestas mantidas: {len(edges)}"
    )

    print(
        f"-> Componentes/Faces identificadas: "
        f"{n_components}"
    )

    return (
        edges,
        adj_mat,
        n_components,
        labels
    )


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

    Cada bloco de pontos possui points_per_face pontos.

    Para o cubo sintético:

        Face 0 -> pontos 0   até 149
        Face 1 -> pontos 150 até 299
        Face 2 -> pontos 300 até 449
        Face 3 -> pontos 450 até 599
        Face 4 -> pontos 600 até 749
        Face 5 -> pontos 750 até 899
    """

    cross_face_edges = 0

    for edge in edges:

        i, j = edge

        face_i = i // points_per_face
        face_j = j // points_per_face

        if face_i != face_j:

            cross_face_edges += 1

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
    penalty_val=10.0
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
        points_per_face=POINTS_PER_FACE,
        epsilon=epsilon
    )

    original_cross_face = analyzeCrossFaceEdges(
        original_edges,
        points_per_face=POINTS_PER_FACE
    )

    print(
        f"-> Arestas entre faces diferentes: "
        f"{original_cross_face}"
    )

    # ==============================================================
    # CASING EXPERIMENTAL
    # ==============================================================

    print("\n" + "-" * 60)
    print("CASING EXPERIMENTAL — PENALIDADE SIGMOIDE")
    print("-" * 60)

    sigmoid_dist_mat, _ = computeCASINGDistancesSigmoid(
        points,
        normals,
        density=density,
        threshold=threshold,
        penalty_val=penalty_val
    )

    (
        sigmoid_edges,
        sigmoid_adj_mat,
        sigmoid_components,
        sigmoid_labels
    ) = analyzeCasing(
        sigmoid_dist_mat,
        points_per_face=POINTS_PER_FACE,
        epsilon=epsilon
    )

    sigmoid_cross_face = analyzeCrossFaceEdges(
        sigmoid_edges,
        points_per_face=POINTS_PER_FACE
    )

    print(
        f"-> Arestas entre faces diferentes: "
        f"{sigmoid_cross_face}"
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
        f"-> Componentes — binária: "
        f"{original_components}"
    )

    print(
        f"-> Componentes — sigmoide: "
        f"{sigmoid_components}"
    )

    print(
        f"-> Arestas entre faces — binária: "
        f"{original_cross_face}"
    )

    print(
        f"-> Arestas entre faces — sigmoide: "
        f"{sigmoid_cross_face}"
    )

    # ==============================================================
    # CONCLUSÃO EXPERIMENTAL
    # ==============================================================

    print("\n" + "=" * 60)
    print("CONCLUSÃO EXPERIMENTAL")
    print("=" * 60)

    if sigmoid_cross_face > original_cross_face:

        print(
            "-> A penalidade sigmoide criou mais conexões "
            "entre faces diferentes."
        )

        print(
            "-> Isso indica perda de separação geométrica "
            "entre as faces do cubo."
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
        and sigmoid_cross_face == original_cross_face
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

    print("\n" + "=" * 60)
    print("CASING — ETAPA 3")
    print("PENALIDADE SIGMOIDE — EXPERIMENTO")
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
        f"-> Epsilon: "
        f"{EPSILON}"
    )

    print(
        f"-> Density: "
        f"{DENSITY}"
    )

    print(
        f"-> Threshold original: "
        f"{THRESHOLD}"
    )

    print(
        f"-> Penalty: "
        f"{PENALTY_VAL}"
    )

    print(
        f"-> Transição sigmoide: "
        f"{SIGMOID_WIDTH}"
    )

    # --------------------------------------------------------------
    # Geração do cubo sintético
    # --------------------------------------------------------------

    points, normals, pcd = generateCubePointCloud(
        n_points_per_face=POINTS_PER_FACE
    )

    print(
        f"Cubo 3D sintético gerado: "
        f"{len(points)} pontos "
        f"({POINTS_PER_FACE} por face)."
    )

    print(
        "\n-> Normais fornecidas pelo cubo sintético."
    )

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
        epsilon=EPSILON,
        density=DENSITY,
        threshold=THRESHOLD,
        penalty_val=PENALTY_VAL
    )


if __name__ == "__main__":
    main()
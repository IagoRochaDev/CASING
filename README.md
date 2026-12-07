# CASING

**Curvature-Aware Stability-Incorporated Neighborhood Graph for 3D Point Clouds**

Projeto de pesquisa em Computação Gráfica desenvolvido no curso de Bacharelado em Ciência da Computação do IFNMG — Campus Montes Claros.

O CASING é uma extensão experimental do **SING (Stability-Incorporated Neighborhood Graph)** para segmentação de nuvens de pontos 3D. A proposta incorpora informações geométricas locais — baseadas na orientação relativa dos vetores normais — à métrica de estabilidade do grafo para identificar descontinuidades geométricas (como arestas e quinas de 90°) e separar superfícies distintas.

---

## 1. Objetivo e relação com o SING

O projeto adapta a estrutura modular do SING original para nuvens de pontos 3D, preservando a extração de arestas estáveis e a decomposição em componentes conexas, mas modificando a função de distância para penalizar pares de pontos com normais divergentes:

- Quando o produto escalar entre as normais supera o limiar definido (`dot > threshold`), a aresta recebe fator neutro (`1.0`).
- Quando `dot <= threshold`, é aplicada a penalidade de descontinuidade (`penalty = 10.0`), inibindo conexões através de quinas vivas.

> **Nota terminológica:** a implementação atual **não calcula curvatura diferencial diretamente**. O termo *curvature-aware* refere-se à incorporação do indicador geométrico de descontinuidade normal.

---

## 2. Estrutura do projeto

```text
CASING/
├── casing_main.py                           # Pipeline principal do CASING (CLI)
├── casing_geometry.py                       # Métrica de distâncias CASING + teste unitário
├── input.py                                 # Leitura de nuvens 3D e geração de figuras sintéticas
├── main.py                                  # Extração das arestas estáveis (herdada do SING)
├── draw.py                                  # Visualização 3D de clusters via Open3D
├── compare.py                               # Diagrama de persistência via GUDHI
├── utils.py                                 # Estimação/orientação de normais e ruído gaussiano
│
├── experimental_utils.py                    # Utilitários compartilhados pelos scripts experimentais
├── casing_main_experimental.py              # Etapa 2: análises de conectividade e fragmentação
├── casing_geometry_experimental.py          # Etapa 2: métrica com instrumentação NN da Face 3
├── casing_penalty_experimental.py           # Etapa 3: penalidade sigmoide (normalizada e não normalizada)
├── casing_penalty_sqr.py                    # Variante experimental: penalidade quadrática de orientação
├── casing_anisotropy_experimental.py        # Etapa 4: PCA local, anisotropia, λ₃ e orientação principal
├── casing_surface_variation_experimental.py # Etapa 4: Surface Variation global e localizada (P90)
│
├── artigo_overleaf/
│   ├── main.tex                             # Manuscrito LaTeX do projeto
│   ├── referencias.bib                      # Base bibliográfica BibTeX
│   └── images/                              # Figuras do artigo
│
├── requirements.txt                         # Dependências Python
└── README.md
```

### Módulos principais

- **`casing_main.py`**: executa o pipeline completo (entrada/geração da nuvem, estimação de normais quando ausentes, matriz de distâncias CASING, extração de arestas estáveis, componentes conexas, diagrama de persistência via GUDHI por compatibilidade estrutural com o SING e visualização 3D).
- **`casing_geometry.py`**: implementa `computeCASINGDistances` (distância euclidiana combinada à penalidade por descontinuidade normal e ao fator de densidade do SING) e o teste unitário `verify_curvature_penalty`.
- **`input.py`**: leitura de arquivos 3D (`.ply`, `.pcd`, `.xyz`) via Open3D e geração de modelos sintéticos com normais analíticas: cubo `[0, 1]^3` (`cube`), cubo 4D projetado (`tesseract`/`cubo4d`), poliedros (`tetrahedron`, `pyramid`, `octahedron`, `prism`, `l_block`), superfícies curvas/mistas (`cylinder`, `cone`, `sphere`, `torus`) e modelos orgânicos curvos (`cat`/`gato`, `chicken`/`galinha`, `fish`/`peixe`).
- **`main.py`**: implementa `extractSINGEdges` para extração de arestas com distância `<= epsilon`.
- **`draw.py`**: renderização interativa dos clusters 3D no Open3D (`drawPointCloudClusters`).
- **`compare.py`**: cálculo do diagrama de persistência via GUDHI (`compute_persistence_diagram`, mantido para análises topológicas futuras).
- **`utils.py`**: preparação/orientação consistente de normais (`prepare_casing_normals`) e injeção de ruído gaussiano (`add_gaussian_noise`).

---

## 3. Configuração do ambiente

Recomenda-se utilizar um ambiente virtual Python (`venv`):

```bash
python -m venv .venv
```

Ative o ambiente virtual conforme o sistema operacional:

- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```

Em seguida, instale as dependências:

```bash
pip install -r requirements.txt
```

---

## 4. Execução

### Pipeline principal (`casing_main.py`)

```bash
# Cubo sintético padrão (900 pontos, seed=1335, epsilon=2.1) com visualização 3D
python casing_main.py

# Execução em modo headless (sem abrir janela gráfica)
python casing_main.py --noDraw

# Definindo epsilon e ruído gaussiano
python casing_main.py --epsilon 2.1 --noise 0.01

# Exibindo vetores normais na visualização 3D
python casing_main.py --showNormals

# Executando sobre outras figuras sintéticas (aceita inglês ou português)
python casing_main.py --shape tesseract
python casing_main.py --shape cilindro
python casing_main.py --shape gato --numPoints 1050 --showNormals

# Executando sobre um arquivo de nuvem de pontos externo
python casing_main.py --filename examples/knot.ply --noDraw
```

### Teste unitário e scripts experimentais

```bash
python casing_geometry.py
python casing_main_experimental.py --noDraw
python casing_main_experimental.py --shape cubo4d --noDraw
python casing_penalty_experimental.py
python casing_penalty_experimental.py --shape gato
python casing_penalty_sqr.py
python casing_penalty_sqr.py --lambda 20.0 --showNormals
python casing_anisotropy_experimental.py
python casing_surface_variation_experimental.py
```

---

## 5. Configuração de referência

Todos os experimentos sobre o cubo sintético `[0, 1]^3` utilizam semente `1335` para garantir reprodutibilidade:

| Parâmetro | Valor |
| --- | ---: |
| Semente (`seed`) | `1335` |
| Pontos por face | `150` |
| Total de pontos (6 faces) | `900` |
| Limiar de corte (`epsilon`) | `2.1` |
| Densidade (`density`) | `0.0` |
| Limiar das normais (`threshold`) | `0.85` |
| Penalidade (`penalty`) | `10.0` |
| Vizinhos para normais / PCA (`k`) | `15` |

---

## 6. Resultados do CASING principal

Na avaliação sobre o cubo sintético (`seed = 1335`, normais analíticas preservadas):

| Cenário | `epsilon` | Ruído (`noise`) | Arestas | Componentes | Cross-face | Observação |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Calibração inicial | `1.8` | `0.00` | `4402` | `7` | `0` | Face 3 fragmentada (`[148, 2]`) |
| **Referência** | **`2.1`** | **`0.00`** | **`5867`** | **`6`** | **`0`** | 6 faces intactas (`150` pts cada) |
| Robustez posicional | `2.1` | `0.01` | `6852` | `6` | `0` | 6 faces intactas sob perturbação posicional |

> A avaliação sob ruído com estimação simultânea de normais (sem normais analíticas) permanece como trabalho futuro.

---

## 7. Experimentos realizados

As variantes investigadas foram mantidas isoladas da implementação principal para evitar alterações sem ganho comprovado e documentar todas as decisões experimentais.

### 7.1. Calibração de `epsilon` e análise de fragmentação (Etapa 2)

Os scripts `casing_main_experimental.py` e `casing_geometry_experimental.py` investigaram a fragmentação interna observada em `epsilon = 1.8` (pontos 451 e 560 isolados na Face 3 devido a distâncias NN muito reduzidas) e estabeleceram `epsilon = 2.1` como configuração de referência.

### 7.2. Penalidade contínua sigmoide (Etapa 3)

Registrada em `casing_penalty_experimental.py`, avaliou a substituição da penalidade binária por uma transição sigmoide centrada em `threshold = 0.85` com largura `0.05`.

| Variante (`seed = 1335`, `epsilon = 2.1`) | Arestas | Componentes | Cross-face |
| --- | ---: | ---: | ---: |
| CASING original (binária) | `5867` | `6` | `0` |
| Sigmoide não normalizada (`penalty(1.0) = 1.4268`) | `2996` | `11` | `0` |
| Sigmoide normalizada em `[-1, 1]` (`penalty(1.0) = 1.0000`) | `5867` | `6` | `0` |

A sigmoide sem normalização reduziu drasticamente a conectividade interna e elevou a fragmentação (11 componentes), pois aplica penalidade ~1,43 mesmo a normais paralelas. Sua versão normalizada apenas igualou o comportamento binário sobre normais analíticas, sem ganho adicional. **Decisão: descartada.**

### 7.3. Medidas geométricas locais via PCA (Etapa 4)

Registradas em `casing_anisotropy_experimental.py` e `casing_surface_variation_experimental.py` (`k = 15`, `seed = 1335`, `epsilon = 2.1`):

- **Anisotropia tradicional** (`(λ₁ - λ₂) / λ₁`): não apresentou relação clara com a proximidade das arestas do cubo. **Descartada.**
- **Autovalor `λ₃`**: sensível às quinas, mas com efeito praticamente nulo na conectividade (`5865` arestas com `α = 1.0`; `5861` com `α = 2.0`; ambos `6` componentes e `0` cross-face). **Descartado.**
- **Orientação do autovetor principal**: reduziu fortemente as arestas e reintroduziu fragmentação na Face 3 (`4942` arestas com `α = 1.0`; `4300` com `α = 2.0`; ambos `7` componentes e `0` cross-face). **Descartada.**
- **Surface Variation (`λ₃ / (λ₁ + λ₂ + λ₃)`)** — global e localizada no percentil 90 (P90):

| Cenário (`seed = 1335`, `epsilon = 2.1`) | `noise = 0.00` (Arestas / Comp.) | `noise = 0.10` (Arestas / Comp.) | Cross-face |
| --- | :---: | :---: | ---: |
| CASING original | `5867 / 6` | `13923 / 6` | `0` |
| Surface Variation global (`α = 1.0`) | `5721 / 7` | `10202 / 6` | `0` |
| Surface Variation global (`α = 2.0`) | `5582 / 7` | `7736 / 6` | `0` |
| Surface Variation localizada P90 (`α = 1.0`) | `5814 / 7` | `13329 / 6` | `0` |
| Surface Variation localizada P90 (`α = 2.0`) | `5767 / 7` | `12860 / 6` | `0` |

No cubo limpo, todas as variantes de Surface Variation fragmentaram a Face 3 (`7` componentes); sob ruído elevado (`0.10`, normais analíticas), apenas reduziram arestas sem melhorar a segmentação. **Descartada.**

### 7.4. Penalidade quadrática de orientação (`casing_penalty_sqr.py`)

Implementada em `casing_penalty_sqr.py`, avalia uma penalidade contínua baseada no quadrado da diferença angular normalizada entre os vetores normais unitários de cada par de pontos `(i, j)`:

```text
dot(i, j)  = n_i · n_j
θ(i, j)    = arccos(clip(dot(i, j), -1, 1))
θ_norm     = θ(i, j) / π
P(i, j)    = 1 + λ · (θ_norm)²
```

A penalidade é integrada multiplicativamente à distância base do CASING reutilizando `computeCASINGDistances` (`casing_geometry.py`) com penalidade neutra (`threshold=-2.0`, `penalty_val=1.0`), preservando exatamente o cálculo de `nn`, a normalização por `nn_i + nn_j` e o fator de densidade:

```text
D_CASING(i, j) = (d(i, j) · P(i, j)) / (nn_i + nn_j) · F_density
```

**Comportamento angular de `P(i, j)`:**

| Diferença angular | `θ_norm` | Penalidade `P(i, j)` | Valor com `λ = 0.5` |
| --- | ---: | --- | ---: |
| `0°` | `0.00` | `1` | `1.00000` |
| `45°` | `0.25` | `1 + 0.0625·λ` | `1.03125` |
| `90°` | `0.50` | `1 + 0.2500·λ` | `1.12500` |
| `135°` | `0.75` | `1 + 0.5625·λ` | `1.28125` |
| `180°` | `1.00` | `1 + λ` | `1.50000` |

**Interface CLI (`casing_penalty_sqr.py`):**

Mantém os argumentos de `casing_main.py` (`--filename`, `--shape`, `--pointsPerFace`, `--numPoints`, `--noise`, `--epsilon`, `--density`, `--showNormals`, `--noDraw`), remove `--threshold` e `--penalty` (inaplicáveis à formulação contínua) e adiciona `--lambda` (padrão `0.5`). Exibe tanto o grafo de arestas (`drawCasingGraph`) quanto os clusters 3D (`drawPointCloudClusters`).

**Resultados comparativos (`seed = 1335`, `epsilon = 2.1`, `density = 0.0`):**

| Figura / Cenário | Arestas (intra / cross) | Componentes | Observação |
| --- | --- | ---: | --- |
| Cubo — CASING original (binária) | `5867` (`5867 / 0`) | `6` | 6 faces separadas |
| Cubo — Quadrática (`λ = 0.5`) | `6889` (`5867 / 1022`) | `1` | `P(90°) = 1.125` insuficiente para bloquear quinas |
| Cubo — Quadrática (`λ = 5.0`) | `5963` (`5867 / 96`) | `1` | Ainda mantém `96` conexões cross-face |
| Cubo — Quadrática (`λ = 20.0`) | `5867` (`5867 / 0`) | `6` | `P(90°) = 6.00` recupera separação total |
| Cubo — Quadrática (`λ = 36.0`) | `5867` (`5867 / 0`) | `6` | `P(90°) = 10.00` equivale em `90°` ao CASING binário |
| Tetraedro — Quadrática (`λ = 0.5`) | `4553` (`3899 / 654`) | `1` | Original: `3899` arestas (`0` cross) / `4` comp. |
| Cilindro — Quadrática (`λ = 0.5`) | `7337` | `1` | Original: `6717` arestas / `3` comp. |
| Esfera — Quadrática (`λ = 0.5`) | `6948` | `1` | Original: `7023` arestas / `1` comp. |
| Gato (`cat`) — Quadrática (`λ = 0.5`) | `8155` | `1` | Original: `4614` arestas / `16` comp. |
| Cubo 4D (`tesseract`) — Quadrática (`λ = 0.5`) | `11814` | `1` | Original: `6830` arestas / `26` comp. |

Com `λ = 0.5`, a penalidade em quinas de `90°` (`1.125`) é muito suave para `epsilon = 2.1`, preservando toda a conectividade intra-face mas permitindo arestas através das quinas e colapsando as superfícies em `1` componente; a separação das faces é recuperada apenas para valores elevados de intensidade (`λ >= 20.0`).

### 7.5. Resumo das decisões arquiteturais

```text
CASING principal
├── orientação relativa das normais (binária) → mantida
├── penalidade sigmoide                       → descartada
├── penalidade quadrática angular             → variante experimental (casing_penalty_sqr.py)
├── anisotropia tradicional                   → descartada
├── Surface Variation (global e P90)          → descartada
├── λ₃                                        → descartado
└── orientação do autovetor principal         → descartada
```

---

## 8. Arquivos experimentais

Os arquivos abaixo documentam e reproduzem cada investigação sem interferir no pipeline principal:

- **`experimental_utils.py`**: funções utilitárias compartilhadas pelos experimentos (PCA local, Surface Variation, modulação de distâncias, avaliação de grafo e estatísticas por face).
- **`casing_main_experimental.py`**: executa o pipeline da Etapa 2 com análises de conectividade intra/entre faces, componentes pequenos e pontos problemáticos.
- **`casing_geometry_experimental.py`**: versão da Etapa 2 de `computeCASINGDistances` com instrumentação opcional (`debug_face3=True`) da distribuição NN da Face 3.
- **`casing_penalty_experimental.py`**: experimento da Etapa 3 comparando penalidade binária e sigmoide (sem e com normalização).
- **`casing_penalty_sqr.py`**: variante experimental com penalidade quadrática de orientação angular (`P = 1 + λ·(θ/π)²`), reutilizando `computeCASINGDistances`, `drawCasingGraph` e `drawPointCloudClusters`.
- **`casing_anisotropy_experimental.py`**: experimento da Etapa 4 avaliando autovalores da PCA, anisotropia tradicional, Surface Variation, distância às 12 arestas do cubo, `λ₃` e orientação principal.
- **`casing_surface_variation_experimental.py`**: experimento da Etapa 4 comparando Surface Variation global e localizada (P90) nos cenários sem ruído (`0.0`) e com ruído elevado (`0.10`).

---

## 9. Declaração ética de uso de Inteligência Artificial

Em conformidade com boas práticas de integridade científica e transparência acadêmica, declara-se que ferramentas de Inteligência Artificial generativa foram utilizadas de forma auxiliar e supervisionada ao longo do desenvolvimento deste projeto:

- **Escopo de apoio:** auxílio na estruturação e refatoração modular do código Python, apoio à depuração, elaboração de scripts de automação experimental, revisão textual e formatação da documentação (README e manuscrito LaTeX).
- **Supervisão e validação humana:** todo código, texto e sugestão produzidos com apoio de IA foram criticamente revisados, adaptados, testados e validados pelos autores.
- **Integridade e reprodutibilidade dos dados:** nenhum dado, métrica, tabela ou figura (com exceção da figura: [`artigo_overleaf/images/figura1_sing_casing.jpeg`](artigo_overleaf/images/figura1_sing_casing.jpeg)) foi fabricado por IA. Todos os resultados reportados no repositório e no artigo são provenientes da execução efetiva e reproduzível dos scripts disponibilizados neste projeto (com controle determinístico de semente).
 
---

## 10. Referências

- Marin, Diana; et al. **SING: Stability-Incorporated Neighborhood Graph**. *SIGGRAPH Asia 2024*.
- Referências completas disponíveis em [`artigo_overleaf/referencias.bib`](artigo_overleaf/referencias.bib).


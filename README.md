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
├── input.py                                 # Leitura de nuvens 3D e geração do cubo sintético
├── main.py                                  # Extração das arestas estáveis (herdada do SING)
├── draw.py                                  # Visualização 3D de clusters via Open3D
├── compare.py                               # Diagrama de persistência via GUDHI
├── utils.py                                 # Estimação/orientação de normais e ruído gaussiano
│
├── experimental_utils.py                    # Utilitários compartilhados pelos scripts experimentais
├── casing_main_experimental.py              # Etapa 2: análises de conectividade e fragmentação
├── casing_geometry_experimental.py          # Etapa 2: métrica com instrumentação NN da Face 3
├── casing_penalty_experimental.py           # Etapa 3: penalidade sigmoide (normalizada e não normalizada)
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
- **`input.py`**: leitura de arquivos 3D (`.ply`, `.pcd`, `.xyz`) via Open3D e geração do cubo sintético `[0, 1]^3` com normais analíticas.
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

# Executando sobre um arquivo de nuvem de pontos externo
python casing_main.py --filename examples/knot.ply --noDraw
```

### Teste unitário e scripts experimentais

```bash
python casing_geometry.py
python casing_main_experimental.py --noDraw
python casing_penalty_experimental.py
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

### 7.4. Resumo das decisões arquiteturais

```text
CASING principal
├── orientação relativa das normais (binária) → mantida
├── penalidade sigmoide                       → descartada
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
- **`casing_anisotropy_experimental.py`**: experimento da Etapa 4 avaliando autovalores da PCA, anisotropia tradicional, Surface Variation, distância às 12 arestas do cubo, `λ₃` e orientação principal.
- **`casing_surface_variation_experimental.py`**: experimento da Etapa 4 comparando Surface Variation global e localizada (P90) nos cenários sem ruído (`0.0`) e com ruído elevado (`0.10`).

---

## 10. Referências

- Marin, Diana; et al. **SING: Stability-Incorporated Neighborhood Graph**. *SIGGRAPH Asia 2024*.
- Referências completas disponíveis em [`artigo_overleaf/referencias.bib`](artigo_overleaf/referencias.bib).


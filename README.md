# CASING

**Curvature-Aware Stability-Incorporated Neighborhood Graph for 3D Point Clouds**

Projeto de pesquisa em Computação Gráfica desenvolvido no curso de Bacharelado em Ciência da Computação do IFNMG — Campus Montes Claros.

O CASING é uma extensão experimental do **SING (Stability-Incorporated Neighborhood Graph)** para segmentação de nuvens de pontos 3D. A proposta investiga o uso de informações geométricas locais, especialmente relacionadas à orientação das normais, para tornar a construção do grafo mais adequada à identificação de descontinuidades geométricas.

---

## 1. Objetivo

O objetivo do projeto é investigar uma adaptação do SING para nuvens de pontos 3D, utilizando informações geométricas locais na definição das distâncias do grafo.

A implementação atual utiliza a orientação relativa das normais como indicador geométrico para aplicar uma penalização entre pontos com orientações diferentes.

O projeto também investigou diferentes alternativas para melhorar a robustez da segmentação, mantendo a implementação principal separada dos experimentos.

---

## 2. Estrutura do projeto

Os principais arquivos do projeto são:

```text
CASING/
│
├── casing_main.py
├── casing_geometry.py
├── casing_anisotropy_experimental.py
├── casing_penalty_experimental.py
│
├── input.py
├── main.py
├── compare.py
├── draw.py
├── utils.py
│
├── requirements.txt
├── referencias.bib
└── README.md
```

### Arquivos principais

#### `casing_main.py`

Executa o pipeline principal do CASING:

1. geração ou leitura da nuvem de pontos;
2. preparação das normais quando necessário;
3. cálculo da matriz de distâncias CASING;
4. extração das arestas estáveis;
5. identificação das componentes conexas;
6. cálculo da homologia persistente;
7. visualização dos resultados.

#### `casing_geometry.py`

Contém a implementação da distância CASING.

A distância utiliza a distância euclidiana combinada com um fator geométrico baseado na orientação relativa das normais.

#### `input.py`

Responsável pela entrada e geração das nuvens de pontos utilizadas nos experimentos.

Inclui a geração do cubo sintético utilizado como principal cenário de validação.

#### `main.py`

Contém a rotina de extração das arestas estáveis herdada da estrutura original do SING.

#### `draw.py`

Contém as rotinas de visualização 3D.

#### `compare.py`

Contém as rotinas relacionadas ao cálculo e análise da homologia persistente.

#### `utils.py`

Contém funções auxiliares, incluindo preparação de normais e geração de ruído gaussiano.

---

# 3. Configuração do ambiente

O projeto foi desenvolvido e testado em ambiente Windows utilizando Python.

A instalação das dependências pode ser feita com:

```powershell
pip install -r requirements.txt
```

É recomendado utilizar um ambiente virtual:

```powershell
python -m venv .venv
```

No PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Depois:

```powershell
pip install -r requirements.txt
```

---

# 4. Execução

Para executar o CASING utilizando o cubo sintético:

```powershell
python casing_main.py
```

Para executar sem abrir a janela gráfica:

```powershell
python casing_main.py --noDraw
```

Também é possível definir explicitamente o valor de epsilon:

```powershell
python casing_main.py --epsilon 2.1
```

Para adicionar ruído gaussiano:

```powershell
python casing_main.py --epsilon 2.1 --noise 0.01
```

Para visualizar as normais:

```powershell
python casing_main.py --showNormals
```

---

# 5. Configuração principal

A configuração utilizada como referência para o cubo sintético é:

| Parâmetro             | Valor |
| --------------------- | ----: |
| Pontos por face       |   150 |
| Total de pontos       |   900 |
| ε (epsilon)           |   2.1 |
| Densidade             |   0.0 |
| Threshold das normais |  0.85 |
| Penalidade            |  10.0 |
| KNN                   |    15 |

O cubo possui seis faces, com 150 pontos por face.

---

# 6. CASING principal

A implementação atual mantém a arquitetura modular baseada no SING.

A distância CASING utiliza a orientação relativa das normais como indicador geométrico.

De forma simplificada, quando as normais apresentam orientação semelhante, a conexão entre os pontos não recebe a penalização de descontinuidade. Quando a diferença de orientação ultrapassa o limiar definido, é aplicada uma penalização.

É importante destacar que a implementação atual **não calcula curvatura diferencial diretamente**. O termo "curvature-aware" é utilizado no contexto da incorporação de um indicador geométrico relacionado à orientação das normais.

---

# 7. Resultados com o cubo sintético

O cubo sintético foi utilizado para avaliar a capacidade do CASING de preservar a conectividade dentro de cada face e evitar conexões entre faces diferentes.

Com:

```text
epsilon = 1.8
```

foram observadas:

```text
4402 arestas
7 componentes
```

A análise mostrou que uma das faces estava fragmentada em duas componentes.

Após a investigação da conectividade, foi utilizado:

```text
epsilon = 2.1
```

Com essa configuração:

```text
5867 arestas
6 componentes
0 arestas entre faces
```

Cada uma das seis faces do cubo foi identificada como uma componente conexa.

A configuração `epsilon = 2.1` foi adotada como referência para os experimentos seguintes.

---

# 8. Teste de robustez com ruído

Também foi realizado um teste adicionando ruído gaussiano à nuvem de pontos.

Com:

```text
epsilon = 2.1
noise = 0.01
```

o CASING manteve:

```text
6 componentes
0 conexões entre faces
```

Esse resultado indicou que a configuração selecionada apresentou comportamento robusto diante do nível de ruído testado.

---

# 9. Experimentos realizados

Além da implementação principal, foram realizados experimentos separados para investigar possíveis melhorias.

Os experimentos foram mantidos em arquivos independentes para evitar alterações não justificadas no CASING principal.

## 9.1. Robustez e conectividade

Foi investigado o comportamento do grafo em relação à fragmentação das faces do cubo.

A análise avaliou:

- quantidade de arestas;
- número de componentes conexas;
- conexões entre faces;
- componentes pequenas;
- pontos associados à fragmentação.

A partir desses testes, `epsilon = 2.1` foi definido como configuração de referência.

---

## 9.2. Modificação da penalidade

Foi investigada uma alternativa baseada em uma função sigmoide para substituir a penalização original por uma transição mais suave.

O experimento está registrado em:

```text
casing_penalty_experimental.py
```

A variante sigmoide manteve a separação entre as faces, mas reduziu significativamente a conectividade interna.

Resultado observado:

```text
CASING original:
5909 arestas
6 componentes
0 cross-face

CASING com penalidade sigmoide:
3154 arestas
12 componentes
0 cross-face
```

Dessa forma, a penalização sigmoide foi descartada e não foi incorporada à implementação principal.

---

# 10. Anisotropia e PCA

Foi realizada uma investigação experimental utilizando PCA local para verificar se características geométricas derivadas dos autovalores poderiam melhorar o CASING.

O experimento está registrado em:

```text
casing_anisotropy_experimental.py
```

Foram investigados:

- λ₁;
- λ₂;
- λ₃;
- Surface Variation;
- anisotropia tradicional;
- orientação do autovetor principal;
- comportamento dessas medidas em relação à proximidade das quinas;
- integração experimental dessas medidas à distância CASING.

A investigação foi realizada sobre o cubo sintético de 900 pontos, utilizando:

```text
KNN = 15
epsilon = 2.1
```

---

## 10.1. Anisotropia tradicional

Foi analisada a medida:

```text
Anisotropia = (λ1 - λ2) / λ1
```

Os resultados não mostraram uma relação suficientemente clara entre essa medida e a proximidade das quinas do cubo.

Por isso, a anisotropia tradicional não foi incorporada ao CASING principal.

---

## 10.2. Surface Variation

A Surface Variation foi calculada utilizando:

```text
Surface Variation =
λ3 / (λ1 + λ2 + λ3)
```

A medida apresentou maior sensibilidade à proximidade das quinas do que a anisotropia tradicional.

Entretanto, os testes de integração com a distância CASING não apresentaram melhoria suficiente na segmentação.

Também foram realizados testes com ruído e com aplicação localizada da Surface Variation.

A alternativa foi descartada para a implementação principal.

---

## 10.3. λ₃

O autovalor λ₃ apresentou comportamento sensível à proximidade das quinas.

Foi realizada uma integração experimental utilizando λ₃ para modificar a distância CASING.

Os resultados, entretanto, foram praticamente equivalentes aos obtidos pelo CASING original.

Consequentemente, λ₃ não foi incorporado à implementação principal.

---

## 10.4. Orientação do autovetor principal

Também foi investigado um indicador baseado na orientação do principal autovetor da PCA.

A medida não apresentou uma relação clara com a proximidade das quinas.

Além disso, quando aplicada ao CASING com maior intensidade, provocou fragmentação das componentes.

Essa alternativa também foi descartada.

---

# 11. Decisão sobre a investigação de anisotropia

Após os testes realizados, decidiu-se **encerrar a investigação das alternativas de anisotropia avaliadas nesta etapa do projeto**.

As variantes investigadas não apresentaram evidências suficientes para justificar alterações na implementação principal do CASING.

Portanto:

```text
CASING principal
      │
      ├── orientação das normais → mantida
      │
      ├── penalidade sigmoide → descartada
      │
      ├── anisotropia tradicional → descartada
      │
      ├── Surface Variation → descartada
      │
      ├── λ₃ → descartado
      │
      └── orientação do autovetor → descartada
```

Os arquivos experimentais mantidos no projeto documentam os testes realizados e as decisões tomadas durante o desenvolvimento.

---

# 12. Estado atual do projeto

A implementação principal do CASING permanece baseada na formulação definida após os experimentos de robustez.

A configuração de referência é:

```text
ε = 2.1
threshold = 0.85
penalty = 10.0
density = 0.0
```

Para o cubo sintético de 900 pontos, essa configuração produz:

```text
6 componentes
0 conexões entre faces
```

As alternativas investigadas durante as fases experimentais não foram incorporadas ao código principal.

---

# 13. Arquivos experimentais

Os arquivos experimentais possuem finalidade de documentação e reprodução dos testes realizados.

```text
casing_penalty_experimental.py
```

Registra o experimento com penalidade sigmoide.

```text
casing_anisotropy_experimental.py
```

Registra a investigação de PCA, anisotropia, autovalores, Surface Variation e orientação do autovetor principal.

Esses arquivos não devem ser tratados como parte da implementação principal do CASING.

---

# 14. Relação com o SING

O CASING foi desenvolvido como uma extensão experimental do SING.

A arquitetura do projeto mantém componentes importantes da estrutura original, principalmente a extração das arestas estáveis e o processamento baseado no grafo.

O trabalho busca avaliar como informações geométricas de nuvens de pontos 3D podem ser incorporadas à construção desse tipo de grafo.

---

# 15. Trabalho futuro

Embora as alternativas investigadas não tenham sido incorporadas ao CASING principal, ainda existem possibilidades de avaliação futura.

Entre elas:

- testes com outras geometrias sintéticas;
- superfícies curvas;
- diferentes níveis e tipos de ruído;
- diferentes densidades de amostragem;
- nuvens de pontos reais;
- comparação mais ampla com métodos de segmentação de nuvens de pontos;
- avaliação quantitativa em bases de dados maiores.

Esses testes são considerados trabalhos futuros e não fazem parte da implementação atual.

---

# 16. Referências

O trabalho de referência principal é o SING:

Marin, Diana et al. **SING: Stability-Incorporated Neighborhood Graph**. SIGGRAPH Asia 2024.

## 17. Observação

Os resultados apresentados neste README correspondem aos experimentos realizados durante o desenvolvimento do projeto. As variantes experimentais foram mantidas separadas da implementação principal para preservar a estabilidade do CASING e permitir a documentação das alternativas investigadas.
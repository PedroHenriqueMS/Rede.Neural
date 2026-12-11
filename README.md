# Treinando uma rede neural para reconhecer entidades em textos jurídicos

**Trabalho da disciplina Introdução às Redes Neurais Artificiais — PPGCC/INF/UFG, 2026/2**
Autor: Pedro Henrique Machado Da Silva Albernaz

Este repositório treina e avalia uma rede neural (um Perceptron Multicamadas, MLP) para
**reconhecimento de entidades nomeadas (NER) em decisões judiciais brasileiras**, usando o
conjunto de dados público [LeNER-Br](https://github.com/peluz/lener-br). O foco do trabalho
**não** é obter o melhor modelo de NER possível, e sim **estudar, de forma controlada, como as
escolhas de treinamento afetam o resultado**:

| Fator estudado | Variações testadas |
|---|---|
| Algoritmo de otimização | SGD, SGD + momento, **RMSProp**, **Adam** (e AdamW na regularização) |
| Learning rate | 3 valores por otimizador, espaçados 10× (escala log) |
| Momento | μ ∈ {0; 0,5; 0,9; 0,99} e Nesterov no SGD; β1 ∈ {0; 0,5; 0,9} no vencedor |
| Inicialização dos pesos | padrão do PyTorch, Xavier/Glorot, He/Kaiming, N(0, 1) e zeros |
| Escalonamento do learning rate | constante, degraus, cosseno, aquecimento + cosseno, redução no platô |
| Regularização | dropout (0,3 e 0,5), *word dropout*, L2/weight decay, AdamW, *early stopping* |

**Resultado em uma frase.** Partindo de uma configuração "de livro" (Adam, lr = 0,001,
inicialização padrão, lr constante, sem regularização), a melhor combinação encontrada —
**RMSProp com lr = 0,01, sem momento, inicialização de He, aquecimento + cosseno e L2
(weight decay) = 1e-4** — elevou o F1 por entidade no **teste** de **0,573 ± 0,009** para
**0,667 ± 0,009** (média ± desvio-padrão em 5 sementes). O conjunto de teste só foi usado
nessa comparação final.

| Etapa | Escolha vencedora (critério: F1 médio no dev, 3 sementes) | F1 dev |
|---|---|---:|
| ponto de partida | Adam, lr = 0,001 | 0,518 ± 0,032 |
| E1 otimizador × lr | **RMSProp, lr = 0,01** | 0,536 ± 0,006 |
| E2 momento | **sem momento** (μ = 0,9 fez o RMSProp colapsar) | 0,536 ± 0,006 |
| E3 inicialização | **He** (empate técnico com a padrão do PyTorch) | 0,541 ± 0,012 |
| E4 agendamento | **1 época de aquecimento + cosseno** | 0,561 ± 0,012 |
| E5 regularização | **L2 / weight decay = 1e-4** | 0,611 ± 0,006 |

---

## Sumário

1. [O problema](#1-o-problema)
2. [Os dados](#2-os-dados-lener-br)
3. [O modelo](#3-o-modelo)
4. [Como medimos o desempenho](#4-como-medimos-o-desempenho)
5. [Como executar](#5-como-executar)
6. [Organização do código](#6-organização-do-código)
7. [Os fatores de treinamento, em poucas palavras](#7-os-fatores-de-treinamento-em-poucas-palavras)
8. [Desenho experimental](#8-desenho-experimental)
9. [Resultados](#9-resultados)
10. [Conclusões e limitações](#10-conclusões-e-limitações)
11. [Referências](#11-referências)

---

## 1. O problema

Reconhecimento de entidades nomeadas é a tarefa de encontrar, em um texto, trechos que se
referem a "coisas" com nome próprio e dizer de que tipo elas são. Em uma decisão judicial:

> ( **[TST-AgR-AIRR-323-89.2014.5.02.0371]**<sub>JURISPRUDENCIA</sub> , Relator Ministro
> **[Cláudio Mascarenhas Brandão]**<sub>PESSOA</sub> , **[7ª Turma]**<sub>ORGANIZACAO</sub> , DEJT
> **[11/02/2016]**<sub>TEMPO</sub> ) AGRAVO DE INSTRUMENTO EM RECURSO DE REVISTA INTERPOSTO NA
> VIGÊNCIA DA **[LEI 13.015/2014]**<sub>LEGISLACAO</sub> .
>
> *(sentença real do conjunto de treino do LeNER-Br)*

**Relação com a minha pesquisa de mestrado.** A dissertação investiga se informações extraídas
de decisões judiciais (juízes, leis citadas, precedentes citados, datas) ajudam a recuperar
casos jurídicos relevantes. Hoje essas informações são extraídas por **expressões regulares**.
Um modelo de NER aprende a extrair as mesmas famílias de entidades a partir de exemplos
anotados — é a alternativa neural às regras escritas à mão. Este trabalho é um primeiro passo
nessa direção, em português e com dados públicos.

O problema é tratado como **classificação de cada palavra** em uma de 13 classes, usando o
esquema BIO: `B-X` (primeira palavra de uma entidade do tipo X), `I-X` (palavra seguinte da
mesma entidade) e `O` (fora de entidade).

```
Relator  Ministro  Cláudio   Mascarenhas  Brandão   ,  7ª             Turma          ,  DEJT  11/02/2016
O        O         B-PESSOA  I-PESSOA     I-PESSOA  O  B-ORGANIZACAO  I-ORGANIZACAO  O  O     B-TEMPO
```

## 2. Os dados: LeNER-Br

LeNER-Br (Luz de Araujo et al., PROPOR 2018) reúne documentos jurídicos brasileiros
(decisões de tribunais e textos legislativos) anotados manualmente com seis tipos de
entidade. É distribuído sob licença MIT. A divisão oficial em treino, desenvolvimento (dev) e teste é usada sem alteração.

| Conjunto | Sentenças | Tokens | Uso neste trabalho |
|---|---:|---:|---|
| Treino | 7.827 | 229.277 | ajustar os pesos da rede |
| Desenvolvimento (dev) | 1.176 | 41.166 | escolher a melhor época e a melhor configuração |
| Teste | 1.389 | 47.630 | **somente** na avaliação final (etapa E6) |

Tipos de entidade: `PESSOA`, `ORGANIZACAO`, `LOCAL`, `TEMPO`, `LEGISLACAO`, `JURISPRUDENCIA`.
Cerca de 86% dos tokens de treino têm a tag `O` — as classes são muito desbalanceadas.

## 3. O modelo

Um MLP não sabe ler uma sequência de tamanho variável. Para classificar a palavra na posição
*i*, mostramos à rede uma **janela fixa de 5 palavras** (*i*−2 … *i*+2), no estilo de
Collobert et al. (2011). Cada palavra da janela é descrita por três atributos, cada um com o
seu vetor aprendido (*embedding*):

```
  janela de 5 tokens  ──►  para cada token: palavra (64 d) + sufixo de 3 letras (16 d) + formato (8 d)
                           └──────────────── 5 × 88 = 440 números ────────────────┘
                                                   │
                                   Linear 440 → 256  ─ ReLU ─ Dropout
                                                   │
                                   Linear 256 → 128  ─ ReLU ─ Dropout
                                                   │
                                   Linear 128 → 13   ─ softmax (13 tags BIO)
```

- **palavra**: em minúsculas e com dígitos trocados por `0`; palavras vistas só uma vez no
  treino viram `<UNK>` (desconhecida), para a rede aprender a lidar com palavras novas;
- **sufixo**: as 3 últimas letras (ajuda com palavras raras: *-ção*, *-nte*, *-ado*);
- **formato**: minúscula, MAIÚSCULA, Título, número, contém dígito, pontuação ou outro.

O modelo tem cerca de 682 mil parâmetros e é treinado com **entropia cruzada** por token, em
lotes de 512 tokens, por 15 épocas. Treina em CPU, sem GPU (≈ 1 minuto por execução).

Escolhemos de propósito um modelo simples e rápido: o objetivo é rodar **mais de cem
treinamentos** para comparar escolhas de treinamento com várias sementes aleatórias.
Modelos sequenciais (BiLSTM-CRF, Transformers) obtêm F1 mais alto no LeNER-Br
(o artigo original reporta 86,6% de F1 por entidade no teste com LSTM-CRF), mas tornariam
inviável esse volume de experimentos em CPU.

## 4. Como medimos o desempenho

Acurácia por token é enganosa: um modelo que responde sempre `O` acerta ~86% dos tokens e
não encontra nenhuma entidade. Usamos o **F1 por entidade** (padrão CoNLL, biblioteca
`seqeval`): uma entidade só conta como acerto se **tipo e limites** estiverem exatamente
corretos.

- Precisão = entidades corretas ÷ entidades que o modelo previu
- Revocação = entidades corretas ÷ entidades que existem no gabarito
- F1 = 2 · P · R ÷ (P + R)  — o F1 "micro", somando todos os tipos

## 5. Como executar

Requisitos: Python ≥ 3.10. Não precisa de GPU.

```bash
git clone https://github.com/PedroHenriqueMS/Rede.Neural && cd rna-ner-juridico
python -m venv .venv && source .venv/bin/activate      # opcional
pip install -r requirements.txt
python scripts/baixar_dados.py                          # baixa o LeNER-Br para dados/
```

**Treinar uma configuração** (≈ 1–2 min em CPU):

```bash
python treinar.py                                       # Adam, lr = 0,001 (configuração inicial)
python treinar.py --otimizador sgd --lr 0.01 --momento 0.9
python treinar.py --inicializacao he --agendador cosseno --dropout 0.5
python treinar.py --config-final --teste --nome final   # melhor combinação + avaliação no teste
python treinar.py --help                                # todas as opções
```

**Usar o modelo treinado em um texto novo:**

```bash
python prever.py "O Ministro Luiz Fux, do STF, aplicou o art. 5º da Lei nº 8.078/90."
```

**Reproduzir todos os experimentos** (139 treinamentos; ≈ 1 h 30 com 2 processos em CPU):

```bash
python experimentos/etapas.py --etapa todas --processos 2   # pode interromper e retomar
python experimentos/ativacoes_inicializacao.py              # estatísticas da inicialização
python experimentos/analisar.py                             # tabelas e gráficos
```

## 6. Organização do código

```
rna-ner-juridico/
├── treinar.py                  # treina UMA configuração (linha de comando)
├── prever.py                   # aplica um modelo treinado a um texto novo
├── src/nerjur/
│   ├── dados.py                # leitura do CoNLL, vocabulários, janelas de contexto
│   ├── modelo.py               # o MLP de janela e as estratégias de INICIALIZAÇÃO
│   ├── otimizacao.py           # OTIMIZADORES e AGENDADORES de learning rate
│   ├── treino.py               # laço de treinamento, early stopping, avaliação
│   ├── metricas.py             # F1 por entidade (seqeval)
│   └── config.py               # todos os hiperparâmetros de uma execução
├── experimentos/
│   ├── etapas.py               # desenho experimental (E1–E6) e execução em paralelo
│   ├── ativacoes_inicializacao.py
│   └── analisar.py             # gera tabelas e figuras
├── resultados/
│   ├── execucoes/E1 … E6/      # um JSON por treinamento: configuração + histórico por época
│   ├── resumo_etapas.csv/.md   # média e desvio-padrão por variante
│   ├── final_teste.csv         # avaliação final no teste
│   └── figuras/                # gráficos deste README
└── scripts/baixar_dados.py
```

Sugestão de leitura para quem está começando: `config.py` → `modelo.py` → `otimizacao.py` →
`treino.py`. Cada arquivo começa com um comentário explicando o que ele faz e por quê.

## 7. Os fatores de treinamento, em poucas palavras

**Learning rate (η).** Tamanho do passo na direção contrária ao gradiente. Pequeno demais: o
treino anda devagar e não chega a um bom ponto no orçamento de épocas. Grande demais: os
passos "pulam" o mínimo, a perda oscila ou diverge.

**Momento.** Em vez de andar só na direção do gradiente atual, o SGD com momento acumula uma
"velocidade" v ← μ·v + g e anda θ ← θ − η·v. Isso amortece oscilações e acelera em direções
consistentes. Com μ = 0,9 o passo efetivo fica ~10× maior (η / (1 − μ)), por isso momento e
learning rate interagem. Nesterov avalia o gradiente "à frente", no ponto para onde a
velocidade leva. No Adam, o papel do momento é feito por β1.

**Otimizadores adaptativos.** RMSProp divide o passo de cada parâmetro pela raiz da média
móvel do gradiente ao quadrado: parâmetros com gradientes grandes andam menos, os com
gradientes pequenos andam mais. Adam combina essa ideia com momento (e uma correção de viés
nos primeiros passos). Isso ajuda muito com *embeddings*: palavras raras recebem gradiente
raramente e, no SGD, quase não são atualizadas.

**Inicialização.** Em cada camada y = W·x + b. Se W começa grande, o sinal cresce camada a
camada (explode); se começa pequeno, encolhe (some). Xavier escolhe Var(W) = 2 / (fan_in +
fan_out), pensando em tanh; He escolhe Var(W) = 2 / fan_in, pensando em ReLU. Pesos todos
iguais a zero geram **simetria**: todos os neurônios calculam a mesma coisa e, com ReLU,
nenhum gradiente chega às camadas ocultas.

**Escalonamento (agendamento) do learning rate.** Um lr alto no início anda rápido; um lr
baixo no fim "assenta" os pesos em um bom mínimo. Testamos: constante; degraus (×0,1 em 50% e
75% do treino); cosseno (decai suavemente até ~0); aquecimento de 1 época + cosseno; e redução
à metade quando o F1 no dev estagna por 2 épocas (*ReduceLROnPlateau*).

**Regularização.** Técnicas para reduzir o sobreajuste (a rede decorar o treino):
*dropout* (zera neurônios aleatórios durante o treino), *word dropout* (troca palavras
aleatórias por `<UNK>`, forçando o uso do contexto, sufixo e formato), L2 / *weight decay*
(penaliza pesos grandes; no AdamW a penalidade é "desacoplada" da escala adaptativa) e
*early stopping* (guardamos os pesos da época com melhor F1 no dev — usado em **todas** as
execuções).

## 8. Desenho experimental

Testar todas as combinações exigiria mais de 10 mil treinamentos. Usamos uma **busca gulosa,
um fator por vez**: cada etapa varia um fator, mantendo os outros fixos, e o vencedor segue
para a etapa seguinte.

| Etapa | O que varia | Ponto de partida |
|---|---|---|
| E1 | otimizador × learning rate (4 × 3) | configuração inicial: Adam, lr = 0,001, init. PyTorch, lr constante, sem regularização |
| E2 | momento — (a) SGD didático com lr = 0,01; (b) momento/β1 do vencedor de E1 | vencedor de E1 |
| E3 | inicialização (5 estratégias), no vencedor de E2 e, para comparação, no SGD + momento | vencedor de E2b |
| E4 | agendamento do lr (5 estratégias + 1 variante com lr 3× maior) | vencedor de E3 |
| E5 | regularização (6 ou 7 variantes) | vencedor de E4 |
| E6 | **avaliação no teste**: configuração inicial × melhor combinação, 5 sementes | — |

Cuidados para a comparação ser justa:

- **Mesmo orçamento**: todas as execuções têm 15 épocas, lotes de 512 e a mesma arquitetura.
- **Várias sementes**: cada variante roda com 3 sementes (5 na etapa final). Reportamos média
  e desvio-padrão — diferenças menores que o desvio-padrão não devem ser levadas a sério.
- **Seleção no dev, teste intocado**: a escolha da época e da configuração usa apenas o
  conjunto de desenvolvimento. O teste é usado uma única vez, em E6.
- **Reprodutibilidade**: sementes fixas para pesos, ordem dos lotes e dropout; cada execução
  salva a configuração completa e o histórico por época em JSON.

## 9. Resultados

Todos os números abaixo são **F1 por entidade no conjunto de desenvolvimento**, média ±
desvio-padrão (dp) de 3 sementes, na melhor época de cada execução — exceto na seção 9.6,
que usa o teste. Os dados brutos estão em `resultados/execucoes/` e as tabelas completas em
`resultados/resumo_etapas.csv`.

### 9.1 E1 — Otimizador × learning rate

![E1](resultados/figuras/e1_otimizador_lr.png)

- **O learning rate é o fator mais sensível**: com o mesmo otimizador, mudar o lr em 10×
  move o F1 de 0,20 para 0,42 (SGD) ou de 0,18 para 0,41 (SGD + momento).
- **Cada otimizador tem a sua faixa de lr.** SGD puro só funcionou bem com lr alto (0,1–1);
  RMSProp e Adam, com 0,001–0,01. Comparar otimizadores com um único lr seria injusto.
- **Os adaptativos venceram com folga**: RMSProp (0,536) e Adam (0,525) no melhor lr, contra
  0,446 do melhor SGD. Uma explicação plausível está nos *embeddings*: palavras raras recebem
  gradiente poucas vezes, e a escala adaptativa por parâmetro compensa isso. A diferença
  entre RMSProp e Adam (0,011) é pequena, da ordem do desvio-padrão.

![Curvas E1](resultados/figuras/e1_curvas.png)

As curvas mostram algo importante: **menor perda no treino não significa melhor
generalização**. Os SGDs terminam com perda de treino menor que RMSProp/Adam e, mesmo assim,
têm F1 no dev bem menor.

### 9.2 E2 — Momento

![E2](resultados/figuras/e2_momento.png)

- **(a) SGD com lr = 0,01**: o momento é decisivo. μ = 0 → 0,195; μ = 0,5 → 0,356; μ = 0,9 →
  0,414. Com μ = 0,9 o passo efetivo é ~10× maior (η / (1 − μ)), o que explica boa parte do
  ganho — por isso SGD + momento com lr = 0,01 se parece com SGD puro com lr = 0,1 na E1.
  Nesterov foi equivalente ao momento clássico (0,415 × 0,414) e μ = 0,99 não trouxe ganho.
- **(b) RMSProp, lr = 0,01**: momento piorou. Com μ = 0,9 a rede **colapsou**: a perda parou
  em ~0,70 — exatamente a entropia da distribuição das tags no treino (0,6995), isto é, o
  modelo passou a prever só a frequência das classes ("tudo é O") e o F1 foi 0. Momento alto
  somado a um lr que já era alto deu passos grandes demais. Vencedor: **sem momento**.

### 9.3 E3 — Inicialização

![E3](resultados/figuras/e3_inicializacao.png)

O gráfico da esquerda mede o desvio-padrão da saída de cada camada **antes do treino**
(`experimentos/ativacoes_inicializacao.py`):

- **He** mantém a escala praticamente constante entre as camadas (1,36 → 1,38 → 1,31), como
  previsto para ReLU; **Xavier** encolhe levemente (1,09 → 0,70); a **padrão do PyTorch**
  encolhe mais (0,56 → 0,09).
- **N(0, 1)** explode: o sinal cresce de 20 para 232 e 1.763. A perda na primeira época foi
  ~33 (contra ~0,3 nas demais). Com SGD a rede não se recuperou (F1 = 0); com RMSProp chegou
  só a 0,18.
- **Zeros** é o contraexemplo da simetria: depois da primeira época a perda fica parada em
  0,70 (a mesma do colapso da E2) e o F1 é 0 com os dois otimizadores.

Entre as inicializações "sensatas" as diferenças foram pequenas: com RMSProp, He (0,541),
PyTorch (0,536) e Xavier (0,528) ficam dentro de ~1 dp entre si. **He foi escolhida, mas o
ganho sobre a padrão não é confiável.** Com SGD + momento a ordem se inverteu (PyTorch 0,414 >
Xavier 0,391 > He 0,380): com escalas maiores, o passo efetivo do SGD (que não é adaptativo)
também muda. Isso ilustra que inicialização e otimizador interagem.

### 9.4 E4 — Agendamento do learning rate

![E4](resultados/figuras/e4_agendador.png)

- **Qualquer decaimento do lr ajudou**: todas as estratégias com decaimento (0,553 a 0,561)
  superaram o lr constante (0,541). Reduzir o lr no fim diminui o "ruído" dos passos e deixa o
  modelo assentar.
- As quatro estratégias com decaimento ficaram próximas entre si (diferenças < 1 dp).
  Vencedora: **1 época de aquecimento + cosseno** (0,561 ± 0,012).
- A variante com **lr 3× maior** (0,03) piorou (0,546): o agendador não "conserta" um lr
  grande demais neste caso.

### 9.5 E5 — Regularização

![E5](resultados/figuras/e5_regularizacao.png)

O gráfico da esquerda mostra o **sobreajuste** sem regularização: a perda no treino cai até
~0,01 enquanto a perda no dev **sobe** de 0,22 para 0,97 — o modelo fica cada vez mais
confiante nos seus erros. Com L2 = 1e-4, a perda no dev fica estável em ~0,17.

- **Toda regularização ajudou** em relação a nenhuma (0,561).
- **L2 / weight decay = 1e-4 foi a melhor** (0,611 ± 0,006), com ganho de +0,050 — o maior
  ganho isolado de todo o estudo.
- Dropout 0,3 (0,595) foi melhor que 0,5 (0,573): dropout demais também atrapalha.
  *Word dropout* (0,591) ajudou sozinho, mas não somou ao dropout 0,5 (0,578).
- Curiosidade: sem regularização, a perda no dev sobe muito, mas o F1 no dev quase não cai
  (melhor época 0,561; última época 0,560). A perda mede a **confiança** das previsões e
  pune com força os erros cometidos com certeza; o F1 só olha a tag escolhida. As duas
  métricas contam histórias diferentes, e o *early stopping* (presente em todas as variantes)
  foi escolhido pelo F1.

### 9.6 E6 — Avaliação final no teste

![E6](resultados/figuras/e6_final_teste.png)

| Configuração | F1 dev | **F1 teste** | Precisão teste | Revocação teste |
|---|---:|---:|---:|---:|
| Inicial: Adam, lr = 0,001, init. PyTorch, lr constante, sem regularização | 0,513 ± 0,024 | **0,573 ± 0,009** | 0,506 ± 0,008 | 0,663 ± 0,025 |
| **Final**: RMSProp, lr = 0,01, sem momento, init. He, aquecimento + cosseno, L2 = 1e-4 | 0,612 ± 0,006 | **0,667 ± 0,009** | 0,611 ± 0,008 | 0,735 ± 0,014 |

Média ± dp de 5 sementes (`resultados/final_teste.csv`).

- Ganho de **+0,094** no F1 de teste. Os intervalos das 5 sementes não se sobrepõem
  (inicial: 0,562–0,586; final: 0,655–0,677); teste t de Welch: t = 16,7, p < 0,001.
  Esse teste considera apenas a variação entre sementes de treino, não a incerteza por
  amostragem do conjunto de teste.
- **A melhora foi maior em precisão (+0,105) que em revocação (+0,072)**: a configuração
  final erra menos entidades "inventadas" ou com limites errados.
- **Todos os seis tipos melhoraram**; os maiores ganhos foram em PESSOA (0,607 → 0,774),
  ORGANIZACAO (0,613 → 0,707) e LEGISLACAO (0,523 → 0,611). LOCAL continua o tipo mais difícil
  (0,359), com apenas 47 ocorrências no teste.
- O F1 no teste foi maior que no dev nas duas configurações; dev e teste vêm de documentos
  diferentes e não têm exatamente a mesma dificuldade. O que importa é a comparação dentro
  do mesmo conjunto.
- Para referência, o LSTM-CRF do artigo original obtém 0,866 no teste. A distância é
  esperada: nosso modelo classifica cada palavra isoladamente, sem modelar a sequência de
  tags e sem *embeddings* pré-treinados.

### Tabelas completas por etapa

<details><summary>Clique para expandir</summary>


**E1**

| Variante | Otimizador | lr | Momento | Inicialização | Agendador | Regularização | F1 dev (média ± dp) |
|---|---|---:|---:|---|---|---|---:|
| rmsprop_lr0.01 | rmsprop | 0.01 | 0 | pytorch | constante | — | 0.5363 ± 0.0059 |
| adam_lr0.01 | adam | 0.01 | 0.9 | pytorch | constante | — | 0.5252 ± 0.0087 |
| rmsprop_lr0.001 | rmsprop | 0.001 | 0 | pytorch | constante | — | 0.5239 ± 0.0123 |
| adam_lr0.001 | adam | 0.001 | 0.9 | pytorch | constante | — | 0.5177 ± 0.0323 |
| rmsprop_lr0.0001 | rmsprop | 0.0001 | 0 | pytorch | constante | — | 0.4602 ± 0.0279 |
| adam_lr0.0001 | adam | 0.0001 | 0.9 | pytorch | constante | — | 0.4569 ± 0.0309 |
| sgd_lr1 | sgd | 1 | 0 | pytorch | constante | — | 0.4459 ± 0.0174 |
| sgdm_lr0.1 | sgd | 0.1 | 0.9 | pytorch | constante | — | 0.4382 ± 0.0109 |
| sgd_lr0.1 | sgd | 0.1 | 0 | pytorch | constante | — | 0.4165 ± 0.0174 |
| sgdm_lr0.01 | sgd | 0.01 | 0.9 | pytorch | constante | — | 0.4144 ± 0.0207 |
| sgd_lr0.01 | sgd | 0.01 | 0 | pytorch | constante | — | 0.1954 ± 0.0234 |
| sgdm_lr0.001 | sgd | 0.001 | 0.9 | pytorch | constante | — | 0.1753 ± 0.0286 |

**E2**

| Variante | Otimizador | lr | Momento | Inicialização | Agendador | Regularização | F1 dev (média ± dp) |
|---|---|---:|---:|---|---|---|---:|
| b_rmsprop_mom0 | rmsprop | 0.01 | 0 | pytorch | constante | — | 0.5363 ± 0.0059 |
| b_rmsprop_mom0.5 | rmsprop | 0.01 | 0.5 | pytorch | constante | — | 0.5276 ± 0.0015 |
| a_sgd_mom0.9_nesterov | sgd (Nesterov) | 0.01 | 0.9 | pytorch | constante | — | 0.4150 ± 0.0236 |
| a_sgd_mom0.9 | sgd | 0.01 | 0.9 | pytorch | constante | — | 0.4144 ± 0.0207 |
| a_sgd_mom0.99 | sgd | 0.01 | 0.99 | pytorch | constante | — | 0.4102 ± 0.0247 |
| a_sgd_mom0.5 | sgd | 0.01 | 0.5 | pytorch | constante | — | 0.3563 ± 0.0101 |
| a_sgd_mom0 | sgd | 0.01 | 0 | pytorch | constante | — | 0.1954 ± 0.0234 |
| b_rmsprop_mom0.9 | rmsprop | 0.01 | 0.9 | pytorch | constante | — | 0.0000 ± 0.0000 |

**E3**

| Variante | Otimizador | lr | Momento | Inicialização | Agendador | Regularização | F1 dev (média ± dp) |
|---|---|---:|---:|---|---|---|---:|
| vencedor_he | rmsprop | 0.01 | 0 | he | constante | — | 0.5408 ± 0.0116 |
| vencedor_pytorch | rmsprop | 0.01 | 0 | pytorch | constante | — | 0.5363 ± 0.0059 |
| vencedor_xavier | rmsprop | 0.01 | 0 | xavier | constante | — | 0.5278 ± 0.0111 |
| sgdm_pytorch | sgd | 0.01 | 0.9 | pytorch | constante | — | 0.4144 ± 0.0207 |
| sgdm_xavier | sgd | 0.01 | 0.9 | xavier | constante | — | 0.3913 ± 0.0126 |
| sgdm_he | sgd | 0.01 | 0.9 | he | constante | — | 0.3802 ± 0.0069 |
| vencedor_normal1 | rmsprop | 0.01 | 0 | normal1 | constante | — | 0.1800 ± 0.0031 |
| sgdm_normal1 | sgd | 0.01 | 0.9 | normal1 | constante | — | 0.0000 ± 0.0000 |
| sgdm_zeros | sgd | 0.01 | 0.9 | zeros | constante | — | 0.0000 ± 0.0000 |
| vencedor_zeros | rmsprop | 0.01 | 0 | zeros | constante | — | 0.0000 ± 0.0000 |

**E4**

| Variante | Otimizador | lr | Momento | Inicialização | Agendador | Regularização | F1 dev (média ± dp) |
|---|---|---:|---:|---|---|---|---:|
| aquec_cosseno | rmsprop | 0.01 | 0 | he | aquec_cosseno | — | 0.5610 ± 0.0119 |
| degraus | rmsprop | 0.01 | 0 | he | degraus | — | 0.5564 ± 0.0201 |
| cosseno | rmsprop | 0.01 | 0 | he | cosseno | — | 0.5547 ± 0.0092 |
| plato | rmsprop | 0.01 | 0 | he | plato | — | 0.5533 ± 0.0071 |
| aquec_cosseno_lr3x | rmsprop | 0.03 | 0 | he | aquec_cosseno | — | 0.5458 ± 0.0121 |
| constante | rmsprop | 0.01 | 0 | he | constante | — | 0.5408 ± 0.0116 |

**E5**

| Variante | Otimizador | lr | Momento | Inicialização | Agendador | Regularização | F1 dev (média ± dp) |
|---|---|---:|---:|---|---|---|---:|
| l2_1e-4 | rmsprop | 0.01 | 0 | he | aquec_cosseno | wd 0.0001 | 0.6114 ± 0.0063 |
| dropout0.3 | rmsprop | 0.01 | 0 | he | aquec_cosseno | dropout 0.3 | 0.5954 ± 0.0112 |
| dropout_palavra0.1 | rmsprop | 0.01 | 0 | he | aquec_cosseno | word dropout 0.1 | 0.5911 ± 0.0064 |
| dropout0.5+palavra0.1 | rmsprop | 0.01 | 0 | he | aquec_cosseno | dropout 0.5, word dropout 0.1 | 0.5784 ± 0.0057 |
| dropout0.5 | rmsprop | 0.01 | 0 | he | aquec_cosseno | dropout 0.5 | 0.5729 ± 0.0051 |
| nenhuma | rmsprop | 0.01 | 0 | he | aquec_cosseno | — | 0.5610 ± 0.0119 |

</details>

## 10. Conclusões e limitações

**Qual foi a melhor combinação?** RMSProp com lr = 0,01, sem momento, inicialização de He,
1 época de aquecimento seguida de decaimento por cosseno, e regularização L2 (weight decay)
= 1e-4, com seleção da melhor época no dev. Ela obteve F1 = 0,667 ± 0,009 no teste, contra
0,573 ± 0,009 da configuração inicial.

**O que aprendemos sobre cada fator, neste problema:**

1. **Learning rate e otimizador** foram os fatores mais sensíveis — um lr errado derruba o F1
   pela metade — e precisam ser escolhidos **juntos**.
2. **Momento** é quase obrigatório no SGD com lr pequeno, mas pode **desestabilizar** um
   otimizador adaptativo que já usa lr alto.
3. **Inicialização**: as escolhas ruins (zeros, N(0, 1)) são catastróficas; entre as escolhas
   sensatas (PyTorch, Xavier, He), as diferenças foram pequenas.
4. **Agendamento**: decair o lr ajudou de forma consistente; a forma exata do decaimento
   importou pouco.
5. **Regularização** trouxe o maior ganho isolado, porque o modelo sobreajusta muito.

**Limitações** (e o que faríamos a seguir):

- A busca gulosa (um fator por vez) não testa interações. Exemplos que apareceram: o melhor
  lr provavelmente muda com regularização e agendamento; L2 combinado com dropout 0,3 não foi
  testado.
- Três sementes por variante só permitem detectar diferenças relativamente grandes;
  diferenças menores que ~1 dp (como He × PyTorch) não são conclusivas.
- A escolha em cada etapa usou o mesmo conjunto de dev muitas vezes, o que torna o F1 no dev
  da configuração final otimista. O teste, usado uma única vez, dá a estimativa honesta.
- O modelo classifica cada palavra de forma independente e pode gerar sequências BIO
  inválidas (um `I-` sem `B-`). Uma camada CRF ou um modelo sequencial (BiLSTM, Transformer)
  resolveria isso; *embeddings* pré-treinados em textos jurídicos também ajudariam.
- Resultados obtidos em um único conjunto de dados; outra tarefa pode favorecer outras escolhas.

**Nota sobre a execução.** Durante a E5 as execuções com weight decay ficaram muito lentas
por causa de números subnormais (valores < 1e-38) em CPU. A execução foi interrompida,
`torch.set_flush_denormal(True)` foi adicionado (`src/nerjur/treino.py`) e a etapa foi
retomada; as execuções já concluídas foram mantidas. A mudança não alterou os resultados: as
verificações abaixo, feitas com a correção ativa, reproduziram exatamente valores obtidos
antes dela. Os registros de execução estão em `resultados/logs/`.

**Reprodutibilidade.** Cada execução é determinística para uma semente fixa: as três
primeiras sementes da configuração inicial em E6 reproduziram exatamente os valores de E1,
e `python treinar.py --config-final --teste` reproduz a semente 0 da configuração final
(F1 teste = 0,6665).

## 11. Referências

- Collobert, R. et al. Natural Language Processing (Almost) from Scratch. *JMLR*, 12, 2011.
- Glorot, X.; Bengio, Y. Understanding the difficulty of training deep feedforward neural
  networks. *AISTATS*, 2010.
- He, K. et al. Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet
  Classification. *ICCV*, 2015.
- Hinton, G. Neural Networks for Machine Learning, Lecture 6e (RMSProp). Coursera, 2012.
- Kingma, D. P.; Ba, J. Adam: A Method for Stochastic Optimization. *ICLR*, 2015.
- Loshchilov, I.; Hutter, F. SGDR: Stochastic Gradient Descent with Warm Restarts. *ICLR*, 2017.
- Loshchilov, I.; Hutter, F. Decoupled Weight Decay Regularization. *ICLR*, 2019.
- Luz de Araujo, P. H. et al. LeNER-Br: a Dataset for Named Entity Recognition in Brazilian
  Legal Text. *PROPOR*, LNCS, Springer, 2018. doi:10.1007/978-3-319-99722-3_32.
- Nakayama, H. seqeval: A Python framework for sequence labeling evaluation. 2018.
  https://github.com/chakki-works/seqeval
- Srivastava, N. et al. Dropout: A Simple Way to Prevent Neural Networks from Overfitting.
  *JMLR*, 15, 2014.
- Sutskever, I. et al. On the importance of initialization and momentum in deep learning.
  *ICML*, 2013.

---

*Declaração de uso de IA:* o código, os experimentos e o texto deste repositório foram
produzidos com auxílio do assistente Claude (Anthropic), sob orientação e revisão do autor.


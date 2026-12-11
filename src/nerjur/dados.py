"""
dados.py — Leitura do LeNER-Br e transformação de texto em tensores.

O LeNER-Br vem no formato CoNLL: uma palavra por linha, seguida da sua
etiqueta (tag), e uma linha em branco separando as sentenças:

    EMENTA        O
    ARGUIDA       O
    PELO          O
    MINISTÉRIO    B-ORGANIZACAO
    PÚBLICO       I-ORGANIZACAO

As tags seguem o esquema BIO:
    B-X  -> primeira palavra (Begin) de uma entidade do tipo X
    I-X  -> palavra dentro (Inside) de uma entidade do tipo X
    O    -> palavra fora (Outside) de qualquer entidade

Ideia central do modelo (janela de contexto)
--------------------------------------------
Uma rede MLP não sabe ler sequências de tamanho variável. Por isso, para
classificar a palavra na posição i, mostramos à rede uma JANELA fixa de
palavras ao redor dela: [i-2, i-1, i, i+1, i+2]. Cada palavra da janela é
descrita por três atributos simples:

    1. a própria palavra (em minúsculas, dígitos trocados por "0");
    2. o sufixo de 3 letras (ajuda com palavras raras: "-ção", "-nte"...);
    3. o "formato" da palavra (maiúsculas, minúsculas, número...).

Cada atributo vira um índice inteiro; a rede aprende um vetor (embedding)
para cada índice. Assim, um token vira 3 x 5 = 15 números inteiros.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch

# Símbolos especiais dos vocabulários
PAD = "<PAD>"  # preenchimento: posições da janela fora da sentença
UNK = "<UNK>"  # palavra desconhecida (não vista no treino ou muito rara)

# Classes de formato da palavra. A posição na lista é o índice usado.
FORMATOS = ["<PAD>", "minuscula", "MAIUSCULA", "Titulo", "numero", "tem_digito", "pontuacao", "outro"]

URL_LENER = "https://raw.githubusercontent.com/peluz/lener-br/master/leNER-Br/{split}/{split}.conll"


# ---------------------------------------------------------------------------
# 1. Leitura dos arquivos CoNLL
# ---------------------------------------------------------------------------
def ler_conll(caminho: str | Path) -> list[tuple[list[str], list[str]]]:
    """Lê um arquivo CoNLL e devolve uma lista de sentenças.

    Cada sentença é um par (palavras, tags), ambos listas de strings com o
    mesmo tamanho.
    """
    sentencas, palavras, tags = [], [], []
    with open(caminho, encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if not linha:  # linha em branco = fim de sentença
                if palavras:
                    sentencas.append((palavras, tags))
                    palavras, tags = [], []
                continue
            partes = linha.split()
            palavras.append(partes[0])
            tags.append(partes[-1])
    if palavras:  # última sentença sem linha em branco no final
        sentencas.append((palavras, tags))
    return sentencas


# ---------------------------------------------------------------------------
# 2. Funções que extraem os atributos de uma palavra
# ---------------------------------------------------------------------------
def normalizar(palavra: str) -> str:
    """Minúsculas + todos os dígitos viram 0 ("Art. 157" -> "art.", "000")."""
    return re.sub(r"\d", "0", palavra.lower())


def sufixo(palavra: str, n: int = 3) -> str:
    """Últimas n letras da palavra normalizada."""
    p = normalizar(palavra)
    return p[-n:] if len(p) >= n else p


def formato(palavra: str) -> str:
    """Classifica o 'desenho' da palavra; é um sinal forte para NER.

    Nomes próprios costumam começar com maiúscula ("Titulo"); leis e
    processos trazem números; ementas aparecem em CAIXA ALTA.
    """
    if re.fullmatch(r"\d+([.,/-]\d+)*", palavra):
        return "numero"
    if any(c.isdigit() for c in palavra):
        return "tem_digito"
    if all(not c.isalnum() for c in palavra):
        return "pontuacao"
    if palavra.isupper():
        return "MAIUSCULA"
    if palavra[0].isupper():
        return "Titulo"
    if palavra.islower():
        return "minuscula"
    return "outro"


# ---------------------------------------------------------------------------
# 3. Vocabulários (string <-> índice inteiro)
# ---------------------------------------------------------------------------
class Vocabulario:
    """Mapeia strings para índices inteiros. Índice 0 = PAD, 1 = UNK."""

    def __init__(self, itens: list[str], especiais: tuple[str, ...] = (PAD, UNK)):
        self.itos = list(especiais) + [x for x in itens if x not in especiais]
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def indice(self, s: str) -> int:
        return self.stoi.get(s, self.stoi.get(UNK, 0))

    @classmethod
    def de_contagem(cls, contagem: Counter, freq_min: int) -> "Vocabulario":
        """Mantém apenas itens com frequência >= freq_min no treino.

        Palavras que aparecem só uma vez viram UNK. Isso força a rede a
        aprender um bom vetor para "palavra desconhecida", que será usado
        no teste para palavras nunca vistas.
        """
        itens = sorted(s for s, c in contagem.items() if c >= freq_min)
        return cls(itens)


@dataclass
class Vocabularios:
    palavras: Vocabulario
    sufixos: Vocabulario
    formatos: Vocabulario
    tags: Vocabulario  # sem PAD/UNK


def construir_vocabularios(treino, freq_min: int = 2) -> Vocabularios:
    """Constrói os vocabulários usando SOMENTE o conjunto de treino.

    Usar dev/teste aqui seria vazamento de informação (data leakage).
    """
    cont_pal, cont_suf, todas_tags = Counter(), Counter(), set()
    for palavras, tags in treino:
        for p, t in zip(palavras, tags):
            cont_pal[normalizar(p)] += 1
            cont_suf[sufixo(p)] += 1
            todas_tags.add(t)
    # Ordem fixa das tags: "O" primeiro, depois B-/I- por tipo de entidade.
    tags = ["O"] + sorted(todas_tags - {"O"}, key=lambda t: (t[2:], t[0]))
    return Vocabularios(
        palavras=Vocabulario.de_contagem(cont_pal, freq_min),
        sufixos=Vocabulario.de_contagem(cont_suf, freq_min),
        formatos=Vocabulario(FORMATOS[1:], especiais=(PAD,)),
        tags=Vocabulario(tags, especiais=()),
    )


# ---------------------------------------------------------------------------
# 4. Construção das janelas (o que a rede realmente vê)
# ---------------------------------------------------------------------------
@dataclass
class ConjuntoTensores:
    """Todos os tokens de um conjunto (treino, dev ou teste) já em tensores.

    X: LongTensor [N, 3, J] — para cada um dos N tokens, os índices de
       (palavra, sufixo, formato) de cada uma das J posições da janela.
    y: LongTensor [N]       — índice da tag correta de cada token.
    tamanhos: tamanho de cada sentença (para remontar as sentenças na
       hora de calcular o F1 por entidade).
    """

    X: torch.Tensor
    y: torch.Tensor
    tamanhos: list[int]

    def __len__(self) -> int:
        return self.y.shape[0]


def vetorizar(sentencas, vocab: Vocabularios, raio: int = 2) -> ConjuntoTensores:
    """Converte sentenças em janelas de tamanho 2*raio+1 centradas em cada token."""
    J = 2 * raio + 1
    linhas, alvos, tamanhos = [], [], []
    for palavras, tags in sentencas:
        # Índices de cada atributo, com 'raio' posições de PAD em cada ponta.
        pad = [0] * raio
        ip = pad + [vocab.palavras.indice(normalizar(p)) for p in palavras] + pad
        isf = pad + [vocab.sufixos.indice(sufixo(p)) for p in palavras] + pad
        ifo = pad + [vocab.formatos.indice(formato(p)) for p in palavras] + pad
        for i in range(len(palavras)):
            linhas.append([ip[i:i + J], isf[i:i + J], ifo[i:i + J]])
        alvos.extend(vocab.tags.indice(t) for t in tags)
        tamanhos.append(len(palavras))
    return ConjuntoTensores(
        X=torch.tensor(linhas, dtype=torch.long),
        y=torch.tensor(alvos, dtype=torch.long),
        tamanhos=tamanhos,
    )


def carregar_lener(pasta: str | Path = "dados", raio: int = 2, freq_min: int = 2):
    """Lê treino/dev/teste, constrói vocabulários e devolve tudo vetorizado.

    Retorna (vocab, {"train": ..., "dev": ..., "test": ...}, sentencas_brutas).
    """
    pasta = Path(pasta)
    brutas = {s: ler_conll(pasta / f"{s}.conll") for s in ("train", "dev", "test")}
    vocab = construir_vocabularios(brutas["train"], freq_min=freq_min)
    conjuntos = {s: vetorizar(brutas[s], vocab, raio) for s in brutas}
    return vocab, conjuntos, brutas

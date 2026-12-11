"""
modelo.py — A rede neural: um Perceptron Multicamadas (MLP) de janela.

Arquitetura (inspirada em Collobert et al., 2011, "NLP (almost) from scratch"):

    janela de 5 tokens, cada um com (palavra, sufixo, formato)
            |
    [Embeddings]  palavra->64d, sufixo->16d, formato->8d   => 5 x 88 = 440 números
            |
    concatenação -> Dropout (opcional)
            |
    Linear(440 -> 256) -> ReLU -> Dropout
            |
    Linear(256 -> 128) -> ReLU -> Dropout
            |
    Linear(128 -> 13)  -> logits (uma pontuação para cada tag BIO)

A saída é uma distribuição sobre as 13 tags (via softmax dentro da
CrossEntropyLoss). Cada token é classificado de forma independente.

Este arquivo também concentra as ESTRATÉGIAS DE INICIALIZAÇÃO, um dos
fatores estudados no trabalho.
"""

from __future__ import annotations

import torch
from torch import nn


class MLPJanela(nn.Module):
    def __init__(
        self,
        n_palavras: int,
        n_sufixos: int,
        n_formatos: int,
        n_tags: int,
        tamanho_janela: int = 5,
        dim_palavra: int = 64,
        dim_sufixo: int = 16,
        dim_formato: int = 8,
        ocultas: tuple[int, ...] = (256, 128),
        dropout: float = 0.0,
        dropout_palavra: float = 0.0,
    ):
        super().__init__()
        # padding_idx=0: o vetor do <PAD> fica fixo em zero e não é treinado.
        self.emb_palavra = nn.Embedding(n_palavras, dim_palavra, padding_idx=0)
        self.emb_sufixo = nn.Embedding(n_sufixos, dim_sufixo, padding_idx=0)
        self.emb_formato = nn.Embedding(n_formatos, dim_formato, padding_idx=0)
        self.dropout_palavra = dropout_palavra

        entrada = tamanho_janela * (dim_palavra + dim_sufixo + dim_formato)
        camadas: list[nn.Module] = [nn.Dropout(dropout)]
        for h in ocultas:
            camadas += [nn.Linear(entrada, h), nn.ReLU(), nn.Dropout(dropout)]
            entrada = h
        camadas.append(nn.Linear(entrada, n_tags))
        self.mlp = nn.Sequential(*camadas)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """X: [B, 3, J] (índices) -> logits [B, n_tags]."""
        palavras, sufixos, formatos = X[:, 0], X[:, 1], X[:, 2]

        # Regularização "word dropout": durante o TREINO, troca palavras
        # aleatórias por <UNK> (índice 1). A rede aprende a não depender
        # demais da identidade exata de cada palavra e a usar o contexto,
        # o sufixo e o formato — exatamente o que precisará no teste para
        # palavras nunca vistas.
        if self.training and self.dropout_palavra > 0:
            sorteio = torch.rand(palavras.shape, device=palavras.device)
            trocar = (sorteio < self.dropout_palavra) & (palavras > 1)
            palavras = palavras.masked_fill(trocar, 1)

        e = torch.cat(
            [self.emb_palavra(palavras), self.emb_sufixo(sufixos), self.emb_formato(formatos)],
            dim=-1,
        )  # [B, J, 88]
        return self.mlp(e.flatten(1))  # [B, J*88] -> [B, n_tags]

    def camadas_lineares(self) -> list[nn.Linear]:
        return [m for m in self.mlp if isinstance(m, nn.Linear)]


# ---------------------------------------------------------------------------
# Estratégias de inicialização das camadas lineares
# ---------------------------------------------------------------------------
# Por que a inicialização importa? Em cada camada, a saída é y = W x + b.
# Se os pesos W forem grandes demais, a variância dos sinais cresce camada
# após camada (ativações e gradientes "explodem"); se forem pequenos demais,
# os sinais encolhem até sumir ("desvanecem"). As inicializações de Xavier
# e de He escolhem a variância de W para manter a escala do sinal estável:
#
#   Xavier/Glorot (2010):  Var(W) = 2 / (fan_in + fan_out)  -> pensada p/ tanh
#   He/Kaiming   (2015):   Var(W) = 2 / fan_in              -> pensada p/ ReLU
#
# fan_in = nº de entradas do neurônio; fan_out = nº de saídas.
INICIALIZACOES = ("pytorch", "xavier", "he", "normal1", "zeros")


def inicializar(modelo: MLPJanela, metodo: str) -> None:
    """Aplica a inicialização escolhida às camadas Linear (os embeddings
    mantêm o padrão do PyTorch, N(0, 1), em todos os experimentos)."""
    if metodo not in INICIALIZACOES:
        raise ValueError(f"inicialização desconhecida: {metodo}")
    for camada in modelo.camadas_lineares():
        if metodo == "pytorch":
            # Padrão do nn.Linear: Kaiming *uniforme* com a=sqrt(5), que
            # equivale a U(-1/sqrt(fan_in), 1/sqrt(fan_in)). Já vem aplicado
            # na construção; reaplicamos para deixar explícito.
            camada.reset_parameters()
            continue
        if metodo == "xavier":
            nn.init.xavier_uniform_(camada.weight)
        elif metodo == "he":
            nn.init.kaiming_normal_(camada.weight, nonlinearity="relu")
        elif metodo == "normal1":
            # Inicialização "ingênua": pesos ~ N(0, 1), sem levar em conta
            # fan_in. Com 440 entradas, cada neurônio soma 440 termos e a
            # saída fica ~sqrt(440) ≈ 21 vezes maior que a entrada.
            nn.init.normal_(camada.weight, mean=0.0, std=1.0)
        elif metodo == "zeros":
            # Todos os pesos iguais a zero: todos os neurônios de uma camada
            # calculam a mesma coisa e recebem o mesmo gradiente (problema
            # da SIMETRIA). Com ReLU, os gradientes das camadas ocultas são
            # zero e elas nunca aprendem. Incluída como contraexemplo.
            nn.init.zeros_(camada.weight)
        nn.init.zeros_(camada.bias)


@torch.no_grad()
def estatisticas_ativacoes(modelo: MLPJanela, X: torch.Tensor) -> list[float]:
    """Desvio-padrão da saída de cada camada Linear para um lote X.

    Usado para visualizar, ANTES do treino, se o sinal explode ou some ao
    atravessar a rede com cada inicialização.
    """
    modelo.eval()
    stds = []
    palavras, sufixos, formatos = X[:, 0], X[:, 1], X[:, 2]
    h = torch.cat(
        [modelo.emb_palavra(palavras), modelo.emb_sufixo(sufixos), modelo.emb_formato(formatos)], dim=-1
    ).flatten(1)
    for m in modelo.mlp:
        h = m(h)
        if isinstance(m, nn.Linear):
            stds.append(float(h.std()))
    return stds


def contar_parametros(modelo: nn.Module) -> int:
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


__all__ = ["MLPJanela", "inicializar", "INICIALIZACOES", "estatisticas_ativacoes", "contar_parametros"]

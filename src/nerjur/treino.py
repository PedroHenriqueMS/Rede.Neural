"""
treino.py — O laço de treinamento e a avaliação.

Fluxo de uma execução (função `treinar`):

  1. fixa as sementes aleatórias (reprodutibilidade);
  2. cria o modelo e aplica a inicialização escolhida;
  3. cria o otimizador e o agendador de learning rate;
  4. para cada época:
       a. embaralha os tokens de treino e percorre-os em lotes (mini-batches);
       b. para cada lote: forward -> perda -> backward -> passo do otimizador;
       c. avalia no conjunto de DESENVOLVIMENTO (dev) e registra o F1;
       d. guarda uma cópia dos pesos se o F1 no dev for o melhor até agora;
  5. devolve o histórico e os pesos da melhor época ("early stopping" por
     seleção do melhor checkpoint).

O conjunto de TESTE nunca é usado aqui para escolher nada. Ele só é usado
uma vez, no fim, para a configuração final (ver experimentos/).
"""

from __future__ import annotations

import copy
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import Config
from .dados import ConjuntoTensores, carregar_lener
from .metricas import avaliar_entidades, relatorio_por_tipo, remontar_sentencas
from .modelo import MLPJanela, contar_parametros, inicializar
from .otimizacao import Agendador, criar_otimizador


def fixar_sementes(semente: int) -> None:
    # Arredonda para zero números "subnormais" (< 1e-38). Com weight decay, pesos
    # de palavras raras encolhem até esses valores e a CPU fica muito mais lenta
    # para operar com eles; o efeito numérico é desprezível.
    torch.set_flush_denormal(True)
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)


_CACHE: dict = {}


def dados_em_cache(pasta: str = "dados", raio: int = 2):
    """Carrega o LeNER-Br uma única vez por processo (e em disco, em .pt)."""
    chave = (str(pasta), raio)
    if chave not in _CACHE:
        arq = Path(pasta) / f"cache_raio{raio}.pt"
        if arq.exists():
            _CACHE[chave] = torch.load(arq, weights_only=False)
        else:
            _CACHE[chave] = carregar_lener(pasta, raio=raio)
            torch.save(_CACHE[chave], arq)
    return _CACHE[chave]


def construir_modelo(vocab, cfg: Config) -> MLPJanela:
    return MLPJanela(
        n_palavras=len(vocab.palavras),
        n_sufixos=len(vocab.sufixos),
        n_formatos=len(vocab.formatos),
        n_tags=len(vocab.tags),
        tamanho_janela=2 * cfg.raio_janela + 1,
        ocultas=tuple(cfg.ocultas),
        dropout=cfg.dropout,
        dropout_palavra=cfg.dropout_palavra,
    )


@torch.no_grad()
def prever(modelo: nn.Module, conj: ConjuntoTensores, lote: int = 4096):
    """Devolve (perda média, lista de índices previstos) para um conjunto."""
    modelo.eval()
    perda_total, previsoes = 0.0, []
    criterio = nn.CrossEntropyLoss(reduction="sum")
    for i in range(0, len(conj), lote):
        logits = modelo(conj.X[i:i + lote])
        perda_total += float(criterio(logits, conj.y[i:i + lote]))
        previsoes.append(logits.argmax(-1))
    return perda_total / len(conj), torch.cat(previsoes).tolist()


def avaliar(modelo, conj: ConjuntoTensores, vocab, relatorio: bool = False) -> dict:
    perda, pred = prever(modelo, conj)
    y_pred = remontar_sentencas(pred, conj.tamanhos, vocab.tags.itos)
    y_true = remontar_sentencas(conj.y.tolist(), conj.tamanhos, vocab.tags.itos)
    res = {"perda": perda, **avaliar_entidades(y_true, y_pred),
           "acuracia_token": float((torch.tensor(pred) == conj.y).float().mean())}
    if relatorio:
        res["por_tipo"] = relatorio_por_tipo(y_true, y_pred)
    return res


def norma_gradiente(modelo: nn.Module) -> float:
    total = 0.0
    for p in modelo.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return math.sqrt(total)


def treinar(cfg: Config, pasta_dados: str = "dados", avaliar_teste: bool = False,
            verbose: bool = True) -> tuple[dict, MLPJanela]:
    """Treina uma configuração e devolve (resultado, modelo na melhor época)."""
    vocab, conjuntos, _ = dados_em_cache(pasta_dados, cfg.raio_janela)
    treino, dev = conjuntos["train"], conjuntos["dev"]

    fixar_sementes(cfg.semente)
    modelo = construir_modelo(vocab, cfg)
    inicializar(modelo, cfg.inicializacao)

    otimizador = criar_otimizador(modelo.parameters(), cfg)
    passos_por_epoca = math.ceil(len(treino) / cfg.tamanho_lote)
    agendador = Agendador(otimizador, cfg, passos_por_epoca)
    criterio = nn.CrossEntropyLoss()
    gerador = torch.Generator().manual_seed(cfg.semente)  # ordem dos lotes reprodutível

    historico, melhor_f1, melhor_estado, melhor_epoca = [], -1.0, None, 0
    divergiu = False
    inicio = time.time()

    for epoca in range(1, cfg.epocas + 1):
        modelo.train()
        t0 = time.time()
        ordem = torch.randperm(len(treino), generator=gerador)
        soma_perda, soma_norma, n_lotes = 0.0, 0.0, 0
        lr_epoca = otimizador.param_groups[0]["lr"]

        for i in range(0, len(treino), cfg.tamanho_lote):
            idx = ordem[i:i + cfg.tamanho_lote]
            logits = modelo(treino.X[idx])            # 1. forward
            perda = criterio(logits, treino.y[idx])   # 2. perda (entropia cruzada)
            otimizador.zero_grad()
            perda.backward()                          # 3. backpropagation
            soma_norma += norma_gradiente(modelo)
            otimizador.step()                         # 4. atualização dos pesos
            agendador.passo_lote()                    # 5. ajusta o lr (se por lote)
            soma_perda += perda.item()
            n_lotes += 1
            if not math.isfinite(perda.item()):
                divergiu = True
                break

        if divergiu:
            historico.append({"epoca": epoca, "perda_treino": float("nan"), "f1_dev": 0.0,
                              "lr": lr_epoca, "divergiu": True})
            if verbose:
                print(f"época {epoca:2d} | perda = NaN/inf -> treino DIVERGIU, interrompido")
            break

        m_dev = avaliar(modelo, dev, vocab)
        agendador.passo_epoca(m_dev["f1"])
        registro = {
            "epoca": epoca,
            "perda_treino": soma_perda / n_lotes,
            "perda_dev": m_dev["perda"],
            "f1_dev": m_dev["f1"],
            "precisao_dev": m_dev["precisao"],
            "revocacao_dev": m_dev["revocacao"],
            "lr": lr_epoca,
            "norma_grad": soma_norma / n_lotes,
            "segundos": time.time() - t0,
        }
        historico.append(registro)
        if m_dev["f1"] > melhor_f1:
            melhor_f1, melhor_epoca = m_dev["f1"], epoca
            melhor_estado = copy.deepcopy(modelo.state_dict())
        if verbose:
            print(f"época {epoca:2d} | lr {lr_epoca:.2e} | perda treino {registro['perda_treino']:.4f} "
                  f"| perda dev {m_dev['perda']:.4f} | F1 dev {m_dev['f1']:.4f}"
                  f"{'  *melhor' if melhor_epoca == epoca else ''}")

    if melhor_estado is not None:
        modelo.load_state_dict(melhor_estado)

    resultado = {
        "config": cfg.para_dict(),
        "parametros": contar_parametros(modelo),
        "historico": historico,
        "melhor_epoca": melhor_epoca,
        "f1_dev": max(melhor_f1, 0.0),
        "f1_dev_ultima": historico[-1]["f1_dev"] if historico else 0.0,
        "divergiu": divergiu,
        "segundos_total": time.time() - inicio,
    }
    if avaliar_teste:
        resultado["teste"] = avaliar(modelo, conjuntos["test"], vocab, relatorio=True)
    return resultado, modelo

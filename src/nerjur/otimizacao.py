"""
otimizacao.py — Otimizadores e agendadores (schedulers) de learning rate.

Resumo das regras de atualização (θ = parâmetros, g = gradiente, η = lr):

  SGD .............. θ ← θ − η·g
  SGD + momento .... v ← μ·v + g ;  θ ← θ − η·v
                     (v acumula a "velocidade": suaviza oscilações e acelera
                      em direções consistentes. Com μ=0,9 o passo efetivo é
                      ~10x maior: η/(1−μ).)
  Nesterov ......... igual ao momento, mas o gradiente é avaliado "à frente",
                     no ponto para onde a velocidade está levando.
  RMSProp .......... s ← α·s + (1−α)·g² ;  θ ← θ − η·g/√(s+ε)
                     (divide o passo pela média móvel do gradiente ao
                      quadrado: cada parâmetro ganha sua própria escala)
  Adam ............. m ← β1·m + (1−β1)·g        (momento: média de g)
                     s ← β2·s + (1−β2)·g²       (como o RMSProp)
                     θ ← θ − η·m̂/√(ŝ+ε)        (m̂, ŝ com correção de viés)
                     Adam ≈ RMSProp + momento. Aqui β1 faz o papel do momento.
  AdamW ............ Adam com weight decay "desacoplado" (Loshchilov & Hutter):
                     θ ← θ − η·λ·θ aplicado fora da divisão adaptativa.
"""

from __future__ import annotations

import math

import torch

from .config import Config


def criar_otimizador(params, cfg: Config) -> torch.optim.Optimizer:
    mom = cfg.momento_efetivo()
    if cfg.otimizador == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=mom, nesterov=cfg.nesterov,
                               weight_decay=cfg.weight_decay)
    if cfg.otimizador == "rmsprop":
        return torch.optim.RMSprop(params, lr=cfg.lr, alpha=0.99, momentum=mom,
                                   weight_decay=cfg.weight_decay)
    if cfg.otimizador == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, betas=(mom, 0.999), weight_decay=cfg.weight_decay)
    if cfg.otimizador == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, betas=(mom, 0.999), weight_decay=cfg.weight_decay)
    raise ValueError(f"otimizador desconhecido: {cfg.otimizador}")


class Agendador:
    """Envolve os agendadores do PyTorch com uma interface única.

    - passo_lote():  chamado após CADA atualização de pesos;
    - passo_epoca(f1_dev): chamado ao fim de cada época.

    Estratégias:
      constante ...... lr fixo durante todo o treino;
      degraus ........ lr × 0,1 nas épocas 50% e 75% do total (StepLR clássico);
      cosseno ........ lr decai suavemente de η até ~0 seguindo meia onda de cosseno;
      aquec_cosseno .. 1 época de aquecimento linear (0 → η) e depois cosseno;
      plato .......... reduz lr à metade quando o F1 no dev para de melhorar
                       por 2 épocas (ReduceLROnPlateau, reage aos dados).
    """

    def __init__(self, otimizador: torch.optim.Optimizer, cfg: Config, passos_por_epoca: int):
        self.tipo = cfg.agendador
        total = cfg.epocas * passos_por_epoca
        aquec = passos_por_epoca
        self._por_lote = None
        self._por_epoca = None
        self._plato = None

        if self.tipo == "constante":
            pass
        elif self.tipo == "degraus":
            marcos = [int(cfg.epocas * 0.5), int(cfg.epocas * 0.75)]
            self._por_epoca = torch.optim.lr_scheduler.MultiStepLR(otimizador, milestones=marcos, gamma=0.1)
        elif self.tipo == "cosseno":
            self._por_lote = torch.optim.lr_scheduler.CosineAnnealingLR(otimizador, T_max=total)
        elif self.tipo == "aquec_cosseno":
            def fator(passo: int) -> float:
                if passo < aquec:
                    return (passo + 1) / aquec
                progresso = (passo - aquec) / max(1, total - aquec)
                return 0.5 * (1 + math.cos(math.pi * progresso))
            self._por_lote = torch.optim.lr_scheduler.LambdaLR(otimizador, fator)
        elif self.tipo == "plato":
            self._plato = torch.optim.lr_scheduler.ReduceLROnPlateau(otimizador, mode="max", factor=0.5, patience=2)
        else:
            raise ValueError(f"agendador desconhecido: {self.tipo}")

    def passo_lote(self) -> None:
        if self._por_lote is not None:
            self._por_lote.step()

    def passo_epoca(self, f1_dev: float) -> None:
        if self._por_epoca is not None:
            self._por_epoca.step()
        if self._plato is not None:
            self._plato.step(f1_dev)

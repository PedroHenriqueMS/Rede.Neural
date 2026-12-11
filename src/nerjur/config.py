"""
config.py — Todos os hiperparâmetros de UM treinamento em um só lugar.

Cada experimento do trabalho é simplesmente uma Config diferente. Isso
facilita registrar exatamente o que foi rodado (a Config é salva em JSON
junto com os resultados) e repetir qualquer execução.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class Config:
    # Identificação
    etapa: str = "manual"           # nome da etapa experimental (E1, E2, ...)
    nome: str = "base"              # nome curto da variante dentro da etapa
    semente: int = 0                # semente aleatória (pesos, ordem dos lotes, dropout)

    # Otimização
    otimizador: str = "adam"        # "sgd" | "rmsprop" | "adam" | "adamw"
    lr: float = 1e-3                # taxa de aprendizado (learning rate) inicial/máxima
    momento: float | None = None    # SGD/RMSProp: momentum; Adam: beta1. None = padrão do otimizador
    nesterov: bool = False          # momentum de Nesterov (só SGD)
    agendador: str = "constante"    # "constante" | "degraus" | "cosseno" | "aquec_cosseno" | "plato"

    # Inicialização dos pesos
    inicializacao: str = "pytorch"  # "pytorch" | "xavier" | "he" | "normal1" | "zeros"

    # Regularização
    dropout: float = 0.0            # probabilidade de zerar neurônios (entrada e camadas ocultas)
    dropout_palavra: float = 0.0    # probabilidade de trocar uma palavra por <UNK> no treino
    weight_decay: float = 0.0       # penalidade nos pesos (L2 no Adam/SGD; desacoplada no AdamW)

    # Treinamento
    epocas: int = 15
    tamanho_lote: int = 512

    # Arquitetura (fixa em todos os experimentos)
    raio_janela: int = 2
    ocultas: list[int] = field(default_factory=lambda: [256, 128])

    def momento_efetivo(self) -> float:
        """Valor padrão do momento para cada otimizador, se não informado."""
        if self.momento is not None:
            return self.momento
        return 0.9 if self.otimizador in ("adam", "adamw") else 0.0

    def para_dict(self) -> dict:
        return asdict(self)

    def para_json(self) -> str:
        return json.dumps(self.para_dict(), ensure_ascii=False)

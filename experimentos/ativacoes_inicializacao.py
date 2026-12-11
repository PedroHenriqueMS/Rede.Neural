"""
ativacoes_inicializacao.py — O que cada inicialização faz com o sinal
ANTES de qualquer treino.

Passa um lote de 2.048 tokens de treino pela rede recém-inicializada e mede
o desvio-padrão da saída de cada camada Linear. Em uma boa inicialização,
esse valor fica em uma escala parecida de camada para camada. Com N(0, 1),
ele cresce dezenas de vezes por camada (explosão); com zeros, vira 0.

Uso:  python experimentos/ativacoes_inicializacao.py
Saída: resultados/ativacoes_inicializacao.json (usado em analisar.py)
"""

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import torch  # noqa: E402

from nerjur.config import Config  # noqa: E402
from nerjur.modelo import INICIALIZACOES, estatisticas_ativacoes, inicializar  # noqa: E402
from nerjur.treino import construir_modelo, dados_em_cache, fixar_sementes  # noqa: E402


def main() -> None:
    vocab, conjuntos, _ = dados_em_cache(str(RAIZ / "dados"))
    X = conjuntos["train"].X[:2048]
    saida = {}
    for metodo in INICIALIZACOES:
        stds = []
        for semente in range(3):
            fixar_sementes(semente)
            modelo = construir_modelo(vocab, Config())
            inicializar(modelo, metodo)
            stds.append(estatisticas_ativacoes(modelo, X))
        saida[metodo] = [sum(c) / len(c) for c in zip(*stds)]
        print(f"{metodo:8s} dp por camada: " + "  ".join(f"{s:10.4f}" for s in saida[metodo]))
    arq = RAIZ / "resultados" / "ativacoes_inicializacao.json"
    arq.write_text(json.dumps(saida, indent=1))
    print("salvo em", arq)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()

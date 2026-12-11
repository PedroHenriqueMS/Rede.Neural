"""
treinar.py — Treina UMA configuração a partir da linha de comando.

Exemplos:
    python treinar.py                                   # configuração padrão (Adam, lr=1e-3)
    python treinar.py --otimizador sgd --lr 0.01 --momento 0.9
    python treinar.py --inicializacao he --agendador cosseno --dropout 0.3
    python treinar.py --config-final --teste            # melhor combinação encontrada + avaliação no teste

O resultado (configuração, histórico por época e métricas) é salvo em JSON
em resultados/manual/ e os pesos da melhor época em modelos/.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import torch  # noqa: E402

from nerjur.config import Config  # noqa: E402
from nerjur.treino import treinar  # noqa: E402

# Melhor combinação encontrada nos experimentos (ver README e experimentos/etapas.py).
# E1: RMSProp, lr = 0,01 | E2: sem momento | E3: inicialização de He
# E4: 1 época de aquecimento + cosseno | E5: L2 (weight decay) = 1e-4
CONFIG_FINAL = dict(
    otimizador="rmsprop", lr=0.01, momento=0.0, inicializacao="he", agendador="aquec_cosseno",
    dropout=0.0, dropout_palavra=0.0, weight_decay=1e-4,
)


def main() -> None:
    padrao = Config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--otimizador", default=padrao.otimizador, choices=["sgd", "rmsprop", "adam", "adamw"])
    ap.add_argument("--lr", type=float, default=padrao.lr)
    ap.add_argument("--momento", type=float, default=None, help="SGD/RMSProp: momentum; Adam: beta1")
    ap.add_argument("--nesterov", action="store_true")
    ap.add_argument("--agendador", default=padrao.agendador,
                    choices=["constante", "degraus", "cosseno", "aquec_cosseno", "plato"])
    ap.add_argument("--inicializacao", default=padrao.inicializacao,
                    choices=["pytorch", "xavier", "he", "normal1", "zeros"])
    ap.add_argument("--dropout", type=float, default=padrao.dropout)
    ap.add_argument("--dropout-palavra", type=float, default=padrao.dropout_palavra)
    ap.add_argument("--weight-decay", type=float, default=padrao.weight_decay)
    ap.add_argument("--epocas", type=int, default=padrao.epocas)
    ap.add_argument("--lote", type=int, default=padrao.tamanho_lote)
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--config-final", action="store_true", help="usa a melhor combinação encontrada")
    ap.add_argument("--teste", action="store_true", help="avalia também no conjunto de teste")
    ap.add_argument("--nome", default="execucao")
    a = ap.parse_args()

    if a.config_final:
        cfg = Config(etapa="manual", nome="final", semente=a.semente, epocas=a.epocas, **CONFIG_FINAL)
    else:
        cfg = Config(etapa="manual", nome=a.nome, semente=a.semente, otimizador=a.otimizador, lr=a.lr,
                     momento=a.momento, nesterov=a.nesterov, agendador=a.agendador,
                     inicializacao=a.inicializacao, dropout=a.dropout, dropout_palavra=a.dropout_palavra,
                     weight_decay=a.weight_decay, epocas=a.epocas, tamanho_lote=a.lote)

    print("Configuração:", cfg.para_json())
    torch.set_num_threads(max(1, torch.get_num_threads()))
    resultado, modelo = treinar(cfg, avaliar_teste=a.teste)

    print(f"\nMelhor F1 no dev: {resultado['f1_dev']:.4f} (época {resultado['melhor_epoca']})")
    if a.teste:
        t = resultado["teste"]
        print(f"F1 no TESTE: {t['f1']:.4f} | precisão {t['precisao']:.4f} | revocação {t['revocacao']:.4f}")
        print("\nF1 por tipo de entidade (teste):")
        for tipo, m in t["por_tipo"].items():
            if tipo.isupper():
                print(f"  {tipo:15s} F1 = {m['f1-score']:.4f}  (n = {int(m['support'])})")

    Path("resultados/manual").mkdir(parents=True, exist_ok=True)
    Path("modelos").mkdir(exist_ok=True)
    saida = Path("resultados/manual") / f"{cfg.nome}_s{cfg.semente}.json"
    saida.write_text(json.dumps(resultado, ensure_ascii=False, indent=1))
    torch.save(modelo.state_dict(), Path("modelos") / f"{cfg.nome}_s{cfg.semente}.pt")
    print(f"\nResultados salvos em {saida}")


if __name__ == "__main__":
    main()

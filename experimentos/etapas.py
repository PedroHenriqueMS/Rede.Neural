"""
etapas.py — Desenho experimental e execução das etapas.

ESTRATÉGIA: busca gulosa "um fator por vez" (one-factor-at-a-time)
-------------------------------------------------------------------
Testar todas as combinações (grade completa) seria caro: 4 otimizadores
× 3 lrs × 4 momentos × 5 inicializações × 6 agendadores × 7 regularizações
= mais de 10 mil treinos. Em vez disso, variamos UM fator por etapa,
mantendo os demais fixos, e levamos o vencedor de cada etapa para a próxima:

  E1  Otimizador × learning rate  (SGD, SGD+momento, RMSProp, Adam; 3 lrs cada)
  E2  Momento                     (a: SGD didático; b: vencedor de E1)
  E3  Inicialização               (vencedor de E2 e, para comparação, SGD+momento)
  E4  Agendamento do lr           (vencedor de E3)
  E5  Regularização               (vencedor de E4)
  E6  Avaliação final no TESTE    (configuração inicial × melhor combinação)

Critério de escolha em cada etapa: maior MÉDIA do F1 por entidade no
conjunto de DESENVOLVIMENTO (melhor época), sobre 3 sementes aleatórias.
O conjunto de TESTE só é usado em E6.

Limitação conhecida: a busca gulosa ignora interações entre fatores (o
melhor lr pode mudar quando o agendador muda, por exemplo). A etapa E4 inclui
uma variante com lr maior justamente para ilustrar isso.

Uso:
    python experimentos/etapas.py --etapa E1 --processos 2
    python experimentos/etapas.py --etapa todas --processos 2
Execuções já concluídas são puladas (dá para interromper e retomar).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
from statistics import mean, stdev

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from nerjur.config import Config  # noqa: E402

SEMENTES = [0, 1, 2]
SEMENTES_FINAL = [0, 1, 2, 3, 4]
PASTA = RAIZ / "resultados" / "execucoes"

# Configuração inicial: o ponto de partida "de livro" (Adam, lr = 1e-3,
# inicialização padrão do PyTorch, lr constante, sem regularização).
BASE = Config()


# ---------------------------------------------------------------------------
# Leitura de resultados e escolha do vencedor de uma etapa
# ---------------------------------------------------------------------------
def carregar_etapa(etapa: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((PASTA / etapa).glob("*.json"))]


def resumo(etapa: str) -> list[dict]:
    """Agrupa as sementes de cada variante: média e desvio-padrão do F1 no dev."""
    grupos: dict[str, list[dict]] = {}
    for r in carregar_etapa(etapa):
        grupos.setdefault(r["config"]["nome"], []).append(r)
    linhas = []
    for nome, rs in grupos.items():
        f1s = [r["f1_dev"] for r in rs]
        linhas.append({
            "nome": nome,
            "config": rs[0]["config"],
            "n": len(rs),
            "f1_dev_media": mean(f1s),
            "f1_dev_dp": stdev(f1s) if len(f1s) > 1 else 0.0,
            "divergiu": sum(r["divergiu"] for r in rs),
        })
    return sorted(linhas, key=lambda d: -d["f1_dev_media"])


def vencedor(etapa: str, prefixo: str = "") -> Config:
    """Config (sem semente) da variante com maior F1 médio no dev."""
    linhas = [l for l in resumo(etapa) if l["nome"].startswith(prefixo)]
    if not linhas:
        raise RuntimeError(f"Etapa {etapa} ainda não foi executada.")
    cfg = dict(linhas[0]["config"])
    return Config(**cfg)


# ---------------------------------------------------------------------------
# Definição das variantes de cada etapa
# ---------------------------------------------------------------------------
def variantes(etapa: str) -> list[Config]:
    if etapa == "E1":
        grades = {
            "sgd": (dict(otimizador="sgd", momento=0.0), [0.01, 0.1, 1.0]),
            "sgdm": (dict(otimizador="sgd", momento=0.9), [0.001, 0.01, 0.1]),
            "rmsprop": (dict(otimizador="rmsprop", momento=0.0), [1e-4, 1e-3, 1e-2]),
            "adam": (dict(otimizador="adam", momento=0.9), [1e-4, 1e-3, 1e-2]),
        }
        return [replace(BASE, etapa="E1", nome=f"{k}_lr{lr:g}", lr=lr, **kw)
                for k, (kw, lrs) in grades.items() for lr in lrs]

    if etapa == "E2":
        # (a) Didático: efeito do momento no SGD com lr fixo = 0,01.
        a = [replace(BASE, etapa="E2", otimizador="sgd", lr=0.01, momento=m, nesterov=n,
                     nome=f"a_sgd_mom{m:g}{'_nesterov' if n else ''}")
             for m, n in [(0.0, False), (0.5, False), (0.9, False), (0.9, True), (0.99, False)]]
        # (b) Seleção: momento (ou beta1, no Adam) do vencedor de E1.
        v = vencedor("E1")
        b = [replace(v, etapa="E2", momento=m, nome=f"b_{v.otimizador}_mom{m:g}") for m in (0.0, 0.5, 0.9)]
        return a + b

    if etapa == "E3":
        from nerjur.modelo import INICIALIZACOES
        v = vencedor("E2", prefixo="b_")
        sgdm = replace(BASE, otimizador="sgd", lr=0.01, momento=0.9)
        return ([replace(v, etapa="E3", inicializacao=i, nome=f"vencedor_{i}") for i in INICIALIZACOES]
                + [replace(sgdm, etapa="E3", inicializacao=i, nome=f"sgdm_{i}") for i in INICIALIZACOES])

    if etapa == "E4":
        v = vencedor("E3", prefixo="vencedor_")
        vs = [replace(v, etapa="E4", agendador=a, nome=a)
              for a in ("constante", "degraus", "cosseno", "aquec_cosseno", "plato")]
        vs.append(replace(v, etapa="E4", agendador="aquec_cosseno", lr=v.lr * 3, nome="aquec_cosseno_lr3x"))
        return vs

    if etapa == "E5":
        v = vencedor("E4")
        adaptativo = v.otimizador in ("adam", "adamw")
        regs = {
            "nenhuma": dict(),
            "dropout0.3": dict(dropout=0.3),
            "dropout0.5": dict(dropout=0.5),
            "l2_1e-4": dict(weight_decay=1e-4),
            "dropout_palavra0.1": dict(dropout_palavra=0.1),
            "dropout0.5+palavra0.1": dict(dropout=0.5, dropout_palavra=0.1),
        }
        if adaptativo:
            regs["adamw_wd0.01"] = dict(otimizador="adamw", weight_decay=0.01)
        return [replace(v, etapa="E5", nome=n, **kw) for n, kw in regs.items()]

    raise ValueError(etapa)


def variantes_final() -> list[Config]:
    melhor = vencedor("E5")
    return [replace(BASE, etapa="E6", nome="inicial"), replace(melhor, etapa="E6", nome="final")]


# ---------------------------------------------------------------------------
# Execução (em paralelo, retomável)
# ---------------------------------------------------------------------------
def _arquivo(cfg: Config) -> Path:
    return PASTA / cfg.etapa / f"{cfg.nome}_s{cfg.semente}.json"


def _rodar(cfg: Config) -> str:
    import torch
    torch.set_num_threads(1)  # 1 thread por processo: melhor vazão com vários processos
    from nerjur.treino import treinar
    resultado, _ = treinar(cfg, pasta_dados=str(RAIZ / "dados"), avaliar_teste=(cfg.etapa == "E6"),
                           verbose=False)
    arq = _arquivo(cfg)
    arq.parent.mkdir(parents=True, exist_ok=True)
    tmp = arq.with_suffix(".tmp")
    tmp.write_text(json.dumps(resultado, ensure_ascii=False))
    tmp.rename(arq)
    return f"{cfg.etapa} {cfg.nome:28s} semente {cfg.semente}: F1 dev = {resultado['f1_dev']:.4f}" + \
        (f" | F1 teste = {resultado['teste']['f1']:.4f}" if "teste" in resultado else "")


def executar(etapa: str, processos: int) -> None:
    if etapa == "E6":
        cfgs = [replace(c, semente=s) for c in variantes_final() for s in SEMENTES_FINAL]
    else:
        cfgs = [replace(c, semente=s) for c in variantes(etapa) for s in SEMENTES]
    pendentes = [c for c in cfgs if not _arquivo(c).exists()]
    print(f"[{etapa}] {len(cfgs)} execuções ({len(pendentes)} pendentes)", flush=True)
    t0 = time.time()
    with Pool(processos) as pool:
        for msg in pool.imap_unordered(_rodar, pendentes):
            print(f"  {msg}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if etapa != "E6":
        print(f"\nResumo {etapa} (média ± dp do F1 no dev, {len(SEMENTES)} sementes):")
        for l in resumo(etapa):
            print(f"  {l['nome']:28s} {l['f1_dev_media']:.4f} ± {l['f1_dev_dp']:.4f}"
                  + (f"  [divergiu em {l['divergiu']}]" if l["divergiu"] else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", required=True, help="E1..E6 ou 'todas'")
    ap.add_argument("--processos", type=int, default=2)
    a = ap.parse_args()
    etapas = ["E1", "E2", "E3", "E4", "E5", "E6"] if a.etapa == "todas" else [a.etapa]
    for e in etapas:
        executar(e, a.processos)


if __name__ == "__main__":
    main()

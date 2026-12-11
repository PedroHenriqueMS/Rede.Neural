"""
analisar.py — Gera as tabelas e os gráficos a partir dos JSONs das execuções.

Uso:
    python experimentos/analisar.py

Saídas:
    resultados/resumo_etapas.csv     — média e desvio-padrão do F1 (dev) por variante
    resultados/resumo_etapas.md      — mesma tabela em Markdown (usada no README)
    resultados/final_teste.csv       — E6: F1 no teste por semente
    resultados/figuras/*.png         — gráficos usados no README e no vídeo
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "experimentos"))

from etapas import PASTA, carregar_etapa, resumo  # noqa: E402

FIG = RAIZ / "resultados" / "figuras"
FIG.mkdir(parents=True, exist_ok=True)

# Paleta categórica validada (ordem fixa) e tintas de texto neutras.
CORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXTO, TEXTO2, GRADE = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 11,
    "axes.edgecolor": TEXTO2, "axes.labelcolor": TEXTO, "xtick.color": TEXTO2, "ytick.color": TEXTO2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRADE,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlecolor": TEXTO,
})


def salvar(fig, nome: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / nome, facecolor="white")
    plt.close(fig)
    print("  figura:", FIG / nome)


def execucoes(etapa: str, nome: str) -> list[dict]:
    return sorted([r for r in carregar_etapa(etapa) if r["config"]["nome"] == nome],
                  key=lambda r: r["config"]["semente"])


def curva_media(rs: list[dict], chave: str) -> list[float]:
    """Média, entre sementes, de uma grandeza por época (ignora épocas ausentes)."""
    n = max(len(r["historico"]) for r in rs)
    saida = []
    for e in range(n):
        vals = [r["historico"][e][chave] for r in rs
                if e < len(r["historico"]) and r["historico"][e].get(chave) == r["historico"][e].get(chave)]
        saida.append(mean(vals) if vals else float("nan"))
    return saida


def barras(ax, linhas: list[dict], rotulos: dict | None = None, destaque: str | None = None) -> None:
    """Barras horizontais de F1 médio no dev com barra de erro (± 1 dp)."""
    linhas = sorted(linhas, key=lambda l: l["f1_dev_media"])
    nomes = [(rotulos or {}).get(l["nome"], l["nome"]) for l in linhas]
    medias = [l["f1_dev_media"] for l in linhas]
    dps = [l["f1_dev_dp"] for l in linhas]
    cores = [CORES[1] if l["nome"] == destaque else CORES[0] for l in linhas]
    ax.barh(nomes, medias, xerr=dps, color=cores, height=0.6, error_kw=dict(ecolor=TEXTO2, lw=1, capsize=3))
    for i, (m, d) in enumerate(zip(medias, dps)):
        ax.text(m + d + 0.008, i, f"{m:.3f}", va="center", fontsize=9, color=TEXTO)
    ax.set_xlabel("F1 por entidade no dev (média ± dp, 3 sementes)")
    ax.set_xlim(0, max(medias) + max(dps) + 0.12)
    ax.grid(axis="y", visible=False)


# ---------------------------------------------------------------------------
def tabela_resumo() -> None:
    linhas_csv, md = [], []
    for etapa in ["E1", "E2", "E3", "E4", "E5"]:
        if not (PASTA / etapa).exists():
            continue
        r = resumo(etapa)
        md.append(f"\n**{etapa}**\n\n| Variante | Otimizador | lr | Momento | Inicialização | Agendador | Regularização | F1 dev (média ± dp) |\n|---|---|---:|---:|---|---|---|---:|")
        for l in r:
            c = l["config"]
            mom = c["momento"] if c["momento"] is not None else (0.9 if c["otimizador"].startswith("adam") else 0.0)
            reg = ", ".join(x for x in [f"dropout {c['dropout']}" if c["dropout"] else "",
                                        f"word dropout {c['dropout_palavra']}" if c["dropout_palavra"] else "",
                                        f"wd {c['weight_decay']:g}" if c["weight_decay"] else ""] if x) or "—"
            linhas_csv.append({"etapa": etapa, "variante": l["nome"], "otimizador": c["otimizador"], "lr": c["lr"],
                               "momento": mom, "nesterov": c["nesterov"], "inicializacao": c["inicializacao"],
                               "agendador": c["agendador"], "dropout": c["dropout"],
                               "dropout_palavra": c["dropout_palavra"], "weight_decay": c["weight_decay"],
                               "n_sementes": l["n"], "f1_dev_media": round(l["f1_dev_media"], 4),
                               "f1_dev_dp": round(l["f1_dev_dp"], 4), "execucoes_divergiram": l["divergiu"]})
            marca = " ⚠ divergiu" if l["divergiu"] else ""
            md.append(f"| {l['nome']} | {c['otimizador']}{' (Nesterov)' if c['nesterov'] else ''} | {c['lr']:g} | {mom:g} | "
                      f"{c['inicializacao']} | {c['agendador']} | {reg} | {l['f1_dev_media']:.4f} ± {l['f1_dev_dp']:.4f}{marca} |")
    with open(RAIZ / "resultados" / "resumo_etapas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas_csv[0].keys()))
        w.writeheader()
        w.writerows(linhas_csv)
    (RAIZ / "resultados" / "resumo_etapas.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("  tabela: resultados/resumo_etapas.csv e .md")


# ---------------------------------------------------------------------------
def fig_e1() -> None:
    r = resumo("E1")
    familias = [("sgd", "SGD"), ("sgdm", "SGD + momento 0,9"), ("rmsprop", "RMSProp"), ("adam", "Adam")]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, (pref, rot) in enumerate(familias):
        ls = sorted([l for l in r if l["nome"].startswith(pref + "_")], key=lambda l: l["config"]["lr"])
        x = [l["config"]["lr"] for l in ls]
        y = [l["f1_dev_media"] for l in ls]
        e = [l["f1_dev_dp"] for l in ls]
        ax.errorbar(x, y, yerr=e, marker="o", ms=7, color=CORES[i], capsize=3, label=rot)
    ax.set_xscale("log")
    ax.set_xlabel("learning rate (escala log)")
    ax.set_ylabel("F1 no dev (média ± dp)")
    ax.set_title("E1 — Otimizador × learning rate")
    ax.legend(loc="lower left")
    salvar(fig, "e1_otimizador_lr.png")

    # Curvas de aprendizado: melhor lr de cada otimizador
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for i, (pref, rot) in enumerate(familias):
        melhor = max([l for l in r if l["nome"].startswith(pref + "_")], key=lambda l: l["f1_dev_media"])
        rs = execucoes("E1", melhor["nome"])
        rot2 = f"{rot} (lr={melhor['config']['lr']:g})"
        axs[0].plot(range(1, len(rs[0]["historico"]) + 1), curva_media(rs, "perda_treino"), color=CORES[i], label=rot2)
        axs[1].plot(range(1, len(rs[0]["historico"]) + 1), curva_media(rs, "f1_dev"), color=CORES[i], label=rot2)
    axs[0].set_yscale("log")
    axs[0].set(title="Perda no treino (melhor lr de cada otimizador)", xlabel="época", ylabel="entropia cruzada (log)")
    axs[1].set(title="F1 no dev por época", xlabel="época", ylabel="F1 por entidade")
    axs[1].legend(loc="lower right", fontsize=9)
    salvar(fig, "e1_curvas.png")


def fig_e2() -> None:
    r = resumo("E2")
    a = sorted([l for l in r if l["nome"].startswith("a_")], key=lambda l: l["nome"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for i, l in enumerate(a):
        rs = execucoes("E2", l["nome"])
        rot = l["nome"].replace("a_sgd_mom", "μ = ").replace("_nesterov", " (Nesterov)")
        axs[0].plot(range(1, len(rs[0]["historico"]) + 1), curva_media(rs, "perda_treino"), color=CORES[i], label=rot)
    axs[0].set_yscale("log")
    axs[0].set(title="E2a — SGD (lr = 0,01): perda no treino", xlabel="época", ylabel="entropia cruzada (log)")
    axs[0].legend(fontsize=9)
    rot = {l["nome"]: l["nome"].replace("a_sgd_mom", "SGD μ=").replace("_nesterov", " Nesterov")
           .replace("b_adam_mom", "Adam β1=").replace("b_rmsprop_mom", "RMSProp μ=").replace("b_sgd_mom", "SGD μ=")
           for l in r}
    barras(axs[1], r, rot)
    axs[1].set_title("E2 — Momento: F1 no dev")
    salvar(fig, "e2_momento.png")


def fig_e3() -> None:
    est = RAIZ / "resultados" / "ativacoes_inicializacao.json"
    r = resumo("E3")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    if est.exists():
        dados = json.loads(est.read_text())
        for i, (metodo, stds) in enumerate(dados.items()):
            if metodo == "zeros":
                continue
            axs[0].plot(range(1, len(stds) + 1), stds, marker="o", color=CORES[i], label=metodo)
        axs[0].set_yscale("log")
        axs[0].set_xticks([1, 2, 3], ["oculta 1", "oculta 2", "saída"])
        axs[0].set(title="Desvio-padrão das ativações na inicialização", ylabel="dp da saída da camada (log)")
        axs[0].legend(fontsize=9)
    inits = ["pytorch", "xavier", "he", "normal1", "zeros"]
    largura = 0.38
    cv = next(l["config"] for l in r if l["nome"].startswith("vencedor_"))
    rot_v = f"{ {'rmsprop': 'RMSProp', 'adam': 'Adam', 'sgd': 'SGD', 'adamw': 'AdamW'}[cv['otimizador']]} (lr = {str(cv['lr']).replace('.', ',')})"
    for j, (pref, rot) in enumerate([("vencedor_", rot_v), ("sgdm_", "SGD + momento 0,9 (lr = 0,01)")]):
        ls = {l["nome"][len(pref):]: l for l in r if l["nome"].startswith(pref)}
        xs = [k + (j - 0.5) * largura for k in range(len(inits))]
        ys = [ls[i]["f1_dev_media"] if i in ls else 0 for i in inits]
        es = [ls[i]["f1_dev_dp"] if i in ls else 0 for i in inits]
        axs[1].bar(xs, ys, yerr=es, width=largura - 0.04, color=CORES[j], label=rot,
                   error_kw=dict(ecolor=TEXTO2, lw=1, capsize=3))
        for x, y in zip(xs, ys):
            if y < 0.005:
                axs[1].text(x, 0.01, "0", ha="center", fontsize=9, color=TEXTO)
    axs[1].set_xticks(range(len(inits)), inits)
    axs[1].set(title="E3 — Inicialização: F1 no dev", ylabel="F1 (média ± dp)")
    axs[1].legend(fontsize=9)
    axs[1].grid(axis="x", visible=False)
    salvar(fig, "e3_inicializacao.png")


def fig_e4() -> None:
    r = resumo("E4")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for i, l in enumerate(sorted(r, key=lambda l: l["nome"])):
        rs = execucoes("E4", l["nome"])
        axs[0].plot(range(1, len(rs[0]["historico"]) + 1), [h["lr"] for h in rs[0]["historico"]],
                    color=CORES[i], label=l["nome"])
    axs[0].set_yscale("log")
    axs[0].set(title="Learning rate no início de cada época", xlabel="época", ylabel="lr (log)")
    axs[0].legend(fontsize=8)
    barras(axs[1], r)
    axs[1].set_title("E4 — Agendamento do lr: F1 no dev")
    salvar(fig, "e4_agendador.png")


def fig_e5() -> None:
    r = resumo("E5")
    melhor = r[0]["nome"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for i, nome in enumerate(["nenhuma", melhor] if melhor != "nenhuma" else ["nenhuma"]):
        rs = execucoes("E5", nome)
        ep = range(1, len(rs[0]["historico"]) + 1)
        axs[0].plot(ep, curva_media(rs, "perda_treino"), color=CORES[i], label=f"{nome} — treino")
        axs[0].plot(ep, curva_media(rs, "perda_dev"), color=CORES[i], ls="--", label=f"{nome} — dev")
    axs[0].set(title="Sobreajuste: perda no treino × dev", xlabel="época", ylabel="entropia cruzada")
    axs[0].legend(fontsize=8)
    barras(axs[1], r, destaque=melhor)
    axs[1].set_title("E5 — Regularização: F1 no dev")
    salvar(fig, "e5_regularizacao.png")


def final() -> None:
    if not (PASTA / "E6").exists():
        return
    linhas = []
    por_tipo: dict[str, dict[str, list[float]]] = {}
    for nome in ["inicial", "final"]:
        for r in execucoes("E6", nome):
            t = r["teste"]
            linhas.append({"configuracao": nome, "semente": r["config"]["semente"], "f1_dev": round(r["f1_dev"], 4),
                           "f1_teste": round(t["f1"], 4), "precisao_teste": round(t["precisao"], 4),
                           "revocacao_teste": round(t["revocacao"], 4), "melhor_epoca": r["melhor_epoca"]})
            for tipo, m in t["por_tipo"].items():
                if tipo.isupper():
                    por_tipo.setdefault(tipo, {}).setdefault(nome, []).append(m["f1-score"])
    with open(RAIZ / "resultados" / "final_teste.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)
    resumo_final = {}
    for nome in ["inicial", "final"]:
        ls = [l for l in linhas if l["configuracao"] == nome]
        resumo_final[nome] = {k: (mean(l[k] for l in ls), stdev(l[k] for l in ls))
                              for k in ["f1_dev", "f1_teste", "precisao_teste", "revocacao_teste"]}
    resumo_final["por_tipo"] = {t: {n: (mean(v), stdev(v)) for n, v in d.items()} for t, d in por_tipo.items()}
    (RAIZ / "resultados" / "final_resumo.json").write_text(json.dumps(resumo_final, indent=1, ensure_ascii=False))
    print("  tabela: resultados/final_teste.csv, final_resumo.json")

    tipos = sorted(por_tipo)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw=dict(width_ratios=[1, 2.2]))
    for j, nome in enumerate(["inicial", "final"]):
        ys = [l["f1_teste"] for l in linhas if l["configuracao"] == nome]
        axs[0].scatter([j] * len(ys), ys, color=CORES[j], s=40, zorder=3)
        m = mean(ys)
        axs[0].hlines(m, j - 0.25, j + 0.25, color=TEXTO, lw=2)
        axs[0].text(j + 0.28, m, f"{m:.3f}", va="center", fontsize=10, color=TEXTO)
    axs[0].set_xticks([0, 1], ["inicial", "final"])
    axs[0].set_xlim(-0.5, 1.8)
    axs[0].set(title="F1 no TESTE (5 sementes)", ylabel="F1 por entidade")
    axs[0].grid(axis="x", visible=False)
    largura = 0.38
    for j, nome in enumerate(["inicial", "final"]):
        xs = [k + (j - 0.5) * largura for k in range(len(tipos))]
        ys = [por_tipo[t][nome] for t in tipos]
        axs[1].bar(xs, [mean(v) for v in ys], yerr=[stdev(v) for v in ys], width=largura - 0.04,
                   color=CORES[j], label=nome, error_kw=dict(ecolor=TEXTO2, lw=1, capsize=3))
    axs[1].set_xticks(range(len(tipos)), [t.title() for t in tipos], fontsize=9)
    axs[1].set(title="F1 no teste por tipo de entidade", ylabel="F1 (média ± dp)")
    axs[1].legend()
    axs[1].grid(axis="x", visible=False)
    salvar(fig, "e6_final_teste.png")


def main() -> None:
    tabela_resumo()
    for etapa, f in [("E1", fig_e1), ("E2", fig_e2), ("E3", fig_e3), ("E4", fig_e4), ("E5", fig_e5)]:
        if (PASTA / etapa).exists():
            f()
    final()


if __name__ == "__main__":
    main()

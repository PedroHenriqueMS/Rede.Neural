"""
prever.py — Usa um modelo treinado para marcar entidades em um texto novo.

Primeiro treine e salve o modelo (cerca de 2 minutos em CPU):
    python treinar.py --config-final --nome final

Depois:
    python prever.py "O Ministro Luiz Fux, do STF, aplicou o art. 5º da Lei nº 8.078/90 em 12 de março de 2018."
    python prever.py --modelo modelos/final_s0.pt "texto..."
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import torch  # noqa: E402

from nerjur.config import Config  # noqa: E402
from nerjur.dados import vetorizar  # noqa: E402
from nerjur.treino import construir_modelo, dados_em_cache  # noqa: E402

# Tokenização simples, parecida com a do LeNER-Br: números com pontos/barras
# ("8.078/90") ficam inteiros; pontuação vira token separado.
TOKEN = re.compile(r"\d+(?:[./-]\d+)*[ºª°]?|\w+(?:-\w+)*|[^\w\s]", re.UNICODE)


def entidades(palavras: list[str], tags: list[str]) -> list[tuple[str, str]]:
    """Junta tokens B-X, I-X, I-X... em trechos (tipo, texto)."""
    saida, atual, tipo = [], [], None
    for p, t in zip(palavras + ["."], tags + ["O"]):
        if t.startswith("B-") or t == "O" or (t.startswith("I-") and t[2:] != tipo):
            if atual:
                saida.append((tipo, " ".join(atual)))
            atual, tipo = ([p], t[2:]) if t != "O" else ([], None)
        else:
            atual.append(p)
    return saida


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("texto")
    ap.add_argument("--modelo", default="modelos/final_s0.pt")
    a = ap.parse_args()

    vocab, _, _ = dados_em_cache("dados")
    cfg_arq = Path("resultados/manual") / (Path(a.modelo).stem + ".json")
    cfg = Config(**json.loads(cfg_arq.read_text())["config"]) if cfg_arq.exists() else Config()
    modelo = construir_modelo(vocab, cfg)
    modelo.load_state_dict(torch.load(a.modelo))
    modelo.eval()

    palavras = TOKEN.findall(a.texto)
    conj = vetorizar([(palavras, ["O"] * len(palavras))], vocab, cfg.raio_janela)
    with torch.no_grad():
        pred = modelo(conj.X).argmax(-1).tolist()
    tags = [vocab.tags.itos[i] for i in pred]

    print("\nToken por token:")
    for p, t in zip(palavras, tags):
        print(f"  {p:20s} {t}")
    print("\nEntidades encontradas:")
    for tipo, trecho in entidades(palavras, tags):
        print(f"  [{tipo}] {trecho}")


if __name__ == "__main__":
    main()

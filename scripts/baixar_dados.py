"""
baixar_dados.py — Baixa o LeNER-Br (treino, dev e teste) para a pasta dados/.

Fonte: https://github.com/peluz/lener-br (licença MIT)
Luz de Araujo et al. LeNER-Br: a Dataset for Named Entity Recognition in
Brazilian Legal Text. PROPOR 2018. doi:10.1007/978-3-319-99722-3_32

Uso:  python scripts/baixar_dados.py
"""

import sys
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from nerjur.dados import URL_LENER  # noqa: E402


def main() -> None:
    pasta = RAIZ / "dados"
    pasta.mkdir(exist_ok=True)
    for split in ("train", "dev", "test"):
        destino = pasta / f"{split}.conll"
        if destino.exists():
            print(f"{destino} já existe")
            continue
        print(f"baixando {split}...")
        urllib.request.urlretrieve(URL_LENER.format(split=split), destino)
    print("pronto:", sorted(p.name for p in pasta.glob("*.conll")))


if __name__ == "__main__":
    main()

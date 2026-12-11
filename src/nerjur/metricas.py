"""
metricas.py — Como medimos a qualidade de um modelo de NER.

Acurácia por token é enganosa no NER: ~86% dos tokens do LeNER-Br têm a
tag "O". Um modelo que responde sempre "O" já teria ~86% de acurácia e não
encontraria nenhuma entidade.

Por isso usamos o F1 POR ENTIDADE (padrão da tarefa CoNLL-2003, calculado
pela biblioteca seqeval). Uma entidade só conta como acerto se o TIPO e os
LIMITES (primeira e última palavra) estiverem exatamente corretos.

    Precisão = entidades corretas / entidades previstas pelo modelo
    Revocação = entidades corretas / entidades existentes no gabarito
    F1 = média harmônica = 2·P·R / (P + R)

Reportamos o F1 "micro": todas as entidades de todos os tipos somadas.
"""

from __future__ import annotations

from seqeval.metrics import classification_report, f1_score, precision_score, recall_score


def remontar_sentencas(indices: list[int], tamanhos: list[int], itos: list[str]) -> list[list[str]]:
    """Converte a lista plana de índices de tags de volta em sentenças."""
    saida, i = [], 0
    for t in tamanhos:
        saida.append([itos[k] for k in indices[i:i + t]])
        i += t
    return saida


def avaliar_entidades(y_true: list[list[str]], y_pred: list[list[str]]) -> dict:
    return {
        "f1": float(f1_score(y_true, y_pred)),
        "precisao": float(precision_score(y_true, y_pred)),
        "revocacao": float(recall_score(y_true, y_pred)),
    }


def relatorio_por_tipo(y_true, y_pred) -> dict:
    """Precisão/revocação/F1 para cada tipo de entidade (PESSOA, LEGISLACAO...)."""
    rel = classification_report(y_true, y_pred, output_dict=True, digits=4)
    # converte tipos do numpy para float/int nativos (para salvar em JSON)
    return {k: {m: float(v) for m, v in d.items()} for k, d in rel.items()}

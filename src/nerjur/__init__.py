"""nerjur — Reconhecimento de entidades nomeadas em textos jurídicos (LeNER-Br)
com um MLP de janela, para estudar escolhas de treinamento de redes neurais."""

from .config import Config  # noqa: F401
from .treino import treinar  # noqa: F401

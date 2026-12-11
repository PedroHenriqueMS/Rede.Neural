
**E1**

| Variante | Otimizador | lr | Momento | Inicialização | Agendador | Regularização | F1 dev (média ± dp) |
|---|---|---:|---:|---|---|---|---:|
| rmsprop_lr0.01 | rmsprop | 0.01 | 0 | pytorch | constante | — | 0.5363 ± 0.0059 |
| adam_lr0.01 | adam | 0.01 | 0.9 | pytorch | constante | — | 0.5252 ± 0.0087 |
| rmsprop_lr0.001 | rmsprop | 0.001 | 0 | pytorch | constante | — | 0.5239 ± 0.0123 |
| adam_lr0.001 | adam | 0.001 | 0.9 | pytorch | constante | — | 0.5177 ± 0.0323 |
| rmsprop_lr0.0001 | rmsprop | 0.0001 | 0 | pytorch | constante | — | 0.4602 ± 0.0279 |
| adam_lr0.0001 | adam | 0.0001 | 0.9 | pytorch | constante | — | 0.4569 ± 0.0309 |
| sgd_lr1 | sgd | 1 | 0 | pytorch | constante | — | 0.4459 ± 0.0174 |
| sgdm_lr0.1 | sgd | 0.1 | 0.9 | pytorch | constante | — | 0.4382 ± 0.0109 |
| sgd_lr0.1 | sgd | 0.1 | 0 | pytorch | constante | — | 0.4165 ± 0.0174 |
| sgdm_lr0.01 | sgd | 0.01 | 0.9 | pytorch | constante | — | 0.4144 ± 0.0207 |
| sgd_lr0.01 | sgd | 0.01 | 0 | pytorch | constante | — | 0.1954 ± 0.0234 |
| sgdm_lr0.001 | sgd | 0.001 | 0.9 | pytorch | constante | — | 0.1753 ± 0.0286 |

**E2**

| Variante | Otimizador | lr | Momento | Inicialização | Agendador | Regularização | F1 dev (média ± dp) |
|---|---|---:|---:|---|---|---|---:|
| b_rmsprop_mom0 | rmsprop | 0.01 | 0 | pytorch | constante | — | 0.5363 ± 0.0059 |
| b_rmsprop_mom0.5 | rmsprop | 0.01 | 0.5 | pytorch | constante | — | 0.5276 ± 0.0015 |
| a_sgd_mom0.9_nesterov | sgd (Nesterov) | 0.01 | 0.9 | pytorch | constante | — | 0.4150 ± 0.0236 |
| a_sgd_mom0.9 | sgd | 0.01 | 0.9 | pytorch | constante | — | 0.4144 ± 0.0207 |
| a_sgd_mom0.99 | sgd | 0.01 | 0.99 | pytorch | constante | — | 0.4102 ± 0.0247 |
| a_sgd_mom0.5 | sgd | 0.01 | 0.5 | pytorch | constante | — | 0.3563 ± 0.0101 |
| a_sgd_mom0 | sgd | 0.01 | 0 | pytorch | constante | — | 0.1954 ± 0.0234 |
| b_rmsprop_mom0.9 | rmsprop | 0.01 | 0.9 | pytorch | constante | — | 0.0000 ± 0.0000 |

**E3**

| Variante | Otimizador | lr | Momento | Inicialização | Agendador | Regularização | F1 dev (média ± dp) |
|---|---|---:|---:|---|---|---|---:|
| vencedor_he | rmsprop | 0.01 | 0 | he | constante | — | 0.5408 ± 0.0116 |
| vencedor_pytorch | rmsprop | 0.01 | 0 | pytorch | constante | — | 0.5363 ± 0.0059 |
| vencedor_xavier | rmsprop | 0.01 | 0 | xavier | constante | — | 0.5278 ± 0.0111 |
| sgdm_pytorch | sgd | 0.01 | 0.9 | pytorch | constante | — | 0.4144 ± 0.0207 |
| sgdm_xavier | sgd | 0.01 | 0.9 | xavier | constante | — | 0.3913 ± 0.0126 |
| sgdm_he | sgd | 0.01 | 0.9 | he | constante | — | 0.3802 ± 0.0069 |
| vencedor_normal1 | rmsprop | 0.01 | 0 | normal1 | constante | — | 0.1800 ± 0.0031 |
| sgdm_normal1 | sgd | 0.01 | 0.9 | normal1 | constante | — | 0.0000 ± 0.0000 |
| sgdm_zeros | sgd | 0.01 | 0.9 | zeros | constante | — | 0.0000 ± 0.0000 |
| vencedor_zeros | rmsprop | 0.01 | 0 | zeros | constante | — | 0.0000 ± 0.0000 |

**E4**

| Variante | Otimizador | lr | Momento | Inicialização | Agendador | Regularização | F1 dev (média ± dp) |
|---|---|---:|---:|---|---|---|---:|
| aquec_cosseno | rmsprop | 0.01 | 0 | he | aquec_cosseno | — | 0.5610 ± 0.0119 |
| degraus | rmsprop | 0.01 | 0 | he | degraus | — | 0.5564 ± 0.0201 |
| cosseno | rmsprop | 0.01 | 0 | he | cosseno | — | 0.5547 ± 0.0092 |
| plato | rmsprop | 0.01 | 0 | he | plato | — | 0.5533 ± 0.0071 |
| aquec_cosseno_lr3x | rmsprop | 0.03 | 0 | he | aquec_cosseno | — | 0.5458 ± 0.0121 |
| constante | rmsprop | 0.01 | 0 | he | constante | — | 0.5408 ± 0.0116 |

**E5**

| Variante | Otimizador | lr | Momento | Inicialização | Agendador | Regularização | F1 dev (média ± dp) |
|---|---|---:|---:|---|---|---|---:|
| l2_1e-4 | rmsprop | 0.01 | 0 | he | aquec_cosseno | wd 0.0001 | 0.6114 ± 0.0063 |
| dropout0.3 | rmsprop | 0.01 | 0 | he | aquec_cosseno | dropout 0.3 | 0.5954 ± 0.0112 |
| dropout_palavra0.1 | rmsprop | 0.01 | 0 | he | aquec_cosseno | word dropout 0.1 | 0.5911 ± 0.0064 |
| dropout0.5+palavra0.1 | rmsprop | 0.01 | 0 | he | aquec_cosseno | dropout 0.5, word dropout 0.1 | 0.5784 ± 0.0057 |
| dropout0.5 | rmsprop | 0.01 | 0 | he | aquec_cosseno | dropout 0.5 | 0.5729 ± 0.0051 |
| nenhuma | rmsprop | 0.01 | 0 | he | aquec_cosseno | — | 0.5610 ± 0.0119 |

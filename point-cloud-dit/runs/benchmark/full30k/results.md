# 30k-step results (6 runs)

128 clouds per shape, heun 50, 5 noise seeds (mean ± std), clamp=False, no guidance. Classifier accuracy on real clouds: 1.000.

| Model | Pred | Params | MMD-CD ↓ | COV-CD ↑ | 1-NNA (0.5 ideal) | Classifier acc ↑ | Nearest-ref CD ↓ |
|---|---|---|---|---|---|---|---|
| DiT adaLN-Zero | x | 15.19M | 0.0105 ± 0.0002 | 0.596 ± 0.012 | 0.504 ± 0.009 | 0.856 ± 0.004 | 0.0107 ± 0.0001 |
| DiT adaLN-Zero | v | 15.19M | 0.0105 ± 0.0002 | 0.603 ± 0.014 | 0.500 ± 0.010 | 0.935 ± 0.008 | 0.0108 ± 0.0001 |
| DiT adaLN-Zero | eps | 15.19M | 0.0112 ± 0.0003 | 0.596 ± 0.013 | 0.512 ± 0.010 | 0.831 ± 0.006 | 0.0127 ± 0.0009 |
| PTv3 adaLN-Zero | x | 15.94M | 0.0102 ± 0.0001 | 0.597 ± 0.008 | 0.496 ± 0.010 | 0.956 ± 0.006 | 0.0103 ± 0.0001 |
| PTv3 adaLN-Zero | v | 15.94M | 0.0105 ± 0.0002 | 0.595 ± 0.012 | 0.499 ± 0.011 | 0.945 ± 0.004 | 0.0108 ± 0.0001 |
| PTv3 adaLN-Zero | eps | 15.94M | 0.0108 ± 0.0003 | 0.595 ± 0.008 | 0.498 ± 0.008 | 0.908 ± 0.005 | 0.0242 ± 0.0074 |
| *Real vs real* | | | *0.0099* | *0.593* | *0.493* | *1.000* | *0.0099* |

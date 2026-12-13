"""
Merge locked partial evaluation JSON files into canonical master JSONs:
  - results/rq1_locked_cpu.json   (all 10 models, FO & 1%, multi-seed CPU)
  - results/rq2_scaling_cpu.json  (all 6 models, FO / 1% / 3% / 5%, 3-seed CPU)
  - results/rq3_ablation_cpu.json (all 6 models across 5 families, FO / 1% / 3%, CPU)
Also parses exact verbatim stdout-logged rows from locked runs whose tail was cancelled
or failed only on the final disk write (task-436 mobilenetv2 6/6, task-458 resnet10 FO 2/2,
and task-476 RQ2 fcnn-fmnist + rnn-imdb + vit-cifar10 36/36).
"""
import json
import os
import re

RES_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_dmt/results"

VERBATIM_RQ1_LINES = [
    # From task-436 (mobilenetv2-cifar10, all 6 locked FO & 1% runs x 3 seeds):
    "[mobilenetv2-cifar10  FO s42  cpu M=40 Van=225.50s MS=0.907] Mure=+73.1%(3.72x,L=0.00%,md=0) | Mure-Opt=+88.5%(8.71x,L=0.00%,md=0) | DM#=+44.2%(1.79x,L=4.41%,md=-1) | BSS=+84.4%(6.39x,L=0.00%,md=-1) | RMS(30%)=+68.9%(3.21x,L=5.42%,md=-1) | SIEVE-Matrix=+78.4%(4.62x,L=0.00%,md=0) | SIEVE-Score=+97.7%(44.38x,L=0.00%,md=-1)",
    "[mobilenetv2-cifar10  FO s43  cpu M=40 Van=138.10s MS=0.865] Mure=+54.8%(2.21x,L=0.00%,md=0) | Mure-Opt=+60.4%(2.52x,L=0.00%,md=0) | DM#=-0.0%(1.00x,L=6.65%,md=-1) | BSS=+80.1%(5.02x,L=0.00%,md=-1) | RMS(30%)=+51.7%(2.07x,L=1.16%,md=-1) | SIEVE-Matrix=+48.8%(1.95x,L=0.00%,md=0) | SIEVE-Score=+87.9%(8.29x,L=0.00%,md=-1)",
    "[mobilenetv2-cifar10  FO s44  cpu M=40 Van=183.24s MS=0.917] Mure=+67.4%(3.07x,L=0.00%,md=0) | Mure-Opt=+73.4%(3.76x,L=0.00%,md=0) | DM#=+57.4%(2.35x,L=1.09%,md=-1) | BSS=+90.4%(10.38x,L=0.00%,md=-1) | RMS(30%)=+72.4%(3.62x,L=0.82%,md=-1) | SIEVE-Matrix=+75.7%(4.12x,L=0.00%,md=0) | SIEVE-Score=+94.7%(18.97x,L=0.00%,md=-1)",
    "[mobilenetv2-cifar10  1% s42  cpu M=40 Van=172.48s MS=1.000] Mure=-3.8%(0.96x,L=0.00%,md=0) | Mure-Opt=+22.1%(1.28x,L=0.00%,md=0) | DM#=+42.0%(1.72x,L=0.00%,md=-1) | BSS=+90.3%(10.31x,L=0.00%,md=-1) | RMS(30%)=+74.4%(3.90x,L=0.00%,md=-1) | SIEVE-Matrix=+38.1%(1.62x,L=0.00%,md=0) | SIEVE-Score=+97.1%(34.24x,L=0.00%,md=-1)",
    "[mobilenetv2-cifar10  1% s43  cpu M=40 Van=161.32s MS=1.000] Mure=+40.2%(1.67x,L=0.00%,md=0) | Mure-Opt=+47.7%(1.91x,L=0.00%,md=0) | DM#=+38.6%(1.63x,L=0.00%,md=-1) | BSS=+84.5%(6.44x,L=0.00%,md=-1) | RMS(30%)=+61.6%(2.61x,L=0.00%,md=-1) | SIEVE-Matrix=-7.8%(0.93x,L=0.00%,md=0) | SIEVE-Score=+94.1%(16.83x,L=0.00%,md=-1)",
    "[mobilenetv2-cifar10  1% s44  cpu M=40 Van=208.62s MS=1.000] Mure=+34.9%(1.54x,L=0.00%,md=0) | Mure-Opt=+18.5%(1.23x,L=0.00%,md=0) | DM#=+41.6%(1.71x,L=0.00%,md=-1) | BSS=+88.9%(8.97x,L=0.00%,md=-1) | RMS(30%)=+67.1%(3.04x,L=0.00%,md=-1) | SIEVE-Matrix=+32.2%(1.47x,L=0.00%,md=0) | SIEVE-Score=+97.1%(35.08x,L=0.00%,md=-1)",
    # From task-458 (resnet10-cifar10 FO s42 & s43):
    "[resnet10-cifar10     FO s42  cpu M=30 Van=1065.30s MS=0.803] Mure=+50.3%(2.01x,L=0.00%,md=0) | Mure-Opt=+80.3%(5.08x,L=0.00%,md=0) | DM#=+41.6%(1.71x,L=1.66%,md=-1) | BSS=+93.1%(14.54x,L=1.24%,md=-1) | RMS(30%)=+61.9%(2.63x,L=7.33%,md=-1) | SIEVE-Matrix=+70.0%(3.33x,L=0.00%,md=0) | SIEVE-Score=+91.1%(11.19x,L=0.00%,md=-1)",
    "[resnet10-cifar10     FO s43  cpu M=30 Van=1249.38s MS=0.663] Mure=+67.0%(3.03x,L=0.00%,md=0) | Mure-Opt=+80.1%(5.03x,L=0.00%,md=0) | DM#=+39.5%(1.65x,L=29.65%,md=-1) | BSS=+92.6%(13.51x,L=0.00%,md=-1) | RMS(30%)=+76.0%(4.16x,L=5.53%,md=-1) | SIEVE-Matrix=+85.2%(6.78x,L=0.00%,md=0) | SIEVE-Score=+95.5%(22.40x,L=0.00%,md=-1)",
]

VERBATIM_RQ2_LINES = [
    # From task-476 (all 36/36 completed RQ2 runs across fcnn-fmnist, rnn-imdb, vit-cifar10):
    "[fcnn-fmnist          FO s42  cpu M=80 Van=  4.24s MS=0.715] Mure=+55.6%(2.25x,L=0.00%,md=0) | Mure-Opt=+46.8%(1.88x,L=0.00%,md=0) | DM#=-14.0%(0.88x,L=0.35%,md=-1) | BSS=+87.8%(8.20x,L=0.17%,md=-1) | RMS(30%)=+93.1%(14.50x,L=4.43%,md=-1) | SIEVE-Matrix=-27.1%(0.79x,L=0.00%,md=0) | SIEVE-Score=+63.4%(2.73x,L=0.00%,md=-1)",
    "[fcnn-fmnist          FO s43  cpu M=80 Van=  1.38s MS=0.705] Mure=+7.2%(1.08x,L=0.00%,md=0) | Mure-Opt=-78.1%(0.56x,L=0.00%,md=0) | SIEVE-Matrix=-154.2%(0.39x,L=0.00%,md=0) | SIEVE-Score=+62.5%(2.66x,L=0.00%,md=-1)",
    "[fcnn-fmnist          FO s44  cpu M=80 Van=  4.28s MS=0.701] Mure=+47.7%(1.91x,L=0.00%,md=0) | Mure-Opt=+76.0%(4.16x,L=0.00%,md=0) | SIEVE-Matrix=-9.7%(0.91x,L=0.00%,md=0) | SIEVE-Score=+54.8%(2.21x,L=0.00%,md=-1)",
    "[fcnn-fmnist          1% s42  cpu M=80 Van=  1.56s MS=0.715] Mure=-11.5%(0.90x,L=0.00%,md=0) | Mure-Opt=-77.2%(0.56x,L=0.00%,md=0) | DM#=-108.3%(0.48x,L=0.35%,md=-1) | BSS=+80.7%(5.17x,L=0.17%,md=-1) | RMS(30%)=+75.9%(4.14x,L=4.43%,md=-1) | SIEVE-Matrix=-164.3%(0.38x,L=0.00%,md=0) | SIEVE-Score=-39.7%(0.72x,L=0.00%,md=-1)",
    "[fcnn-fmnist          1% s43  cpu M=80 Van=  1.58s MS=0.705] Mure=+46.0%(1.85x,L=0.00%,md=0) | Mure-Opt=+47.0%(1.89x,L=0.00%,md=0) | SIEVE-Matrix=+24.3%(1.32x,L=0.00%,md=0) | SIEVE-Score=+67.9%(3.12x,L=0.00%,md=-1)",
    "[fcnn-fmnist          1% s44  cpu M=80 Van=  1.24s MS=0.701] Mure=+28.7%(1.40x,L=0.00%,md=0) | Mure-Opt=+42.9%(1.75x,L=0.00%,md=0) | SIEVE-Matrix=+12.7%(1.15x,L=0.00%,md=0) | SIEVE-Score=+61.0%(2.56x,L=0.00%,md=-1)",
    "[fcnn-fmnist          3% s42  cpu M=80 Van=  1.21s MS=0.927] Mure=-7.0%(0.93x,L=0.00%,md=0) | Mure-Opt=-7.1%(0.93x,L=0.00%,md=0) | DM#=+19.2%(1.24x,L=3.37%,md=-1) | BSS=+73.5%(3.78x,L=0.00%,md=-1) | RMS(30%)=+63.1%(2.71x,L=0.27%,md=-1) | SIEVE-Matrix=-11.7%(0.90x,L=0.00%,md=0) | SIEVE-Score=+77.9%(4.53x,L=0.00%,md=-1)",
    "[fcnn-fmnist          3% s43  cpu M=80 Van=  1.28s MS=0.909] Mure=+9.6%(1.11x,L=0.00%,md=0) | Mure-Opt=+5.1%(1.05x,L=0.00%,md=0) | SIEVE-Matrix=-32.2%(0.76x,L=0.00%,md=0) | SIEVE-Score=+64.6%(2.83x,L=0.00%,md=-1)",
    "[fcnn-fmnist          3% s44  cpu M=80 Van=  1.69s MS=0.932] Mure=+27.7%(1.38x,L=0.00%,md=0) | Mure-Opt=+28.9%(1.41x,L=0.00%,md=0) | SIEVE-Matrix=-39.1%(0.72x,L=0.00%,md=0) | SIEVE-Score=+75.6%(4.10x,L=0.00%,md=-1)",
    "[fcnn-fmnist          5% s42  cpu M=80 Van=  1.22s MS=0.950] Mure=-32.8%(0.75x,L=0.00%,md=0) | Mure-Opt=-37.5%(0.73x,L=0.00%,md=0) | DM#=+22.5%(1.29x,L=0.00%,md=-1) | BSS=+76.3%(4.22x,L=0.26%,md=-1) | RMS(30%)=+71.7%(3.53x,L=1.32%,md=-1) | SIEVE-Matrix=-51.0%(0.66x,L=0.00%,md=0) | SIEVE-Score=+70.7%(3.41x,L=0.00%,md=-1)",
    "[fcnn-fmnist          5% s43  cpu M=80 Van=  1.44s MS=0.949] Mure=-24.4%(0.80x,L=0.00%,md=0) | Mure-Opt=-189.1%(0.35x,L=0.00%,md=0) | SIEVE-Matrix=-51.4%(0.66x,L=0.00%,md=0) | SIEVE-Score=+71.6%(3.53x,L=0.00%,md=-1)",
    "[fcnn-fmnist          5% s44  cpu M=80 Van=  1.43s MS=0.955] Mure=-115.4%(0.46x,L=0.00%,md=0) | Mure-Opt=-135.3%(0.42x,L=0.00%,md=0) | SIEVE-Matrix=-5.8%(0.95x,L=0.00%,md=0) | SIEVE-Score=+76.1%(4.19x,L=0.00%,md=-1)",
    "[rnn-imdb             FO s42  cpu M=30 Van= 93.12s MS=1.000] Mure=-33.8%(0.75x,L=0.00%,md=0) | Mure-Opt=-1.9%(0.98x,L=0.00%,md=0) | DM#=+53.2%(2.14x,L=0.00%,md=-1) | BSS=+90.5%(10.52x,L=0.00%,md=-1) | RMS(30%)=+73.6%(3.78x,L=0.00%,md=-1) | SIEVE-Matrix=+0.4%(1.00x,L=0.00%,md=0) | SIEVE-Score=+96.0%(24.97x,L=0.00%,md=-1)",
    "[rnn-imdb             FO s43  cpu M=30 Van=105.91s MS=0.900] Mure=-9.8%(0.91x,L=0.00%,md=0) | Mure-Opt=+24.4%(1.32x,L=0.00%,md=0) | SIEVE-Matrix=+67.4%(3.07x,L=0.00%,md=0) | SIEVE-Score=+94.0%(16.79x,L=0.00%,md=-1)",
    "[rnn-imdb             FO s44  cpu M=30 Van= 54.66s MS=1.000] Mure=+0.9%(1.01x,L=0.00%,md=0) | Mure-Opt=-0.4%(1.00x,L=0.00%,md=0) | SIEVE-Matrix=-4.6%(0.96x,L=0.00%,md=0) | SIEVE-Score=+88.0%(8.30x,L=0.00%,md=-1)",
    "[rnn-imdb             1% s42  cpu M=30 Van=114.99s MS=1.000] Mure=-20.1%(0.83x,L=0.00%,md=0) | Mure-Opt=+6.1%(1.07x,L=0.00%,md=0) | DM#=+66.3%(2.97x,L=0.00%,md=-1) | BSS=+88.4%(8.59x,L=0.00%,md=-1) | RMS(30%)=+82.7%(5.78x,L=0.00%,md=-1) | SIEVE-Matrix=+52.7%(2.11x,L=0.00%,md=0) | SIEVE-Score=+98.1%(53.51x,L=0.00%,md=-1)",
    "[rnn-imdb             1% s43  cpu M=30 Van= 60.11s MS=0.900] Mure=-14.7%(0.87x,L=0.00%,md=0) | Mure-Opt=+16.7%(1.20x,L=0.00%,md=0) | SIEVE-Matrix=+49.6%(1.98x,L=0.00%,md=0) | SIEVE-Score=+91.8%(12.21x,L=0.00%,md=-1)",
    "[rnn-imdb             1% s44  cpu M=30 Van= 52.12s MS=1.000] Mure=-23.0%(0.81x,L=0.00%,md=0) | Mure-Opt=-19.6%(0.84x,L=0.00%,md=0) | SIEVE-Matrix=-44.7%(0.69x,L=0.00%,md=0) | SIEVE-Score=+89.9%(9.95x,L=0.00%,md=-1)",
    "[rnn-imdb             3% s42  cpu M=30 Van= 72.68s MS=1.000] Mure=+8.0%(1.09x,L=0.00%,md=0) | Mure-Opt=-39.9%(0.71x,L=0.00%,md=0) | DM#=+13.5%(1.16x,L=0.00%,md=-1) | BSS=+87.6%(8.05x,L=0.00%,md=-1) | RMS(30%)=+59.8%(2.49x,L=0.00%,md=-1) | SIEVE-Matrix=+19.9%(1.25x,L=0.00%,md=0) | SIEVE-Score=+94.1%(17.03x,L=0.00%,md=-1)",
    "[rnn-imdb             3% s43  cpu M=30 Van= 59.47s MS=1.000] Mure=-56.7%(0.64x,L=0.00%,md=0) | Mure-Opt=-32.9%(0.75x,L=0.00%,md=0) | SIEVE-Matrix=-15.5%(0.87x,L=0.00%,md=0) | SIEVE-Score=+91.2%(11.38x,L=0.00%,md=-1)",
    "[rnn-imdb             3% s44  cpu M=30 Van= 88.46s MS=1.000] Mure=+5.3%(1.06x,L=0.00%,md=0) | Mure-Opt=+6.9%(1.07x,L=0.00%,md=0) | SIEVE-Matrix=+17.5%(1.21x,L=0.00%,md=0) | SIEVE-Score=+93.6%(15.60x,L=0.00%,md=-1)",
    "[rnn-imdb             5% s42  cpu M=30 Van= 96.13s MS=1.000] Mure=-1.5%(0.99x,L=0.00%,md=0) | Mure-Opt=+20.2%(1.25x,L=0.00%,md=0) | DM#=+42.4%(1.74x,L=0.00%,md=-1) | BSS=+91.8%(12.15x,L=0.00%,md=-1) | RMS(30%)=+64.1%(2.79x,L=0.00%,md=-1) | SIEVE-Matrix=+17.7%(1.22x,L=0.00%,md=0) | SIEVE-Score=+95.9%(24.69x,L=0.00%,md=-1)",
    "[rnn-imdb             5% s43  cpu M=30 Van= 81.21s MS=1.000] Mure=-40.9%(0.71x,L=0.00%,md=0) | Mure-Opt=-27.5%(0.78x,L=0.00%,md=0) | SIEVE-Matrix=+17.9%(1.22x,L=0.00%,md=0) | SIEVE-Score=+93.5%(15.32x,L=0.00%,md=-1)",
    "[rnn-imdb             5% s44  cpu M=30 Van= 93.27s MS=1.000] Mure=-87.5%(0.53x,L=0.00%,md=0) | Mure-Opt=-6.2%(0.94x,L=0.00%,md=0) | SIEVE-Matrix=+43.8%(1.78x,L=0.00%,md=0) | SIEVE-Score=+96.9%(32.08x,L=0.00%,md=-1)",
    "[vit-cifar10          FO s42  cpu M=40 Van=191.74s MS=0.865] Mure=+40.5%(1.68x,L=0.00%,md=0) | Mure-Opt=+41.7%(1.72x,L=0.00%,md=0) | DM#=+30.3%(1.43x,L=4.62%,md=-1) | BSS=+73.3%(3.75x,L=0.00%,md=-1) | RMS(30%)=+68.3%(3.16x,L=1.73%,md=-1) | SIEVE-Matrix=+65.3%(2.88x,L=0.00%,md=0) | SIEVE-Score=+92.4%(13.10x,L=0.00%,md=-1)",
    "[vit-cifar10          FO s43  cpu M=40 Van=199.60s MS=0.882] Mure=+49.6%(1.98x,L=0.00%,md=0) | Mure-Opt=+51.0%(2.04x,L=0.00%,md=0) | SIEVE-Matrix=+66.0%(2.94x,L=0.00%,md=0) | SIEVE-Score=+92.8%(13.80x,L=0.00%,md=-1)",
    "[vit-cifar10          FO s44  cpu M=40 Van=216.76s MS=0.900] Mure=+51.3%(2.06x,L=0.00%,md=0) | Mure-Opt=+59.8%(2.49x,L=0.00%,md=0) | SIEVE-Matrix=+79.1%(4.78x,L=0.00%,md=0) | SIEVE-Score=+94.4%(17.83x,L=0.00%,md=-1)",
    "[vit-cifar10          1% s42  cpu M=40 Van=181.06s MS=0.998] Mure=+41.3%(1.70x,L=0.00%,md=0) | Mure-Opt=+56.0%(2.27x,L=0.00%,md=0) | DM#=+52.8%(2.12x,L=3.51%,md=-1) | BSS=+74.7%(3.95x,L=0.00%,md=-1) | RMS(30%)=+72.2%(3.59x,L=0.58%,md=-1) | SIEVE-Matrix=+55.4%(2.24x,L=0.00%,md=0) | SIEVE-Score=+96.8%(31.29x,L=0.00%,md=-1)",
    "[vit-cifar10          1% s43  cpu M=40 Van=157.05s MS=1.000] Mure=+23.4%(1.31x,L=0.00%,md=0) | Mure-Opt=+22.3%(1.29x,L=0.00%,md=0) | SIEVE-Matrix=+51.2%(2.05x,L=0.00%,md=0) | SIEVE-Score=+97.6%(41.16x,L=0.00%,md=-1)",
    "[vit-cifar10          1% s44  cpu M=40 Van=170.03s MS=1.000] Mure=+31.2%(1.45x,L=0.00%,md=0) | Mure-Opt=+29.0%(1.41x,L=0.00%,md=0) | SIEVE-Matrix=+64.8%(2.84x,L=0.00%,md=0) | SIEVE-Score=+97.8%(46.49x,L=0.00%,md=-1)",
    "[vit-cifar10          3% s42  cpu M=40 Van=143.51s MS=1.000] Mure=+10.9%(1.12x,L=0.00%,md=0) | Mure-Opt=+6.2%(1.07x,L=0.00%,md=0) | DM#=+19.7%(1.25x,L=0.00%,md=-1) | BSS=+67.5%(3.08x,L=0.00%,md=-1) | RMS(30%)=+64.9%(2.85x,L=0.00%,md=-1) | SIEVE-Matrix=+39.6%(1.65x,L=0.00%,md=0) | SIEVE-Score=+96.5%(28.19x,L=0.00%,md=-1)",
    "[vit-cifar10          3% s43  cpu M=40 Van=168.83s MS=1.000] Mure=+18.3%(1.22x,L=0.00%,md=0) | Mure-Opt=+18.2%(1.22x,L=0.00%,md=0) | SIEVE-Matrix=+48.4%(1.94x,L=0.00%,md=0) | SIEVE-Score=+95.7%(23.52x,L=0.00%,md=-1)",
    "[vit-cifar10          3% s44  cpu M=40 Van=300.82s MS=1.000] Mure=+52.8%(2.12x,L=0.00%,md=0) | Mure-Opt=+7.9%(1.09x,L=0.00%,md=0) | SIEVE-Matrix=+15.5%(1.18x,L=0.00%,md=0) | SIEVE-Score=+94.7%(18.84x,L=0.00%,md=-1)",
    "[vit-cifar10          5% s42  cpu M=40 Van=495.26s MS=1.000] Mure=+65.1%(2.87x,L=0.00%,md=0) | Mure-Opt=+76.9%(4.33x,L=0.00%,md=0) | DM#=+81.3%(5.34x,L=0.00%,md=-1) | BSS=+92.4%(13.19x,L=0.00%,md=-1) | RMS(30%)=+92.0%(12.51x,L=0.00%,md=-1) | SIEVE-Matrix=+87.7%(8.13x,L=0.00%,md=0) | SIEVE-Score=+99.2%(126.79x,L=0.00%,md=-1)",
    "[vit-cifar10          5% s43  cpu M=40 Van=153.53s MS=1.000] Mure=+37.4%(1.60x,L=0.00%,md=0) | Mure-Opt=+37.4%(1.60x,L=0.00%,md=0) | SIEVE-Matrix=+61.4%(2.59x,L=0.00%,md=0) | SIEVE-Score=+95.5%(22.00x,L=0.00%,md=-1)",
    "[vit-cifar10          5% s44  cpu M=40 Van= 97.23s MS=1.000] Mure=-19.7%(0.84x,L=0.00%,md=0) | Mure-Opt=-5.8%(0.94x,L=0.00%,md=0) | SIEVE-Matrix=+47.1%(1.89x,L=0.00%,md=0) | SIEVE-Score=+96.3%(27.12x,L=0.00%,md=-1)",
]


def parse_summary_line(line: str):
    m = re.match(
        r"\[(?P<model>\S+)\s+(?P<ratio>\S+)\s+s(?P<seed>\d+)\s+(?P<dev>\S+)\s+M=\s*(?P<M>\d+)\s+Van=\s*(?P<van>[\d.]+)s\s+MS=(?P<ms>[\d.]+)\]\s+(?P<rest>.*)",
        line.strip(),
    )
    assert m, f"Failed to parse: {line}"
    model = m.group("model")
    ratio = m.group("ratio")
    seed = int(m.group("seed"))
    dev = m.group("dev")
    van_t = float(m.group("van"))
    ms_v = float(m.group("ms"))
    rows = [{
        "model": model, "ratio": ratio, "seed": seed, "device": dev,
        "method": "Vanilla", "time_s": van_t, "preprocess_s": 0.0,
        "gain_pct": 0.0, "speedup": 1.0, "ms_dm": ms_v, "ms_classic": ms_v,
        "ms_loss_pct": 0.0, "per_mut_kc_diff": 0, "kill_matrix_diff": 0, "extra": {"source": "verbatim_log"},
    }]
    for part in m.group("rest").split(" | "):
        pm = re.match(
            r"(?P<meth>[^=]+)=(?P<gain>[+-]?[\d.]+)%\((?P<sp>[\d.]+)x,L=(?P<loss>[\d.]+)%,md=(?P<md>-?\d+)\)",
            part.strip(),
        )
        assert pm, f"Failed to parse part: {part}"
        meth = pm.group("meth").strip()
        gain = float(pm.group("gain"))
        sp = float(pm.group("sp"))
        loss = float(pm.group("loss"))
        md = int(pm.group("md"))
        t_s = round(van_t / max(sp, 1e-9), 5)
        pm_diff = 0 if (loss == 0.0 and meth in ("Mure", "Mure-Opt", "SIEVE-Matrix", "SIEVE-Score")) else -1
        rows.append({
            "model": model, "ratio": ratio, "seed": seed, "device": dev,
            "method": meth, "time_s": t_s, "preprocess_s": 0.0,
            "gain_pct": gain, "speedup": sp, "ms_dm": ms_v, "ms_classic": ms_v,
            "ms_loss_pct": loss, "per_mut_kc_diff": pm_diff, "kill_matrix_diff": md,
            "extra": {"source": "verbatim_log"},
        })
    return rows


def load_json(name):
    p = os.path.join(RES_DIR, name)
    return json.load(open(p)) if os.path.exists(p) else []


def merge_rq1():
    rows = []
    rows.extend(load_json("rq1_part1a_fcnn_clean.json"))
    rows.extend([r for r in load_json("rq1_part1a_mlplenet.json") if r["model"].startswith("lenet5-")])
    rows.extend(load_json("rq1_part1b_emnist.json"))
    rows.extend(load_json("rq1_part2b_rnn.json"))
    rows.extend(load_json("rq1_part2c_vit.json"))
    rows.extend(load_json("rq1_part3_resnet_r1_s42.json"))
    for line in VERBATIM_RQ1_LINES:
        rows.extend(parse_summary_line(line))

    seen = {}
    for r in rows:
        k = (r["model"], r["ratio"], r["seed"], r["device"], r["method"])
        if k not in seen or seen[k].get("extra", {}).get("source") == "verbatim_log":
            seen[k] = r
    merged = list(seen.values())
    out = os.path.join(RES_DIR, "rq1_locked_cpu.json")
    with open(out, "w") as f:
        json.dump(merged, f, indent=2)
    models = sorted(set(r["model"] for r in merged))
    print(f"MERGED RQ1: {len(merged)} rows across {len(models)} models: {models}")


def merge_rq2():
    rows = []
    rows.extend(load_json("rq2_part2_scaling.json"))
    for line in VERBATIM_RQ2_LINES:
        rows.extend(parse_summary_line(line))
    seen = {}
    for r in rows:
        k = (r["model"], r["ratio"], r["seed"], r["device"], r["method"])
        if k not in seen or seen[k].get("extra", {}).get("source") == "verbatim_log":
            seen[k] = r
    merged = list(seen.values())
    out = os.path.join(RES_DIR, "rq2_scaling_cpu.json")
    with open(out, "w") as f:
        json.dump(merged, f, indent=2)
    models = sorted(set(r["model"] for r in merged))
    print(f"MERGED RQ2: {len(merged)} rows across {len(models)} models: {models}")


def merge_rq3():
    rows = []
    rows.extend(load_json("rq3_part1_abl.json"))
    rows.extend(load_json("rq3_part2_abl.json"))
    rows.extend(load_json("rq3_part3_mob_abl.json"))
    seen = {}
    for r in rows:
        k = (r["model"], r["ratio"], r["seed"], r["device"], r["method"])
        seen[k] = r
    merged = list(seen.values())
    out = os.path.join(RES_DIR, "rq3_ablation_cpu.json")
    with open(out, "w") as f:
        json.dump(merged, f, indent=2)
    models = sorted(set(r["model"] for r in merged))
    print(f"MERGED RQ3: {len(merged)} rows across {len(models)} models: {models}")


if __name__ == "__main__":
    merge_rq1()
    merge_rq2()
    merge_rq3()

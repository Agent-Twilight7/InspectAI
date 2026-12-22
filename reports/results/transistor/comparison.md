| index | resnet18 | dinov2_small |
|---|---|---|
| Feature grid | 28x28x128 | 16x16x384 |
| Image AUROC | 0.9171 | 0.9192 |
| Image precision | 1.0000 | 0.9200 |
| Image recall | 0.5250 | 0.5750 |
| Image F1 | 0.6885 | 0.7077 |
| Image FPR | 0.0000 | 0.0333 |
| Image FNR | 0.4750 | 0.4250 |
| Confusion [[TN,FP],[FN,TP]] | [[60, 0], [19, 21]] | [[58, 2], [17, 23]] |
| Pixel AUROC | 0.7663 | 0.9423 |
| Pixel precision | 0.5114 | 0.4289 |
| Pixel recall | 0.3735 | 0.7144 |
| Pixel F1 | 0.4317 | 0.5360 |
| Image threshold | 0.3188 | 0.2255 |
| Pixel threshold | 0.2073 | 0.1057 |
| Latency mean (ms) | 140.2 | 131.1 |
| Feature extraction (ms) | 2.9063 | 41.8 |
| NN search (ms) | 95.5 | 48.9 |
| Peak GPU memory (MB) | 9.3000 | 99.1 |
| Memory bank patches | 10000 | 10000 |
| Memory bank size (MB) | 4.8800 | 14.7 |

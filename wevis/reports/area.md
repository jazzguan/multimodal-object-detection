# CP20 后置面积重排

指标以百分数表示，差值和区间以百分点表示。无真值的类或空分辨率子集记为 —。固定既有 top-100，对归一化宽高使用 (clamp(w×h, 0.0001, 0.25)/0.25)^α，乘置信度后稳定降序。在 Test1000 上只执行固定参数推理、来源追踪及格式审计。

400 图来自 Train2000 Fold 0 的 310 个场景。每次留一场景折，以其余四折合并的 mAP 选择 α，同分取网格中首个。另列四个内折 AP 算术平均的敏感性分析。成对区间使用相同的 1,000 次整场景重抽样，种子 20。77/29 是重叠的固定配方诊断子集。400 图融合沿用历史 #40 校准缓存，外折隔离仅针对后置 α。

**vlm 外折 α**　合并 AP [0.2, 0.2, 0.2, 0.2, 0.2]；内折 AP 均值 [0.2, 0.15, 0.2, 0.25, 0.2]。

## vlm 验证

| α | map50_95 | noTri | map50 | map75 | common9 | gt_weighted | 360p | 1080p | small_ap75 | light_ap | sign_ap75 | ΔmAP | 配对 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 51.880 | 52.036 | 78.904 | 56.185 | 50.760 | 52.710 | 53.291 | 52.249 | 21.077 | 51.850 | 31.732 | 0.000 | 0.000 ~ 0.000 |
| 0.05 | 52.555 | 52.784 | 79.049 | 56.995 | 51.328 | 53.405 | 53.511 | 52.872 | 21.392 | 52.011 | 33.614 | 0.675 | 0.334 ~ 0.892 |
| 0.1 | 52.989 | 53.257 | 79.170 | 57.432 | 51.612 | 53.797 | 53.614 | 53.287 | 21.477 | 52.204 | 34.068 | 1.108 | 0.623 ~ 1.482 |
| 0.15 | 53.087 | 53.377 | 79.000 | 57.656 | 51.787 | 53.945 | 53.784 | 53.338 | 21.836 | 52.115 | 34.807 | 1.207 | 0.542 ~ 1.791 |
| 0.2 | 53.351 | 53.524 | 79.165 | 58.082 | 51.808 | 53.989 | 53.822 | 53.556 | 22.163 | 51.975 | 35.093 | 1.470 | 0.571 ~ 2.081 |
| 0.25 | 53.283 | 53.449 | 78.875 | 57.932 | 51.793 | 53.962 | 53.925 | 53.478 | 22.245 | 51.860 | 35.004 | 1.402 | 0.222 ~ 2.041 |
| nested-mean | 53.172 | 53.329 | 78.991 | 57.543 | 51.608 | 53.779 | 54.001 | 53.404 | 20.524 | 51.749 | 34.615 | 1.292 | 0.284 ~ 1.972 |
| nested-pooled | 53.351 | 53.524 | 79.165 | 58.082 | 51.808 | 53.989 | 53.822 | 53.556 | 22.163 | 51.975 | 35.093 | 1.470 | 0.571 ~ 2.081 |

逐类 AP 变化（百分点）

| α | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.05 | 0.700 | 1.962 | 1.028 | 0.344 | 1.251 | 0.252 | 0.548 | 1.154 | 0.161 | 0.177 | 0.657 | -0.137 |
| 0.1 | 1.091 | 3.515 | 1.647 | 0.638 | 1.645 | 0.145 | 0.853 | 2.253 | 0.354 | 0.312 | 0.983 | -0.137 |
| 0.15 | 1.240 | 2.867 | 1.926 | 0.800 | 2.039 | -0.014 | 0.965 | 2.646 | 0.265 | 0.500 | 1.521 | -0.276 |
| 0.2 | 1.313 | 2.851 | 2.005 | 0.842 | 2.001 | -0.167 | 1.003 | 4.082 | 0.125 | 0.462 | 1.850 | 1.277 |
| 0.25 | 1.325 | 2.516 | 1.964 | 0.801 | 1.863 | -0.308 | 1.060 | 3.728 | 0.010 | 0.619 | 1.970 | 1.277 |
| nested-mean | 1.187 | 2.661 | 1.641 | 0.812 | 1.500 | -0.616 | 0.896 | 3.927 | -0.101 | 0.955 | 1.365 | 1.277 |
| nested-pooled | 1.313 | 2.851 | 2.005 | 0.842 | 2.001 | -0.167 | 1.003 | 4.082 | 0.125 | 0.462 | 1.850 | 1.277 |

**400 外折 α**　合并 AP [0.1, 0.08, 0.08, 0.1, 0.08]；内折 AP 均值 [0.1, 0.1, 0.08, 0.1, 0.08]。

## 400 验证

| α | map50_95 | noTri | map50 | map75 | common9 | gt_weighted | 360p | 1080p | small_ap75 | light_ap | sign_ap75 | ΔmAP | 配对 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 55.214 | 55.404 | 82.075 | 60.463 | 54.023 | 55.889 | 56.454 | 55.127 | 23.048 | 54.661 | 40.626 | 0.000 | 0.000 ~ 0.000 |
| 0.03 | 55.530 | 55.761 | 81.876 | 60.864 | 54.279 | 56.245 | 56.544 | 55.392 | 23.233 | 54.513 | 41.523 | 0.316 | 0.124 ~ 0.529 |
| 0.05 | 55.613 | 55.852 | 81.760 | 61.027 | 54.374 | 56.357 | 56.557 | 55.466 | 23.288 | 54.531 | 41.974 | 0.399 | 0.063 ~ 0.739 |
| 0.06 | 55.677 | 55.922 | 81.725 | 61.143 | 54.383 | 56.381 | 56.608 | 55.516 | 23.260 | 54.442 | 42.009 | 0.463 | 0.062 ~ 0.855 |
| 0.08 | 55.722 | 55.984 | 81.563 | 61.148 | 54.414 | 56.408 | 56.614 | 55.557 | 23.336 | 54.359 | 42.359 | 0.508 | 0.040 ~ 0.921 |
| 0.1 | 55.721 | 55.983 | 81.478 | 61.091 | 54.399 | 56.385 | 56.569 | 55.524 | 23.536 | 54.173 | 42.497 | 0.507 | -0.013 ~ 0.968 |
| nested-mean | 55.562 | 55.810 | 81.509 | 60.893 | 54.276 | 56.296 | 56.675 | 55.403 | 23.762 | 54.032 | 42.526 | 0.348 | -0.174 ~ 0.746 |
| nested-pooled | 55.582 | 55.831 | 81.504 | 60.883 | 54.279 | 56.303 | 56.675 | 55.432 | 23.357 | 54.132 | 42.549 | 0.367 | -0.070 ~ 0.776 |

逐类 AP 变化（百分点）

| α | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.03 | 0.468 | 1.006 | 0.566 | 0.123 | 0.673 | -0.200 | 0.141 | 0.618 | -0.148 | 0.218 | 0.463 | -0.137 |
| 0.05 | 0.588 | 0.759 | 0.753 | 0.098 | 0.926 | -0.166 | 0.210 | 1.017 | -0.130 | 0.141 | 0.732 | -0.137 |
| 0.06 | 0.635 | 0.790 | 0.809 | 0.127 | 0.896 | -0.171 | 0.196 | 1.665 | -0.219 | 0.067 | 0.897 | -0.137 |
| 0.08 | 0.682 | 0.550 | 0.885 | 0.151 | 0.915 | -0.193 | 0.150 | 2.313 | -0.302 | 0.181 | 1.045 | -0.284 |
| 0.1 | 0.669 | 0.197 | 0.882 | 0.124 | 0.945 | -0.321 | 0.187 | 2.791 | -0.488 | 0.343 | 1.035 | -0.284 |
| nested-mean | 0.577 | 0.620 | 0.739 | 0.146 | 1.337 | -0.520 | 0.147 | 1.569 | -0.629 | -0.105 | 0.580 | -0.284 |
| nested-pooled | 0.593 | 0.620 | 0.722 | 0.168 | 1.152 | -0.608 | 0.178 | 1.771 | -0.530 | 0.073 | 0.553 | -0.284 |

## 77 验证

| α | map50_95 | noTri | map50 | map75 | common9 | gt_weighted | 360p | 1080p | small_ap75 | light_ap | sign_ap75 | ΔmAP | 配对 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 60.907 | 59.657 | 87.933 | 66.576 | 58.816 | 56.691 | 61.451 | 61.484 | 32.868 | 58.362 | 50.624 | 0.000 | 0.000 ~ 0.000 |
| 0.03 | 61.279 | 60.067 | 88.047 | 66.829 | 59.216 | 57.097 | 61.451 | 61.839 | 32.880 | 58.125 | 50.231 | 0.372 | 0.097 ~ 0.749 |
| 0.05 | 61.569 | 60.385 | 87.995 | 67.247 | 59.570 | 57.239 | 61.583 | 62.042 | 32.886 | 57.970 | 50.904 | 0.662 | 0.174 ~ 1.204 |
| 0.06 | 61.625 | 60.447 | 87.996 | 67.322 | 59.639 | 57.307 | 61.630 | 62.104 | 32.914 | 57.973 | 51.057 | 0.718 | 0.211 ~ 1.277 |
| 0.08 | 61.564 | 60.381 | 87.878 | 67.280 | 59.565 | 57.274 | 61.710 | 62.030 | 32.918 | 57.652 | 50.730 | 0.658 | 0.130 ~ 1.266 |

逐类 AP 变化（百分点）

| α | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.000 | — | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.03 | 0.452 | — | 0.841 | 0.379 | 0.197 | 1.086 | -0.013 | 0.495 | -0.238 | 0.617 | 0.281 | 0.000 |
| 0.05 | 0.555 | — | 1.065 | 0.311 | 0.599 | 1.637 | -0.033 | 0.495 | -0.393 | 2.205 | 0.842 | 0.000 |
| 0.06 | 0.610 | — | 1.158 | 0.360 | 0.670 | 2.050 | -0.101 | 0.495 | -0.389 | 2.205 | 0.842 | 0.000 |
| 0.08 | 0.619 | — | 1.262 | 0.506 | 0.131 | 2.190 | -0.114 | 0.495 | -0.711 | 2.016 | 0.842 | 0.000 |

## 29 验证

| α | map50_95 | noTri | map50 | map75 | common9 | gt_weighted | 360p | 1080p | small_ap75 | light_ap | sign_ap75 | ΔmAP | 配对 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 62.065 | 62.065 | 83.159 | 67.805 | 58.574 | 56.871 | — | 62.065 | 34.197 | 46.484 | 55.283 | 0.000 | 0.000 ~ 0.000 |
| 0.03 | 62.166 | 62.166 | 83.492 | 67.720 | 58.687 | 57.065 | — | 62.166 | 34.253 | 45.231 | 55.151 | 0.101 | -0.344 ~ 0.708 |
| 0.05 | 62.465 | 62.465 | 83.734 | 67.894 | 59.024 | 57.151 | — | 62.465 | 34.266 | 44.427 | 57.548 | 0.400 | -0.349 ~ 1.649 |
| 0.06 | 62.553 | 62.553 | 83.810 | 67.954 | 59.122 | 57.217 | — | 62.553 | 34.267 | 44.941 | 57.548 | 0.487 | -0.296 ~ 1.662 |
| 0.08 | 62.391 | 62.391 | 83.640 | 67.697 | 58.939 | 57.075 | — | 62.391 | 34.278 | 43.151 | 57.512 | 0.325 | -0.529 ~ 1.556 |

逐类 AP 变化（百分点）

| α | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.000 | — | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | — | — |
| 0.03 | 0.442 | — | 0.327 | 0.361 | -0.225 | 0.393 | 0.067 | 0.000 | -1.253 | 0.792 | — | — |
| 0.05 | 0.406 | — | 0.337 | 0.297 | 2.694 | 1.086 | 0.044 | 0.000 | -2.057 | 0.792 | — | — |
| 0.06 | 0.393 | — | 0.404 | 0.501 | 2.694 | 1.110 | 0.036 | 0.000 | -1.543 | 0.792 | — | — |
| 0.08 | 0.351 | — | 0.535 | 0.875 | 2.669 | 1.122 | -0.085 | 0.000 | -3.333 | 0.792 | — | — |

**36 外折 α**　合并 AP [0.05, 0.05, 0.05, 0.03, 0.03]；内折 AP 均值 [0.03, 0.05, 0.03, 0.03, 0.03]。

## 36 验证

| α | map50_95 | noTri | map50 | map75 | common9 | gt_weighted | 360p | 1080p | small_ap75 | light_ap | sign_ap75 | ΔmAP | 配对 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 55.615 | 56.086 | 81.952 | 60.553 | 54.748 | 56.454 | 56.913 | 55.376 | 23.731 | 54.536 | 43.484 | 0.000 | 0.000 ~ 0.000 |
| 0.03 | 55.753 | 56.258 | 81.775 | 60.679 | 54.930 | 56.720 | 56.959 | 55.488 | 23.769 | 54.422 | 44.245 | 0.138 | -0.079 ~ 0.295 |
| 0.05 | 55.894 | 56.224 | 81.855 | 60.891 | 54.906 | 56.739 | 56.975 | 55.627 | 23.846 | 54.289 | 44.066 | 0.279 | -0.103 ~ 0.560 |
| 0.06 | 55.870 | 56.198 | 81.813 | 60.870 | 54.903 | 56.730 | 57.082 | 55.587 | 23.901 | 54.215 | 44.135 | 0.255 | -0.175 ~ 0.563 |
| 0.08 | 55.796 | 56.117 | 81.630 | 60.853 | 54.861 | 56.685 | 57.056 | 55.516 | 23.961 | 54.111 | 44.516 | 0.181 | -0.339 ~ 0.527 |
| 0.1 | 55.697 | 56.039 | 81.501 | 60.776 | 54.814 | 56.636 | 57.036 | 55.412 | 24.085 | 54.005 | 44.350 | 0.082 | -0.496 ~ 0.479 |
| nested-mean | 55.655 | 56.150 | 81.723 | 60.576 | 54.890 | 56.661 | 56.959 | 55.417 | 23.314 | 54.169 | 44.554 | 0.039 | -0.232 ~ 0.294 |
| nested-pooled | 55.663 | 56.159 | 81.661 | 60.628 | 54.847 | 56.684 | 56.689 | 55.459 | 23.835 | 54.348 | 44.323 | 0.047 | -0.177 ~ 0.302 |

逐类 AP 变化（百分点）

| α | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.03 | 0.362 | 0.001 | 0.412 | 0.153 | 0.567 | -0.119 | 0.144 | 0.248 | -0.114 | -0.061 | 0.292 | -0.233 |
| 0.05 | 0.442 | -0.366 | 0.494 | 0.124 | 0.439 | -0.233 | 0.097 | 0.464 | -0.247 | -0.103 | 0.406 | 1.827 |
| 0.06 | 0.438 | -0.625 | 0.511 | 0.102 | 0.500 | -0.227 | 0.053 | 0.460 | -0.321 | -0.132 | 0.468 | 1.827 |
| 0.08 | 0.401 | -0.958 | 0.483 | 0.092 | 0.640 | -0.431 | -0.000 | 0.282 | -0.425 | -0.250 | 0.507 | 1.827 |
| 0.1 | 0.374 | -1.261 | 0.446 | 0.110 | 0.412 | -0.386 | -0.037 | 0.153 | -0.532 | -0.326 | 0.528 | 1.498 |
| nested-mean | 0.297 | -0.035 | 0.398 | 0.058 | 0.855 | 0.069 | -0.006 | -0.538 | -0.368 | -0.309 | 0.280 | -0.233 |
| nested-pooled | 0.410 | -0.031 | 0.364 | 0.098 | 0.520 | 0.202 | -0.168 | -0.061 | -0.188 | -0.486 | 0.141 | -0.233 |

## cp18 验证

| α | map50_95 | noTri | map50 | map75 | common9 | gt_weighted | 360p | 1080p | small_ap75 | light_ap | sign_ap75 | ΔmAP | 配对 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 51.678 | 52.232 | 76.963 | 55.985 | 52.112 | 54.459 | 55.542 | 51.769 | 18.842 | 46.113 | 48.378 | 0.000 | 0.000 ~ 0.000 |
| 0.05 | 51.280 | 51.798 | 76.467 | 55.296 | 51.638 | 54.135 | 55.307 | 51.370 | 19.057 | 46.001 | 48.171 | -0.398 | -0.783 ~ -0.070 |
| 0.1 | 50.782 | 51.255 | 75.998 | 54.765 | 51.201 | 53.768 | 55.209 | 50.914 | 19.389 | 45.732 | 47.384 | -0.896 | -1.488 ~ -0.377 |
| 0.15 | 50.189 | 50.608 | 75.230 | 54.078 | 50.774 | 53.370 | 55.126 | 50.331 | 19.356 | 45.344 | 46.223 | -1.488 | -2.360 ~ -0.828 |
| 0.2 | 49.761 | 50.141 | 74.611 | 53.619 | 50.385 | 52.951 | 55.024 | 49.886 | 19.430 | 44.815 | 44.751 | -1.916 | -2.778 ~ -1.193 |
| 0.25 | 49.105 | 49.426 | 73.664 | 52.804 | 49.930 | 52.489 | 54.973 | 49.234 | 19.403 | 44.182 | 43.221 | -2.572 | -3.600 ~ -1.650 |

逐类 AP 变化（百分点）

| α | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.05 | -0.172 | -0.384 | -0.362 | -1.363 | -0.279 | -0.585 | -0.441 | -0.126 | -0.113 | -0.650 | -0.301 | 0.000 |
| 0.1 | -0.384 | -1.655 | -0.846 | -2.304 | -1.001 | -0.849 | -0.760 | -0.896 | -0.382 | -0.751 | -0.918 | 0.000 |
| 0.15 | -0.625 | -3.176 | -1.326 | -2.494 | -2.122 | -1.767 | -0.953 | -2.649 | -0.770 | -0.962 | -1.016 | 0.000 |
| 0.2 | -0.921 | -4.641 | -1.819 | -2.689 | -3.500 | -2.230 | -1.208 | -2.814 | -1.298 | -0.915 | -0.961 | 0.000 |
| 0.25 | -1.226 | -7.315 | -2.314 | -2.969 | -4.828 | -2.742 | -1.477 | -3.911 | -1.931 | -1.171 | -0.981 | 0.000 |

## 两路候选对 #36

| 输入 | 嵌套 ΔmAP | 配对 95% CI | 达到发布条件 |
|---|---|---|---|
| 400 | -0.034 | -0.740 ~ 0.423 | False |
| 36 | 0.047 | -0.177 ~ 0.302 | False |

## 选型与机理

纯 VLM 合并 AP 选型五折一致。#40 两路的外折中位数为 0.08。0.05 在 400/77/29 图上均取得正增益，0.06 在三组上有更高的点估计，但 400 图 AP50、light AP 回撤更多。按预设保护条件审计 0.05。29 图配对区间跨零。CP18a 使用已归档 cut=0.03、跨类抑制和 top-100，与纯 VLM 呈相反趋势。这些排序结果与置信度缺少定位质量信息的解释一致；损失函数的因果作用未单独隔离。

## cp20j Test1000

328697 bytes　SHA-256 `a81755167a160f38455539b2577fc7051712d7931081d55ed7a4253afe9da16a`

| G1_size_format | G2_scores | G3_rare | G4_tests | G5_validation | G6_identity |
| --- | --- | --- | --- | --- | --- |
| True | True | True | True | True | True |

原包与重建包 1,000 项 TXT 逐字节一致。最终包回读核对框数、坐标多重集合与每框新分，CRC、文件名和数值范围通过。

| 分布 | boxes | max_score | mean_boxes | min_score | q50 | q90 | q99 |
|---|---|---|---|---|---|---|---|
| before | 11225 | 0.597357 | 11.225 | 0.000199 | 0.032626 | 0.2492998 | 0.36388008 |
| after | 11225 | 0.468483 | 11.225 | 6.9e-05 | 0.011961 | 0.1235574 | 0.24391588 |

新增异常单源 0。纯 VLM 来源按融合原子计；三路记录实际聚类来源，异常按历史阈值 raw VLM <0.01 且 TM <0.10 判定（同类 IoU ≥0.5）。

| 类别 | 图像 | 框序号(0起) | 旧名次 | 新名次 | 原分 | 新分 | 归一化 xywh | 实际支持 | 原始支持分 | 新增异常 |
|---|---|---|---|---|---|---|---|---|---|---|
| ball | shuming_1329_00000025 | 1 | 1 | 1 | 0.360608 | 0.100378 | [0.452323, 0.580747, 0.015304, 0.027299] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| ball | shuming_1304_00000027 | 1 | 2 | 2 | 0.341398 | 0.099973 | [0.366169, 0.272504, 0.017285, 0.031144] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| ball | shuming_1331_00000064 | 1 | 3 | 3 | 0.330269 | 0.094618 | [0.455125, 0.604033, 0.016407, 0.029406] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| ball | shuming_1321_00000177 | 1 | 4 | 4 | 0.31551 | 0.092149 | [0.41429, 0.628477, 0.016231, 0.032733] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| ball | shuming_1324_00000234 | 1 | 5 | 5 | 0.309639 | 0.089001 | [0.391627, 0.593994, 0.016502, 0.029723] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| ball | shuming_1319_00000289 | 1 | 6 | 6 | 0.301833 | 0.083808 | [0.210461, 0.582049, 0.015307, 0.026956] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| ball | shuming_1325_00000257 | 1 | 8 | 7 | 0.277605 | 0.079326 | [0.310661, 0.633555, 0.016961, 0.028083] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| ball | shuming_1330_00000094 | 1 | 9 | 8 | 0.270656 | 0.077312 | [0.456439, 0.645551, 0.01498, 0.031737] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| ball | 000102 | 0 | 12 | 9 | 0.186146 | 0.076389 | [0.572653, 0.341755, 0.040493, 0.071852] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| ball | shuming_1316_00000137 | 2 | 7 | 10 | 0.278256 | 0.07547 | [0.343344, 0.559398, 0.014274, 0.025707] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| ball | 001706 | 6 | 11 | 11 | 0.204107 | 0.063362 | [0.319468, 0.716, 0.01968, 0.036624] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| ball | shuming_1283_00000196 | 2 | 10 | 12 | 0.215268 | 0.060743 | [0.740099, 0.419788, 0.016209, 0.027591] | sft_gray, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| ball | 001717 | 7 | 13 | 13 | 0.182682 | 0.056473 | [0.446446, 0.612665, 0.020334, 0.034709] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, wevis4_tiles | {} | False |
| ball | shuming_1309_00000294 | 1 | 14 | 14 | 0.125243 | 0.040299 | [0.207262, 0.592584, 0.021513, 0.04008] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, wevis4_cp11_tiles | {} | False |
| ball | 001756 | 1 | 15 | 15 | 0.102903 | 0.035006 | [0.347177, 0.43249, 0.021722, 0.052431] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis2_whole, vlm_cp16a_4b_1920_highres, wevis4_tiles, wevis2_tiles | {} | False |
| boat | 000988 | 3 | 11 | 1 | 0.229999 | 0.178703 | [0.460534, 0.85041, 0.269499, 0.26267] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| boat | 000717 | 1 | 8 | 2 | 0.237501 | 0.172153 | [0.45819, 0.549188, 0.211518, 0.236505] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| boat | 000730 | 4 | 3 | 3 | 0.261005 | 0.153567 | [0.793195, 0.317556, 0.147727, 0.119325] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| boat | shuming_705_00000162 | 0 | 2 | 4 | 0.306866 | 0.151897 | [0.440878, 0.579445, 0.125531, 0.059183] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| boat | 001937 | 4 | — | 5 | 0.181301 | 0.150447 | [0.283025, 0.621963, 0.56605, 0.173782] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| boat | 000712 | 1 | 5 | 6 | 0.25152 | 0.150395 | [0.547688, 0.630328, 0.152506, 0.125301] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| boat | 000728 | 4 | 6 | 7 | 0.248802 | 0.143431 | [0.605704, 0.428448, 0.137085, 0.116118] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| boat | 000725 | 4 | 7 | 8 | 0.24093 | 0.142312 | [0.561084, 0.522622, 0.131429, 0.136773] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| boat | 001293 | 7 | 13 | 9 | 0.217293 | 0.142049 | [0.404058, 0.527789, 0.162407, 0.183781] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| boat | 001298 | 2 | 9 | 10 | 0.236912 | 0.135 | [0.490625, 0.546829, 0.122758, 0.122354] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| boat | shuming_741_00000249 | 0 | 1 | 11 | 0.34597 | 0.133372 | [0.803992, 0.217777, 0.076018, 0.028] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| boat | 000006_010_00000098 | 4 | — | 12 | 0.132431 | 0.116839 | [0.200836, 0.489645, 0.401672, 0.33271] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| boat | shuming_705_00000162 | 2 | 4 | 13 | 0.255899 | 0.103447 | [0.501666, 0.518961, 0.118253, 0.022823] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, wevis4_tiles, wevis2_tiles | {} | False |
| boat | shuming_741_00000249 | 4 | 14 | 14 | 0.213767 | 0.094835 | [0.658828, 0.251211, 0.116873, 0.03676] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis2_tiles | {} | False |
| boat | 000988 | 4 | 15 | 15 | 0.185713 | 0.092245 | [0.346656, 0.78526, 0.070364, 0.107421] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| boat | 000941 | 1 | 10 | — | 0.233776 | 0.076787 | [0.86802, 0.468013, 0.039972, 0.023913] | sft_pseudocolor, sft_wevis4, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| boat | 000948 | 1 | 12 | — | 0.229814 | 0.086929 | [0.704832, 0.519016, 0.075586, 0.025612] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| garbage_can | hehe_197_000002_030_00000169 | 0 | 5 | 1 | 0.304543 | 0.304543 | [0.430768, 0.681631, 0.518354, 0.636738] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| garbage_can | hehe_198_000002_030_00000225 | 0 | 7 | 2 | 0.273017 | 0.240988 | [0.467656, 0.655162, 0.272816, 0.491024] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| garbage_can | shuming_136_00000326 | 0 | 1 | 3 | 0.441821 | 0.239438 | [0.416705, 0.40992, 0.070381, 0.166041] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| garbage_can | shuming_136_00000326 | 2 | 3 | 4 | 0.389917 | 0.22 | [0.17892, 0.507477, 0.083957, 0.170268] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| garbage_can | shuming_136_00000326 | 1 | 2 | 5 | 0.405975 | 0.214476 | [0.276496, 0.42213, 0.068734, 0.149682] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| garbage_can | 000005_004_00000001 | 4 | 13 | 6 | 0.253652 | 0.188535 | [0.939452, 0.724339, 0.121096, 0.468354] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| garbage_can | 000315 | 0 | 4 | 7 | 0.305726 | 0.180093 | [0.617466, 0.368854, 0.101487, 0.174725] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| garbage_can | hehe_188_000002_028_00000148 | 0 | 10 | 8 | 0.2616 | 0.174784 | [0.463679, 0.584439, 0.123621, 0.269255] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| garbage_can | 000318 | 0 | 8 | 9 | 0.267432 | 0.163668 | [0.858705, 0.482338, 0.113252, 0.189518] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| garbage_can | shuming_632_00000351 | 0 | 9 | 10 | 0.262192 | 0.161057 | [0.886908, 0.515624, 0.114611, 0.190774] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| garbage_can | 000319 | 0 | 14 | 11 | 0.250462 | 0.15353 | [0.800805, 0.558076, 0.113317, 0.190941] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| garbage_can | shuming_629_00000132 | 1 | 12 | 12 | 0.257919 | 0.152778 | [0.724817, 0.406775, 0.103327, 0.176447] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| garbage_can | 000316 | 0 | — | 13 | 0.248163 | 0.146251 | [0.586036, 0.372699, 0.101221, 0.17558] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| garbage_can | shuming_981_00000209 | 0 | — | 14 | 0.188221 | 0.143965 | [0.414116, 0.609052, 0.18995, 0.344539] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| garbage_can | 000013_039_00000249 | 2 | — | 15 | 0.229102 | 0.142325 | [0.746871, 0.80928, 0.093857, 0.246453] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| garbage_can | 000011_019_00000329 | 0 | 6 | — | 0.285866 | 0.14204 | [0.470273, 0.367109, 0.054951, 0.137788] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| garbage_can | 003366 | 1 | 11 | — | 0.257933 | 0.113634 | [0.684577, 0.649582, 0.047232, 0.087845] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| garbage_can | 000014_032_00000001 | 0 | 15 | — | 0.250327 | 0.130295 | [0.705574, 0.415033, 0.074954, 0.127423] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| tricycle | 001057 | 0 | 1 | 1 | 0.284031 | 0.152725 | [0.53585, 0.466043, 0.078667, 0.142846] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| tricycle | 001060 | 0 | 2 | 2 | 0.244732 | 0.133143 | [0.584956, 0.567933, 0.08122, 0.146693] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| tricycle | 000011_037_00000076 | 2 | 3 | 3 | 0.188631 | 0.124933 | [0.726524, 0.442363, 0.149116, 0.213664] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| tricycle | 000002_085_00000001 | 0 | 5 | 4 | 0.1041 | 0.1041 | [0.465987, 0.499045, 0.597473, 0.705939] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres | {} | False |
| tricycle | 000003_013_00000253 | 4 | 6 | 5 | 0.091681 | 0.091681 | [0.542823, 0.575566, 0.616579, 0.714152] | sft_wevis4, legacy_wevis4, epochs6, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| tricycle | 000011_002_00000253 | 4 | 4 | 6 | 0.104162 | 0.038853 | [0.67137, 0.232211, 0.038433, 0.046971] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles | {} | False |
| tricycle | 000011_002_00000337 | 3 | 7 | 7 | 0.071958 | 0.02657 | [0.713464, 0.262665, 0.036885, 0.04652] | sft_gray, sft_pseudocolor, legacy_gray, epochs6, wevis2_whole, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| tricycle | 001147 | 9 | 9 | 8 | 0.050138 | 0.026357 | [0.605128, 0.620904, 0.068762, 0.145954] | sft_gray, sft_pseudocolor, legacy_gray, wevis2_whole, vlm_cp16a_4b_1920_highres | {} | False |
| tricycle | 000011_002_00000169 | 4 | 8 | 9 | 0.064251 | 0.023939 | [0.815102, 0.300017, 0.038763, 0.046308] | sft_wevis4, legacy_wevis4, epochs6, vlm_cp16a_4b_1920_highres, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles | {} | False |
| tricycle | 000002_085_00000001 | 3 | 11 | 10 | 0.023495 | 0.023495 | [0.5065, 0.5895, 0.517, 0.529] | vlm_cp16a_4b_1920_mirror | {} | False |
| tricycle | shuming_59_00000105 | 6 | 10 | 11 | 0.025097 | 0.017432 | [0.905271, 0.893344, 0.189458, 0.213312] | sft_wevis4, legacy_gray, legacy_wevis4 | {} | False |
| tricycle | 000002_085_00000001 | 5 | 12 | 12 | 0.00609 | 0.005334 | [0.2835, 0.385, 0.245, 0.526] | epochs6 | {} | False |
| tricycle | 000318 | 8 | 13 | 13 | 0.003253 | 0.001819 | [0.755158, 0.491, 0.074315, 0.184] | epochs6, wevis4_whole | {} | False |
| tricycle | shuming_629_00000132 | 6 | 14 | 14 | 0.000745 | 0.000462 | [0.601, 0.3975, 0.114, 0.201] | wevis4_whole | {} | False |
| uav | shuming_795_00000006 | 0 | 2 | 1 | 0.384689 | 0.218476 | [0.109497, 0.444955, 0.120856, 0.122221] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| uav | 000241 | 1 | 3 | 2 | 0.363972 | 0.19184 | [0.648774, 0.465325, 0.108511, 0.093719] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| uav | 000221 | 0 | 1 | 3 | 0.38971 | 0.186991 | [0.366554, 0.585026, 0.068743, 0.092493] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| uav | 00000246 | 0 | — | 4 | 0.278988 | 0.168099 | [0.601803, 0.311149, 0.16042, 0.123759] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| uav | 00000492 | 0 | 15 | 5 | 0.322575 | 0.162108 | [0.491387, 0.405681, 0.109944, 0.072885] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| uav | 00000274 | 0 | 13 | 6 | 0.326275 | 0.160532 | [0.676717, 0.405688, 0.085782, 0.084031] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| uav | 00000286 | 0 | — | 7 | 0.320955 | 0.157935 | [0.684953, 0.215944, 0.092845, 0.077687] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| uav | 000240 | 1 | — | 8 | 0.302686 | 0.155239 | [0.273338, 0.48335, 0.09923, 0.0894] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| uav | 00000493 | 0 | — | 9 | 0.28993 | 0.153893 | [0.495487, 0.402591, 0.133941, 0.078642] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| uav | shuming_847_00000075 | 1 | 11 | 10 | 0.328178 | 0.153874 | [0.385127, 0.512529, 0.065787, 0.086115] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| uav | 00000270 | 0 | 14 | 11 | 0.325469 | 0.15249 | [0.406255, 0.240292, 0.082581, 0.068346] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| uav | 000198 | 0 | — | 12 | 0.263235 | 0.152057 | [0.298243, 0.866918, 0.130913, 0.12282] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| uav | 00000492 | 1 | — | 13 | 0.29826 | 0.151559 | [0.717731, 0.140758, 0.09463, 0.089504] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| uav | 00000274 | 1 | — | 14 | 0.283061 | 0.149637 | [0.426243, 0.209969, 0.108797, 0.094869] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| uav | 00000213 | 0 | — | 15 | 0.301319 | 0.147708 | [0.467319, 0.441078, 0.076902, 0.092023] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror | {} | False |
| uav | 00000173 | 0 | 4 | — | 0.350737 | 0.116725 | [0.516157, 0.514856, 0.028874, 0.035347] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles | {} | False |
| uav | 00000581 | 0 | 5 | — | 0.344668 | 0.110131 | [0.666216, 0.451289, 0.024548, 0.033921] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles | {} | False |
| uav | 00000178 | 0 | 6 | — | 0.339075 | 0.129868 | [0.482397, 0.406937, 0.043357, 0.047524] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles | {} | False |
| uav | 00000551 | 0 | 7 | — | 0.33495 | 0.104905 | [0.430822, 0.363621, 0.023961, 0.031443] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles | {} | False |
| uav | 00000222 | 0 | 8 | — | 0.334334 | 0.105045 | [0.452109, 0.54768, 0.025104, 0.030491] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles | {} | False |
| uav | 00000181 | 0 | 9 | — | 0.333019 | 0.12686 | [0.430424, 0.404312, 0.044235, 0.045337] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles | {} | False |
| uav | 00000176 | 0 | 10 | — | 0.33066 | 0.113421 | [0.386736, 0.521527, 0.033063, 0.035905] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles | {} | False |
| uav | 00000188 | 0 | 12 | — | 0.326587 | 0.111513 | [0.629309, 0.337839, 0.031244, 0.037137] | sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, gray_cp11_tiles, wevis4_cp11_tiles | {} | False |

## cp20k Test1000

833303 bytes　SHA-256 `a07c0be18713fbdae92544d14e30b38d0188b7658573286390608ad45f47aef8`

| G1_size_format | G2_scores | G3_rare | G4_tests | G5_validation | G6_identity |
| --- | --- | --- | --- | --- | --- |
| True | True | False | True | True | True |

原包与重建包 1,000 项 TXT 逐字节一致。最终包回读核对框数、坐标多重集合与每框新分，CRC、文件名和数值范围通过。

| 分布 | boxes | max_score | mean_boxes | min_score | q50 | q90 | q99 |
|---|---|---|---|---|---|---|---|
| before | 38696 | 0.934211 | 38.696 | 0.001073 | 0.0103105 | 0.421468 | 0.82300515 |
| after | 38696 | 0.912342 | 38.696 | 0.000856 | 0.0079835 | 0.3342465 | 0.7169776 |

新增异常单源 1。纯 VLM 来源按融合原子计；三路记录实际聚类来源，异常按历史阈值 raw VLM <0.01 且 TM <0.10 判定（同类 IoU ≥0.5）。

| 类别 | 图像 | 框序号(0起) | 旧名次 | 新名次 | 原分 | 新分 | 归一化 xywh | 实际支持 | 原始支持分 | 新增异常 |
|---|---|---|---|---|---|---|---|---|---|---|
| ball | 000102 | 0 | 1 | 1 | 0.702572 | 0.561414 | [0.572204, 0.342228, 0.039978, 0.070465] | vlm, tm, cp18a | {'cp18a': 0.7203741241724063, 'tm': 0.97987439, 'vlm': 0.18614578579262678} | False |
| ball | shuming_1304_00000027 | 1 | 2 | 2 | 0.617367 | 0.455857 | [0.366371, 0.272525, 0.017966, 0.032299] | vlm, tm, cp18a | {'cp18a': 0.656254774484879, 'tm': 0.37243098, 'vlm': 0.3413975306230807} | False |
| ball | 001717 | 13 | 3 | 3 | 0.605822 | 0.451405 | [0.446738, 0.612977, 0.019998, 0.034784] | vlm, tm, cp18a | {'cp18a': 0.6563544196960254, 'tm': 0.73649164, 'vlm': 0.182682295936301} | False |
| ball | shuming_1321_00000177 | 4 | 5 | 4 | 0.489371 | 0.359994 | [0.414495, 0.62816, 0.016427, 0.032774] | vlm, tm | {'cp18a': 0.6629637775178522, 'tm': 0.83877283, 'vlm': 0.315510119789006} | False |
| ball | shuming_1316_00000137 | 7 | 4 | 5 | 0.494356 | 0.358651 | [0.34324, 0.559493, 0.015301, 0.02666] | vlm, tm, cp18a | {'cp18a': 0.42792686578841543, 'tm': 0.29254663, 'vlm': 0.2782556890015431} | False |
| ball | shuming_1283_00000196 | 4 | 6 | 6 | 0.488185 | 0.357525 | [0.74014, 0.419575, 0.017025, 0.028927] | vlm, tm, cp18a | {'cp18a': 0.3017327290816376, 'tm': 0.48961617, 'vlm': 0.21526767541472946} | False |
| ball | shuming_1325_00000257 | 2 | 7 | 7 | 0.479894 | 0.351987 | [0.310683, 0.633379, 0.017444, 0.029102] | vlm, tm, cp18a | {'cp18a': 0.49701005449661845, 'tm': 0.21533672, 'vlm': 0.27760532239571656} | False |
| ball | 001706 | 12 | 8 | 8 | 0.439749 | 0.329016 | [0.319215, 0.716269, 0.020413, 0.037007] | vlm, tm, cp18a | {'cp18a': 0.48167914457810235, 'tm': 0.28457481, 'vlm': 0.2041074321625621} | False |
| ball | shuming_1319_00000289 | 2 | 9 | 9 | 0.439327 | 0.318255 | [0.210533, 0.582344, 0.015048, 0.026315] | vlm, tm | {'cp18a': 0.6210393454784002, 'tm': 0.21848851, 'vlm': 0.30183276748325943} | False |
| ball | shuming_1324_00000234 | 9 | 10 | 10 | 0.431798 | 0.316334 | [0.391629, 0.593915, 0.01658, 0.0299] | vlm, tm | {'cp18a': 0.6457176628785256, 'tm': 0.80493518, 'vlm': 0.3096392717182842} | False |
| ball | 001756 | 1 | 12 | 11 | 0.41099 | 0.313094 | [0.347099, 0.431655, 0.021259, 0.050965] | vlm, tm, cp18a | {'cp18a': 0.6354870803845234, 'tm': 0.33423243, 'vlm': 0.1029026199763859} | False |
| ball | shuming_1329_00000025 | 11 | 11 | 12 | 0.417466 | 0.30323 | [0.452323, 0.580747, 0.015304, 0.027299] | vlm | {'cp18a': 0.04235550049596872, 'tm': 0.44997421, 'vlm': 0.36060795305444165} | False |
| ball | shuming_1331_00000064 | 12 | 13 | 13 | 0.409604 | 0.29965 | [0.455164, 0.603975, 0.016408, 0.029369] | vlm, tm | {'cp18a': 0.6594296732009987, 'tm': 0.14147448, 'vlm': 0.33026919104450286} | False |
| ball | 001454 | 12 | 14 | 14 | 0.394855 | 0.295646 | [0.806536, 0.548914, 0.020045, 0.03825] | vlm, tm, cp18a | {'cp18a': 0.35096555604384494, 'tm': 0.46745669, 'vlm': 0.08745391547345} | False |
| ball | shuming_1321_00000177 | 14 | 15 | 15 | 0.373333 | 0.280374 | [0.415255, 0.629257, 0.020544, 0.039635] | tm, cp18a | {'cp18a': 0.6629637775178522, 'tm': 0.83877283, 'vlm': 0.315510119789006} | False |
| boat | 000988 | 0 | 8 | 1 | 0.774272 | 0.727375 | [0.459635, 0.848243, 0.270899, 0.2645] | vlm, tm, cp18a | {'cp18a': 0.8619362711906433, 'tm': 1.0, 'vlm': 0.22999884562381112} | False |
| boat | 000717 | 1 | 6 | 2 | 0.783022 | 0.721978 | [0.458825, 0.548121, 0.210259, 0.234523] | vlm, tm, cp18a | {'cp18a': 0.8745235072241889, 'tm': 1.0, 'vlm': 0.23750081663365707} | False |
| boat | 000730 | 2 | 2 | 3 | 0.802732 | 0.702399 | [0.793515, 0.318251, 0.146594, 0.118056] | vlm, tm, cp18a | {'cp18a': 0.8843784961435529, 'tm': 0.99393714, 'vlm': 0.2610048059360788} | False |
| boat | 000712 | 0 | 3 | 4 | 0.796571 | 0.700219 | [0.547478, 0.629643, 0.152025, 0.124801] | vlm, tm, cp18a | {'cp18a': 0.8856630325317383, 'tm': 0.99927182, 'vlm': 0.25151971418825597} | False |
| boat | 000728 | 2 | 4 | 5 | 0.791794 | 0.689319 | [0.605283, 0.428985, 0.136529, 0.11452] | vlm, tm, cp18a | {'cp18a': 0.8756022618876563, 'tm': 0.99859819, 'vlm': 0.24880222960763235} | False |
| boat | 001293 | 0 | 10 | 6 | 0.765381 | 0.688974 | [0.403324, 0.528448, 0.163486, 0.186622] | vlm, tm, cp18a | {'cp18a': 0.8675127890374924, 'tm': 1.0, 'vlm': 0.2172933085243782} | False |
| boat | 000725 | 0 | 5 | 7 | 0.784083 | 0.68713 | [0.561133, 0.52289, 0.131295, 0.135902] | vlm, tm, cp18a | {'cp18a': 0.8730963435437943, 'tm': 0.99593772, 'vlm': 0.2409296784791006} | False |
| boat | 000006_010_00000098 | 4 | 11 | 8 | 0.696542 | 0.675532 | [0.201424, 0.492824, 0.401484, 0.337481] | vlm, tm, cp18a | {'cp18a': 0.8446221616533068, 'tm': 1.0, 'vlm': 0.13243125563599528} | False |
| boat | 001298 | 1 | 9 | 9 | 0.773044 | 0.672027 | [0.490536, 0.547168, 0.123236, 0.123269] | vlm, tm, cp18a | {'cp18a': 0.8377444081836277, 'tm': 0.995666, 'vlm': 0.23691202227150268} | False |
| boat | shuming_741_00000249 | 0 | 1 | 10 | 0.830906 | 0.653219 | [0.803576, 0.217926, 0.07475, 0.027194] | vlm, tm, cp18a | {'cp18a': 0.8162356997147585, 'tm': 0.90212163, 'vlm': 0.34596966141182595} | False |
| boat | shuming_705_00000162 | 0 | 7 | 11 | 0.775144 | 0.648423 | [0.438952, 0.579974, 0.122018, 0.057682] | vlm, tm, cp18a | {'cp18a': 0.797498358365817, 'tm': 0.84860055, 'vlm': 0.30686609369106405} | False |
| boat | 000941 | 1 | 12 | 12 | 0.653288 | 0.563162 | [0.49617, 0.431758, 0.190572, 0.067368] | vlm, tm, cp18a | {'cp18a': 0.713960780037774, 'tm': 0.95851578, 'vlm': 0.1297672576681041} | False |
| boat | 000948 | 2 | 14 | 13 | 0.616261 | 0.532257 | [0.374294, 0.515262, 0.190944, 0.069849] | vlm, tm, cp18a | {'cp18a': 0.6961799561977386, 'tm': 0.84425023, 'vlm': 0.13652520358824893} | False |
| boat | shuming_741_00000249 | 4 | 13 | 14 | 0.643495 | 0.524965 | [0.658745, 0.250817, 0.116226, 0.036673] | vlm, tm, cp18a | {'cp18a': 0.7924588200373527, 'tm': 0.69152617, 'vlm': 0.21376736552613868} | False |
| boat | 000988 | 4 | — | 15 | 0.584321 | 0.490598 | [0.347326, 0.784685, 0.071555, 0.105874] | vlm, tm, cp18a | {'cp18a': 0.7908370219744169, 'tm': 0.58206482, 'vlm': 0.18571328458812947} | False |
| boat | shuming_705_00000162 | 3 | 15 | — | 0.603925 | 0.482886 | [0.501951, 0.518859, 0.116973, 0.024383] | vlm, tm, cp18a | {'cp18a': 0.7868118691138731, 'tm': 0.47434955, 'vlm': 0.2558992668578776} | False |
| garbage_can | hehe_198_000002_030_00000225 | 0 | 6 | 1 | 0.814744 | 0.790258 | [0.466964, 0.655005, 0.27797, 0.488538] | vlm, tm, cp18a | {'cp18a': 0.8824621737003326, 'tm': 1.0, 'vlm': 0.2730166787537725} | False |
| garbage_can | shuming_136_00000326 | 0 | 1 | 2 | 0.911061 | 0.781612 | [0.416381, 0.410081, 0.07049, 0.16546] | vlm, tm, cp18a | {'cp18a': 0.9171452853414747, 'tm': 1.0, 'vlm': 0.44182074533050913} | False |
| garbage_can | shuming_136_00000326 | 2 | 3 | 3 | 0.902243 | 0.78151 | [0.179127, 0.50749, 0.083663, 0.168897] | vlm, tm, cp18a | {'cp18a': 0.9068517651822833, 'tm': 1.0, 'vlm': 0.38991674857151665} | False |
| garbage_can | shuming_136_00000326 | 1 | 2 | 4 | 0.906617 | 0.772615 | [0.276264, 0.42216, 0.068322, 0.149336] | vlm, tm, cp18a | {'cp18a': 0.9173528452714285, 'tm': 1.0, 'vlm': 0.4059746172361889} | False |
| garbage_can | 000315 | 0 | 4 | 5 | 0.846048 | 0.741225 | [0.61738, 0.368769, 0.101845, 0.174223] | vlm, tm, cp18a | {'cp18a': 0.9057908753554026, 'tm': 0.99320169, 'vlm': 0.3057263018341286} | False |
| garbage_can | hehe_188_000002_028_00000148 | 0 | 8 | 6 | 0.808841 | 0.731321 | [0.463573, 0.583898, 0.12381, 0.269202] | vlm, tm, cp18a | {'cp18a': 0.9014486372470856, 'tm': 0.99929469, 'vlm': 0.2616003571434948} | False |
| garbage_can | 000318 | 0 | 7 | 7 | 0.811309 | 0.717321 | [0.859216, 0.481719, 0.113309, 0.188025] | vlm, tm, cp18a | {'cp18a': 0.8947839736938477, 'tm': 0.99599371, 'vlm': 0.2674324008124367} | False |
| garbage_can | 000319 | 0 | 10 | 8 | 0.797393 | 0.705405 | [0.800682, 0.557462, 0.113731, 0.189402] | vlm, tm, cp18a | {'cp18a': 0.8986437618732452, 'tm': 0.99580846, 'vlm': 0.250461910257115} | False |
| garbage_can | 000316 | 0 | 9 | 9 | 0.797891 | 0.699135 | [0.586215, 0.372931, 0.101712, 0.17495] | vlm, tm, cp18a | {'cp18a': 0.9031751718786029, 'tm': 1.0, 'vlm': 0.2481627431662021} | False |
| garbage_can | shuming_981_00000209 | 0 | — | 10 | 0.747534 | 0.698891 | [0.414183, 0.60854, 0.192064, 0.338898] | vlm, tm, cp18a | {'cp18a': 0.8914483785629272, 'tm': 1.0, 'vlm': 0.18822119882072164} | False |
| garbage_can | shuming_632_00000351 | 1 | 14 | 11 | 0.787153 | 0.696833 | [0.886798, 0.515277, 0.115278, 0.189488] | vlm, tm, cp18a | {'cp18a': 0.7993566357634133, 'tm': 0.99966124, 'vlm': 0.2621920998484724} | False |
| garbage_can | 000011_019_00000329 | 0 | 5 | 12 | 0.82614 | 0.693763 | [0.470208, 0.367165, 0.056067, 0.135638] | vlm, tm, cp18a | {'cp18a': 0.8836040428051581, 'tm': 1.0, 'vlm': 0.2858657884902712} | False |
| garbage_can | 000013_039_00000249 | 1 | — | 13 | 0.775282 | 0.68829 | [0.746593, 0.809454, 0.094436, 0.244924] | vlm, tm, cp18a | {'cp18a': 0.8952860666645899, 'tm': 0.98300612, 'vlm': 0.22910181526883336} | False |
| garbage_can | 000023_006_00000001 | 1 | 12 | 14 | 0.793142 | 0.668708 | [0.617614, 0.763323, 0.060023, 0.137195] | vlm, tm, cp18a | {'cp18a': 0.8816801144017113, 'tm': 0.99707618, 'vlm': 0.24943007175491588} | False |
| garbage_can | 000023_006_00000071 | 0 | 13 | 15 | 0.789063 | 0.664871 | [0.656588, 0.680267, 0.061973, 0.131296] | vlm, tm, cp18a | {'cp18a': 0.8940667046440973, 'tm': 1.0, 'vlm': 0.23963524452833365} | False |
| garbage_can | 003366 | 1 | 11 | — | 0.795074 | 0.64728 | [0.684926, 0.64943, 0.047131, 0.08676] | vlm, tm, cp18a | {'cp18a': 0.864483076792497, 'tm': 0.99215187, 'vlm': 0.25793346087625174} | False |
| garbage_can | 000023_006_00000141 | 0 | 15 | — | 0.785505 | 0.663101 | [0.715214, 0.630077, 0.062109, 0.135956] | vlm, tm, cp18a | {'cp18a': 0.891513874133428, 'tm': 0.99842162, 'vlm': 0.23654280796232305} | False |
| tricycle | 001057 | 0 | 1 | 1 | 0.804159 | 0.68956 | [0.536349, 0.465821, 0.079776, 0.144769] | vlm, tm, cp18a | {'cp18a': 0.7915092607339224, 'tm': 0.99887709, 'vlm': 0.2840308885631409} | False |
| tricycle | 001060 | 0 | 2 | 2 | 0.76962 | 0.661151 | [0.58547, 0.56773, 0.081639, 0.146734] | vlm, tm, cp18a | {'cp18a': 0.7866684529516431, 'tm': 0.99960945, 'vlm': 0.24473204365254453} | False |
| tricycle | 000003_013_00000253 | 1 | 3 | 3 | 0.588842 | 0.588842 | [0.540194, 0.55782, 0.613032, 0.721284] | vlm, tm, cp18a | {'cp18a': 0.5318572791086302, 'tm': 0.94951535, 'vlm': 0.09168143470843325} | False |
| tricycle | 000011_037_00000076 | 2 | 4 | 4 | 0.510664 | 0.461097 | [0.725266, 0.442882, 0.151227, 0.214508] | vlm, tm, cp18a | {'cp18a': 0.7566605011622111, 'tm': 0.37570981, 'vlm': 0.1886314506569983} | False |
| tricycle | 000002_085_00000001 | 0 | 5 | 5 | 0.436168 | 0.436168 | [0.46475, 0.488881, 0.599697, 0.725112] | vlm, tm, cp18a | {'cp18a': 0.7886347439554003, 'tm': 0.31374194, 'vlm': 0.10410012483814013} | False |
| tricycle | 000011_002_00000169 | 2 | 7 | 6 | 0.370566 | 0.287934 | [0.813866, 0.301796, 0.036241, 0.044391] | vlm, tm, cp18a | {'cp18a': 0.08040962698750008, 'tm': 0.5434526, 'vlm': 0.06425063183042386} | False |
| tricycle | 000011_002_00000337 | 3 | 6 | 7 | 0.371673 | 0.287619 | [0.712451, 0.264186, 0.034066, 0.043525] | vlm, tm | {'cp18a': 0.0, 'tm': 0.54546623, 'vlm': 0.07195839369274326} | False |
| tricycle | 001147 | 7 | 8 | 8 | 0.289063 | 0.245196 | [0.607624, 0.622086, 0.064404, 0.144359] | vlm, tm | {'cp18a': 0.029977425646323424, 'tm': 0.34286137, 'vlm': 0.05013833258877658} | False |
| tricycle | 000002_085_00000001 | 3 | 11 | 9 | 0.175452 | 0.175452 | [0.489305, 0.578074, 0.535257, 0.511196] | vlm, tm | {'cp18a': 0.7886347439554003, 'tm': 0.31374194, 'vlm': 0.10410012483814013} | False |
| tricycle | 000011_002_00000253 | 9 | 9 | 10 | 0.218009 | 0.170342 | [0.671221, 0.232235, 0.038312, 0.046942] | vlm, tm | {'cp18a': 0.07879279443086722, 'tm': 0.51625498, 'vlm': 0.10416196727712185} | False |
| tricycle | 000011_002_00000253 | 10 | 10 | 11 | 0.176838 | 0.136091 | [0.66944, 0.236904, 0.032291, 0.041106] | tm, cp18a | {'cp18a': 0.07879279443086722, 'tm': 0.51625498, 'vlm': 0.10416196727712185} | False |
| tricycle | shuming_59_00000105 | 6 | 12 | 12 | 0.136436 | 0.124575 | [0.904879, 0.893358, 0.190226, 0.213171] | vlm, tm | {'cp18a': 0.00400771826505661, 'tm': 0.03745641, 'vlm': 0.02509740063595893} | False |
| tricycle | 000618 | 11 | 14 | 13 | 0.031588 | 0.031588 | [0.650572, 0.587407, 0.698856, 0.825186] | tm | {'cp18a': 0.0, 'tm': 0.09476307, 'vlm': 0.0} | False |
| tricycle | 000007_008_00000247 | 23 | 13 | 14 | 0.032388 | 0.029424 | [0.602831, 0.449516, 0.200248, 0.183174] | tm | {'cp18a': 0.008969981096684933, 'tm': 0.09716413, 'vlm': 0.0} | False |
| tricycle | 000002_085_00000001 | 9 | — | 15 | 0.028804 | 0.027865 | [0.2835, 0.385, 0.245, 0.526] | vlm | {'cp18a': 0.0, 'tm': 0.0, 'vlm': 0.006090026804644524} | True |
| tricycle | 000007_008_00000370 | 31 | 15 | — | 0.029503 | 0.026897 | [0.47723, 0.342227, 0.205131, 0.191721] | tm | {'cp18a': 0.0, 'tm': 0.08850846, 'vlm': 0.0} | False |
| uav | shuming_795_00000006 | 0 | 1 | 1 | 0.891543 | 0.774442 | [0.109498, 0.445349, 0.122075, 0.12253] | vlm, tm, cp18a | {'cp18a': 0.8616267012225257, 'tm': 1.0, 'vlm': 0.384688604935381} | False |
| uav | 000241 | 1 | 2 | 2 | 0.883041 | 0.753323 | [0.648509, 0.464956, 0.109893, 0.094838] | vlm, tm, cp18a | {'cp18a': 0.8473931981457604, 'tm': 0.99163621, 'vlm': 0.36397203087384666} | False |
| uav | 000221 | 0 | 3 | 3 | 0.873512 | 0.727841 | [0.36639, 0.584456, 0.070218, 0.092649] | vlm, tm, cp18a | {'cp18a': 0.8123568319357358, 'tm': 0.97613774, 'vlm': 0.38970982078671484} | False |
| uav | 00000246 | 0 | — | 4 | 0.807715 | 0.711606 | [0.601541, 0.31305, 0.160451, 0.123659] | vlm, tm, cp18a | {'cp18a': 0.8352873457802666, 'tm': 0.99445214, 'vlm': 0.2789876968575795} | False |
| uav | 00000274 | 0 | 5 | 5 | 0.842155 | 0.705217 | [0.67676, 0.408269, 0.086853, 0.082751] | vlm, tm, cp18a | {'cp18a': 0.820252772834566, 'tm': 0.98450905, 'vlm': 0.32627496973864933} | False |
| uav | shuming_847_00000075 | 1 | 4 | 6 | 0.849275 | 0.703677 | [0.385524, 0.512146, 0.067386, 0.086272] | vlm, tm, cp18a | {'cp18a': 0.8301351039837569, 'tm': 0.99451402, 'vlm': 0.328178119807045} | False |
| uav | 00000492 | 0 | 7 | 7 | 0.835584 | 0.703457 | [0.491273, 0.405103, 0.110984, 0.072049] | vlm, tm, cp18a | {'cp18a': 0.8047392037179736, 'tm': 0.98441846, 'vlm': 0.3225747004843647} | False |
| uav | 00000286 | 0 | 6 | 8 | 0.836195 | 0.700889 | [0.684615, 0.217767, 0.093438, 0.078388] | vlm, tm, cp18a | {'cp18a': 0.8120500908957586, 'tm': 0.98576475, 'vlm': 0.3209545130421864} | False |
| uav | 000198 | 0 | — | 9 | 0.797077 | 0.695917 | [0.298119, 0.865981, 0.132904, 0.124608] | vlm, tm, cp18a | {'cp18a': 0.8460637794600593, 'tm': 0.99648014, 'vlm': 0.26323546542215426} | False |
| uav | 00000274 | 1 | 14 | 10 | 0.81086 | 0.692193 | [0.426888, 0.211605, 0.11023, 0.095779] | vlm, tm, cp18a | {'cp18a': 0.8336438834667206, 'tm': 0.99436019, 'vlm': 0.28306099136379204} | False |
| uav | 00000270 | 0 | 8 | 11 | 0.835482 | 0.692126 | [0.406435, 0.240461, 0.083374, 0.069481] | vlm, tm, cp18a | {'cp18a': 0.7879820333586798, 'tm': 0.98729025, 'vlm': 0.32546939110906475} | False |
| uav | 00000213 | 0 | 9 | 12 | 0.825681 | 0.688299 | [0.467743, 0.440662, 0.075733, 0.086686] | vlm, tm, cp18a | {'cp18a': 0.8284730944368576, 'tm': 0.9946837, 'vlm': 0.3013194342279903} | False |
| uav | 00000493 | 0 | — | 13 | 0.806206 | 0.686891 | [0.495447, 0.403276, 0.132811, 0.076479] | vlm, tm, cp18a | {'cp18a': 0.8090574642022451, 'tm': 0.97843603, 'vlm': 0.28992982389954824} | False |
| uav | 000240 | 1 | — | 14 | 0.809226 | 0.685539 | [0.273076, 0.483137, 0.100677, 0.090003] | vlm, tm, cp18a | {'cp18a': 0.7504569358295864, 'tm': 0.99144145, 'vlm': 0.30268603180083287} | False |
| uav | 00000492 | 1 | — | 15 | 0.809692 | 0.68375 | [0.71715, 0.141927, 0.095656, 0.088874] | vlm, tm, cp18a | {'cp18a': 0.8114852474795448, 'tm': 0.96565878, 'vlm': 0.2982602149654872} | False |
| uav | 00000283 | 0 | 10 | — | 0.820767 | 0.662536 | [0.60761, 0.396668, 0.063647, 0.054195] | vlm, tm, cp18a | {'cp18a': 0.7546559207969241, 'tm': 0.99406296, 'vlm': 0.3139794889000552} | False |
| uav | 00000265 | 0 | 11 | — | 0.815747 | 0.675478 | [0.592865, 0.384406, 0.085486, 0.067167] | vlm, tm, cp18a | {'cp18a': 0.7867155969142914, 'tm': 0.985934, 'vlm': 0.3035424596285765} | False |
| uav | 00000178 | 1 | 12 | — | 0.813949 | 0.641126 | [0.482353, 0.406222, 0.043512, 0.048558] | vlm, tm, cp18a | {'cp18a': 0.7514674233065711, 'tm': 0.91031474, 'vlm': 0.339074619558699} | False |
| uav | 00000278 | 0 | 13 | — | 0.813135 | 0.66222 | [0.524025, 0.306538, 0.071313, 0.057751] | vlm, tm, cp18a | {'cp18a': 0.7753576238950094, 'tm': 0.98627635, 'vlm': 0.3031669343597829} | False |
| uav | 00000173 | 1 | 15 | — | 0.810254 | 0.617313 | [0.516099, 0.514037, 0.030163, 0.035987] | vlm, tm, cp18a | {'cp18a': 0.70132358206643, 'tm': 0.89977776, 'vlm': 0.3507365708018089} | False |

## 复现

在 wevis-cp20 根目录用 CPU Python 依次执行。

```powershell
foreach ($s in 'vlm','400','77','29','36','cp18') { python -B cp20_area_validate.py $s }
foreach ($s in 'vlm','400','36') { python -B cp20_area_validate.py $s --pooled }
foreach ($s in 'cp20j','cp20k') { python -B cp20_area_package.py $s }
python -B cp20_area_report.py
```

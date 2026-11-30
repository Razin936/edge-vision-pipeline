# Dataset statistics

30 runs, 2400 images (raw recordings, before removing extra background images). Split by town: val = Town05, test = Town02, train = all other towns.

| split | images | images without boxes |
|---|---|---|
| train | 1600 | 261 |
| val | 400 | 138 |
| test | 400 | 21 |

| split | car | truck | pedestrian | cyclist | traffic_light | traffic_sign | total |
|---|---|---|---|---|---|---|---|
| train | 2029 | 701 | 899 | 338 | 2367 | 562 | 6896 |
| val | 221 | 118 | 83 | 20 | 1337 | 28 | 1807 |
| test | 558 | 285 | 483 | 68 | 357 | 157 | 1908 |

| town | car | truck | pedestrian | cyclist | traffic_light | traffic_sign | total |
|---|---|---|---|---|---|---|---|
| Town01_Opt | 259 | 88 | 253 | 59 | 331 | 52 | 1042 |
| Town02_Opt | 558 | 285 | 483 | 68 | 357 | 157 | 1908 |
| Town03_Opt | 277 | 159 | 128 | 60 | 794 | 13 | 1431 |
| Town04_Opt | 275 | 29 | 28 | 18 | 252 | 50 | 652 |
| Town05_Opt | 221 | 118 | 83 | 20 | 1337 | 28 | 1807 |
| Town10HD_Opt | 1218 | 425 | 490 | 201 | 990 | 447 | 3771 |

| weather | car | truck | pedestrian | cyclist | traffic_light | traffic_sign | total |
|---|---|---|---|---|---|---|---|
| clear_noon | 725 | 240 | 217 | 86 | 1060 | 102 | 2430 |
| clear_sunset | 456 | 223 | 329 | 59 | 464 | 192 | 1723 |
| fog | 483 | 189 | 282 | 55 | 730 | 185 | 1924 |
| rain_night | 578 | 206 | 300 | 98 | 859 | 155 | 2196 |
| rain_noon | 566 | 246 | 337 | 128 | 948 | 113 | 2338 |

Traffic light box height (px): 10th percentile 10, median 16, 90th percentile 38; 295 of 4061 boxes are under 10 px tall.

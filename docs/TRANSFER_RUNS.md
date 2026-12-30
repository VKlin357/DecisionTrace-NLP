# Все 38 запусков на H100 NVL

[Выводы и методика](TRANSFER.md) · [Результаты в JSON](../results/transfer/summary.json)

Клик по имени запуска скачивает сжатый JSON с прогнозами. В столбцах dev и test указаны верные ответы и общее число строк. Пик памяти и секунды измерены для отдельного процесса. Четыре процесса делили одну GPU, поэтому суммировать эти времена для оценки аренды нельзя.

| Запуск | Эпоха | Dev | Test | Точность, % | Macro-F1, % | ГиБ | Секунды |
|---|---:|---:|---:|---:|---:|---:|---:|
| [msdc_0_17_full](../results/transfer/raw/msdc_0_17_full.json.gz) | 3 | 1930/2128 | 1057/1183 | 89,35 | 67,63 | 8,54 | 135,92 |
| [msdc_1_17_full](../results/transfer/raw/msdc_1_17_full.json.gz) | 5 | 1556/1700 | 1527/1685 | 90,62 | 73,24 | 8,50 | 113,95 |
| [msdc_2_17_full](../results/transfer/raw/msdc_2_17_full.json.gz) | 3 | 1307/1424 | 1050/1164 | 90,21 | 68,40 | 8,55 | 129,90 |
| [msdc_3_17_full](../results/transfer/raw/msdc_3_17_full.json.gz) | 4 | 1573/1737 | 1025/1152 | 88,98 | 67,78 | 8,31 | 123,53 |
| [msdc_4_17_full](../results/transfer/raw/msdc_4_17_full.json.gz) | 4 | 2020/2232 | 740/834 | 88,73 | 72,55 | 8,52 | 127,82 |
| [msdc_0_31_full](../results/transfer/raw/msdc_0_31_full.json.gz) | 5 | 1935/2128 | 1059/1183 | 89,52 | 73,53 | 8,54 | 138,10 |
| [msdc_1_31_full](../results/transfer/raw/msdc_1_31_full.json.gz) | 3 | 1540/1700 | 1515/1685 | 89,91 | 72,51 | 8,54 | 111,81 |
| [msdc_2_31_full](../results/transfer/raw/msdc_2_31_full.json.gz) | 4 | 1310/1424 | 1051/1164 | 90,29 | 68,65 | 8,51 | 126,82 |
| [msdc_3_31_full](../results/transfer/raw/msdc_3_31_full.json.gz) | 3 | 1579/1737 | 1027/1152 | 89,15 | 67,90 | 8,29 | 120,35 |
| [msdc_4_31_full](../results/transfer/raw/msdc_4_31_full.json.gz) | 5 | 2017/2232 | 741/834 | 88,85 | 72,73 | 8,52 | 122,96 |
| [msdc_0_17_pair](../results/transfer/raw/msdc_0_17_pair.json.gz) | 5 | 1887/2128 | 1044/1183 | 88,25 | 74,37 | 8,54 | 134,66 |
| [msdc_1_17_pair](../results/transfer/raw/msdc_1_17_pair.json.gz) | 3 | 1509/1700 | 1489/1685 | 88,37 | 71,87 | 8,51 | 112,75 |
| [msdc_2_17_pair](../results/transfer/raw/msdc_2_17_pair.json.gz) | 3 | 1268/1424 | 1037/1164 | 89,09 | 67,13 | 8,54 | 126,31 |
| [msdc_3_17_pair](../results/transfer/raw/msdc_3_17_pair.json.gz) | 4 | 1544/1737 | 1005/1152 | 87,24 | 65,83 | 8,31 | 122,05 |
| [msdc_4_17_pair](../results/transfer/raw/msdc_4_17_pair.json.gz) | 5 | 1980/2232 | 720/834 | 86,33 | 63,80 | 8,50 | 126,36 |
| [msdc_0_31_pair](../results/transfer/raw/msdc_0_31_pair.json.gz) | 5 | 1891/2128 | 1040/1183 | 87,91 | 73,38 | 8,54 | 131,04 |
| [msdc_1_31_pair](../results/transfer/raw/msdc_1_31_pair.json.gz) | 2 | 1516/1700 | 1478/1685 | 87,72 | 64,94 | 8,53 | 118,38 |
| [msdc_2_31_pair](../results/transfer/raw/msdc_2_31_pair.json.gz) | 5 | 1267/1424 | 1028/1164 | 88,32 | 67,01 | 8,51 | 127,57 |
| [msdc_3_31_pair](../results/transfer/raw/msdc_3_31_pair.json.gz) | 3 | 1544/1737 | 1003/1152 | 87,07 | 65,91 | 8,29 | 118,68 |
| [msdc_4_31_pair](../results/transfer/raw/msdc_4_31_pair.json.gz) | 5 | 1984/2232 | 722/834 | 86,57 | 68,07 | 8,52 | 71,86 |
| [msdc_0_17_no_links](../results/transfer/raw/msdc_0_17_no_links.json.gz) | 5 | 1900/2128 | 1042/1183 | 88,08 | 74,27 | 8,54 | 136,27 |
| [msdc_1_17_no_links](../results/transfer/raw/msdc_1_17_no_links.json.gz) | 4 | 1510/1700 | 1499/1685 | 88,96 | 72,53 | 8,51 | 112,81 |
| [msdc_2_17_no_links](../results/transfer/raw/msdc_2_17_no_links.json.gz) | 5 | 1267/1424 | 1024/1164 | 87,97 | 65,86 | 8,55 | 128,51 |
| [msdc_3_17_no_links](../results/transfer/raw/msdc_3_17_no_links.json.gz) | 5 | 1544/1737 | 1002/1152 | 86,98 | 66,24 | 8,31 | 120,83 |
| [msdc_4_17_no_links](../results/transfer/raw/msdc_4_17_no_links.json.gz) | 5 | 1975/2232 | 722/834 | 86,57 | 63,83 | 8,50 | 127,91 |
| [msdc_0_31_no_links](../results/transfer/raw/msdc_0_31_no_links.json.gz) | 3 | 1884/2128 | 1028/1183 | 86,90 | 65,81 | 8,54 | 135,43 |
| [msdc_1_31_no_links](../results/transfer/raw/msdc_1_31_no_links.json.gz) | 4 | 1517/1700 | 1501/1685 | 89,08 | 73,30 | 8,54 | 119,74 |
| [msdc_2_31_no_links](../results/transfer/raw/msdc_2_31_no_links.json.gz) | 3 | 1263/1424 | 1028/1164 | 88,32 | 65,91 | 8,51 | 127,99 |
| [msdc_3_31_no_links](../results/transfer/raw/msdc_3_31_no_links.json.gz) | 3 | 1553/1737 | 1008/1152 | 87,50 | 66,36 | 8,29 | 119,94 |
| [msdc_4_31_no_links](../results/transfer/raw/msdc_4_31_no_links.json.gz) | 4 | 1972/2232 | 711/834 | 85,25 | 64,24 | 8,52 | 71,15 |
| [rrt_0_17_full](../results/transfer/raw/rrt_0_17_full.json.gz) | 3 | 1566/2266 | 1954/2815 | 69,41 | 59,06 | 18,19 | 146,87 |
| [rrt_0_31_full](../results/transfer/raw/rrt_0_31_full.json.gz) | 4 | 1584/2266 | 1966/2815 | 69,84 | 59,98 | 18,21 | 138,99 |
| [rrt_0_17_pair](../results/transfer/raw/rrt_0_17_pair.json.gz) | 5 | 1513/2266 | 1892/2815 | 67,21 | 59,13 | 18,18 | 143,37 |
| [rrt_0_31_pair](../results/transfer/raw/rrt_0_31_pair.json.gz) | 5 | 1504/2266 | 1907/2815 | 67,74 | 60,26 | 18,21 | 142,59 |
| [sts_0_17_full](../results/transfer/raw/sts_0_17_full.json.gz) | 4 | 134/284 | 160/328 | 48,78 | 30,52 | 4,66 | 31,00 |
| [sts_0_31_full](../results/transfer/raw/sts_0_31_full.json.gz) | 2 | 140/284 | 158/328 | 48,17 | 27,93 | 4,63 | 31,01 |
| [sts_0_17_pair](../results/transfer/raw/sts_0_17_pair.json.gz) | 2 | 138/284 | 153/328 | 46,65 | 25,31 | 4,65 | 30,49 |
| [sts_0_31_pair](../results/transfer/raw/sts_0_31_pair.json.gz) | 2 | 140/284 | 159/328 | 48,48 | 25,84 | 4,64 | 22,65 |

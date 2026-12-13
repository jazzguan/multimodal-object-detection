# Symmetric CP21b study

Run python cp20_cp21b_sym.py then python cp20_cp21b_sym_audit.py. Audit exits nonzero. No release.

400 images in 310 scenes. Alignment uses pooled CP21a highres and mirror median divided by CP21b three-view median on the other four folds. Full ratio 0.780027983. Nested selection maximizes clean inner pooled AP with historical outer CP14 recipes. Choices in order were raw .67, raw 1, raw 1, aligned 1, raw .67. Only fixed raw .75 passes validation including clean mAP at least #44. Baseline cross rows correspond to #45 and #47. Percentages and 1,000 paired scene bootstrap intervals in points. NA denotes missing support.

## pure

|Arm|map50_95|noTri|map75|small_ap75|sign_ap75|light_ap|360p|CI vs 44|CI vs 46|
|---|---|---|---|---|---|---|---|---|---|
|44|53.696|54.038|56.247|21.014|35.373|52.902|54.482|0.000, 0.000|-1.523, -0.426|
|46|54.788|54.835|59.137|22.816|33.862|53.432|54.954|0.426, 1.523|0.000, 0.000|
|align-0.50|54.231|54.678|57.513|23.010|35.714|53.219|54.766|0.213, 0.941|-0.786, -0.018|
|align-0.67|54.453|54.810|57.957|22.830|35.158|53.256|54.950|0.390, 1.196|-0.524, 0.083|
|align-0.75|54.593|54.812|58.941|22.460|34.819|53.279|54.841|0.409, 1.248|-0.399, 0.071|
|align-1.00|54.625|54.845|59.044|22.691|34.741|53.361|54.835|0.430, 1.312|-0.388, 0.128|
|nested|54.602|54.821|58.998|22.297|35.031|53.274|55.076|0.342, 1.248|-0.566, 0.073|
|raw-0.50|54.353|54.799|57.966|22.828|35.365|53.227|54.977|0.328, 1.119|-0.627, 0.079|
|raw-0.67|54.599|54.787|59.006|22.648|35.081|53.357|54.933|0.351, 1.249|-0.541, 0.066|
|raw-0.75|54.573|54.789|59.020|22.452|35.031|53.339|54.853|0.375, 1.269|-0.433, 0.065|
|raw-1.00|54.579|54.708|58.131|22.457|34.897|53.301|54.856|0.236, 1.202|-0.626, 0.009|

## clean

|Arm|map50_95|noTri|map75|small_ap75|sign_ap75|light_ap|360p|
|---|---|---|---|---|---|---|---|
|44|53.589|53.589|57.122|22.072|32.841|50.413|51.589|
|46|54.411|54.411|59.366|23.859|30.856|51.163|51.958|
|align-0.50|54.227|54.227|58.636|24.239|32.999|50.768|51.672|
|align-0.67|54.407|54.407|59.287|23.867|32.308|50.829|51.865|
|align-0.75|54.361|54.361|58.956|23.321|31.827|50.862|51.741|
|align-1.00|54.369|54.369|59.139|23.307|31.995|50.975|51.745|
|nested|54.362|54.362|59.017|23.025|31.832|50.776|51.907|
|raw-0.50|54.405|54.405|59.306|23.859|32.459|50.825|51.874|
|raw-0.67|54.310|54.310|59.030|23.222|32.030|50.945|51.861|
|raw-0.75|54.304|54.304|59.092|23.148|31.990|50.900|51.729|
|raw-1.00|54.205|54.205|57.982|22.925|32.027|50.809|51.616|

## 400

|Arm|map50_95|noTri|map75|small_ap75|sign_ap75|light_ap|360p|
|---|---|---|---|---|---|---|---|
|44|55.804|56.028|60.869|23.142|40.955|54.910|56.800|
|46|56.422|56.524|60.826|23.691|40.856|55.166|56.859|
|align-0.50|56.071|56.415|60.839|23.714|40.945|54.995|56.733|
|align-0.67|56.110|56.454|60.938|23.713|40.915|55.036|56.703|
|align-0.75|56.117|56.443|60.930|23.697|40.991|55.048|56.682|
|align-1.00|56.360|56.456|60.778|23.813|41.139|54.968|56.690|
|nested|56.336|56.430|60.852|24.098|41.166|54.946|56.827|
|raw-0.50|56.099|56.452|60.939|23.677|40.910|54.986|56.633|
|raw-0.67|56.111|56.407|60.884|23.815|41.066|54.961|56.727|
|raw-0.75|56.306|56.397|60.771|23.750|41.096|55.008|56.744|
|raw-1.00|56.428|56.530|61.008|24.268|41.081|55.090|56.832|

## 77

|Arm|map50_95|noTri|map75|small_ap75|sign_ap75|light_ap|360p|
|---|---|---|---|---|---|---|---|
|44|61.114|60.215|67.186|37.739|51.103|58.564|62.312|
|46|61.728|60.560|67.669|33.446|50.539|58.800|62.508|
|align-0.50|61.171|60.278|67.188|33.438|50.550|58.703|62.508|
|align-0.67|61.207|60.318|67.305|33.450|50.557|58.713|62.510|
|align-0.75|61.198|60.308|67.291|33.330|50.551|58.744|62.510|
|align-1.00|61.605|60.425|67.577|33.223|50.189|58.766|62.512|
|nested|61.502|60.312|67.520|33.341|50.203|58.819|62.510|
|raw-0.50|61.186|60.295|67.286|33.446|50.557|58.726|62.508|
|raw-0.67|61.580|60.398|67.400|33.320|50.244|58.752|62.510|
|raw-0.75|61.595|60.415|67.569|33.224|50.244|58.767|62.510|
|raw-1.00|61.683|60.511|67.674|33.455|50.164|58.833|62.512|

## 29

|Arm|map50_95|noTri|map75|small_ap75|sign_ap75|light_ap|360p|
|---|---|---|---|---|---|---|---|
|44|62.892|62.892|68.378|34.376|57.548|46.791|NA|
|46|63.285|63.285|68.624|42.926|57.548|46.691|NA|
|align-0.50|63.117|63.117|68.473|42.877|57.548|46.935|NA|
|align-0.67|63.161|63.161|68.545|42.944|57.548|46.789|NA|
|align-0.75|63.144|63.144|68.546|42.952|57.548|46.789|NA|
|align-1.00|63.276|63.276|68.648|42.652|57.548|46.865|NA|
|nested|63.240|63.240|68.663|42.930|57.548|46.865|NA|
|raw-0.50|63.126|63.126|68.481|42.926|57.548|46.935|NA|
|raw-0.67|63.259|63.259|68.669|42.930|57.548|46.789|NA|
|raw-0.75|63.274|63.274|68.664|42.684|57.548|46.789|NA|
|raw-1.00|63.587|63.587|68.933|43.289|57.548|46.892|NA|

## Test1000

Frozen #45 cross and CP9 calibration. Area exponents .20 and .05. Pure low quantiles remain depressed. Cross q99 V/D drops from 1.42 to 1.37 below 1.50. Tricycle rank 10 already matches prior rank 6 in both #45 and #47. Rank 11 is TM only despite nearby VLM evidence.


|Arm|10|25|50|75|90|99|
|---|---|---|---|---|---|---|
|44|0.00102240|0.00249550|0.01037000|0.06992000|0.12023460|0.23911174|
|46|0.00090470|0.00227875|0.00947900|0.07009775|0.12256060|0.23927885|
|w|0.00091200|0.00224800|0.00946500|0.07025400|0.12198500|0.23756808|
|45|0.00332900|0.00430100|0.00809700|0.03941025|0.32665460|0.71928453|
|47|0.00332600|0.00430500|0.00815100|0.03878000|0.32646960|0.72185170|
|x|0.00332700|0.00430300|0.00814900|0.03853700|0.32752620|0.72118184|

## vlm

 337286 bytes, SHA-256 e6224200e6bd72571529a00735438c3b0eb636982a1d4d95b72a66fd9f5a6b43

 {'distribution': True, 'format_crc': True, 'mass': True, 'rank': True, 'rare': True, 'size': True} (rank and mass inapplicable)

|Class|Rank|Image|Score|xywh|Sources|Prior rank (#44/45)|
|---|---|---|---|---|---|---|
|ball|1|shuming_1329_00000025|0.1057|[0.452239, 0.580763, 0.015284, 0.026959]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles|1|
|ball|2|shuming_1304_00000027|0.100553|[0.36615, 0.272437, 0.017441, 0.031101]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles|2|
|ball|3|shuming_1331_00000064|0.099563|[0.455016, 0.604003, 0.016661, 0.029601]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles|3|
|ball|4|shuming_1321_00000177|0.098238|[0.414265, 0.628312, 0.016173, 0.032496]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles|4|
|ball|5|shuming_1324_00000234|0.093518|[0.391511, 0.593919, 0.016272, 0.029426]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles|5|
|ball|6|shuming_1319_00000289|0.085291|[0.210491, 0.582016, 0.015346, 0.026996]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles|6|
|ball|7|000102|0.083783|[0.572588, 0.341682, 0.04068, 0.071905]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles|7|
|ball|8|shuming_1330_00000094|0.082496|[0.456341, 0.645706, 0.015199, 0.031566]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles|8|
|ball|9|shuming_1316_00000137|0.080474|[0.343362, 0.559525, 0.014412, 0.025508]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles|9|
|ball|10|shuming_1325_00000257|0.080299|[0.31058, 0.633544, 0.017092, 0.028295]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, b_highres, b_mirror, b_reverse, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles|10|
|ball|11|shuming_1283_00000196|0.067383|[0.739898, 0.41985, 0.016016, 0.027397]|sft_gray, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles|12|
|ball|12|001706|0.063999|[0.319513, 0.715854, 0.02022, 0.037496]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles|11|
|ball|13|001717|0.063312|[0.446366, 0.612706, 0.020244, 0.033999]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse, wevis4_tiles|13|
|ball|14|shuming_1309_00000294|0.042142|[0.2072, 0.592577, 0.022299, 0.040845]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, b_highres, b_mirror, b_reverse, wevis4_cp11_tiles|14|
|ball|15|001454|0.038797|[0.805917, 0.548956, 0.020745, 0.037193]|vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse, gray_cp11_tiles, wevis4_tiles, wevis2_tiles|15|
|boat|1|000988|0.17593|[0.460418, 0.850675, 0.26935, 0.263241]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|1|
|boat|2|000717|0.164674|[0.458069, 0.549108, 0.211593, 0.236314]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|2|
|boat|3|000730|0.151636|[0.793115, 0.31767, 0.147772, 0.119422]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|4|
|boat|4|000712|0.150711|[0.547561, 0.630466, 0.152394, 0.125336]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|5|
|boat|5|shuming_705_00000162|0.149565|[0.440796, 0.579383, 0.125427, 0.059288]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|3|
|boat|6|001937|0.148882|[0.283032, 0.621723, 0.566063, 0.173196]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|6|
|boat|7|000728|0.145867|[0.60558, 0.428643, 0.136942, 0.116151]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|7|
|boat|8|000725|0.142239|[0.56095, 0.522909, 0.131376, 0.137282]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|8|
|boat|9|001293|0.142175|[0.40404, 0.527608, 0.162174, 0.183691]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|9|
|boat|10|001298|0.135446|[0.490622, 0.546678, 0.122767, 0.122392]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|10|
|boat|11|shuming_741_00000249|0.123125|[0.803995, 0.21771, 0.075907, 0.027996]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_mirror, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles|11|
|boat|12|000006_010_00000098|0.122125|[0.200818, 0.489688, 0.401636, 0.332068]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|12|
|boat|13|shuming_705_00000162|0.112535|[0.501713, 0.519039, 0.118181, 0.022971]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse, wevis4_tiles, wevis2_tiles|13|
|boat|14|shuming_741_00000249|0.102151|[0.658883, 0.250966, 0.116714, 0.03712]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse, gray_cp11_tiles, wevis4_cp11_tiles, wevis2_tiles|14|
|boat|15|000988|0.090308|[0.346648, 0.785677, 0.070243, 0.107604]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|15|
|garbage_can|1|hehe_197_000002_030_00000169|0.289848|[0.431889, 0.681716, 0.520635, 0.636568]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|1|
|garbage_can|2|shuming_136_00000326|0.235503|[0.416661, 0.410075, 0.070229, 0.166089]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|3|
|garbage_can|3|hehe_198_000002_030_00000225|0.229409|[0.467664, 0.655168, 0.272664, 0.491026]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|2|
|garbage_can|4|shuming_136_00000326|0.217349|[0.179, 0.507406, 0.083852, 0.170079]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|4|
|garbage_can|5|shuming_136_00000326|0.213872|[0.276524, 0.422204, 0.068639, 0.149763]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|5|
|garbage_can|6|000005_004_00000001|0.181929|[0.939266, 0.724075, 0.121468, 0.469019]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|6|
|garbage_can|7|000315|0.172847|[0.617373, 0.368766, 0.101659, 0.174794]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|7|
|garbage_can|8|hehe_188_000002_028_00000148|0.164512|[0.463871, 0.584453, 0.123364, 0.269196]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|8|
|garbage_can|9|shuming_632_00000351|0.159378|[0.886877, 0.515476, 0.11445, 0.19017]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|9|
|garbage_can|10|000318|0.153171|[0.858653, 0.482197, 0.113001, 0.189398]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|10|
|garbage_can|11|shuming_981_00000209|0.142971|[0.414092, 0.608929, 0.189949, 0.344379]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|12|
|garbage_can|12|000013_039_00000249|0.141344|[0.747115, 0.809196, 0.09348, 0.246343]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|11|
|garbage_can|13|shuming_629_00000132|0.140808|[0.724692, 0.406887, 0.103368, 0.176477]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, mirror, b_highres, b_mirror, b_reverse|14|
|garbage_can|14|000011_019_00000329|0.140483|[0.470352, 0.367097, 0.055, 0.13781]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|15|
|garbage_can|15|000316|0.139592|[0.586118, 0.372571, 0.101226, 0.176085]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|13|
|tricycle|1|001057|0.148934|[0.535892, 0.466065, 0.078616, 0.143214]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|1|
|tricycle|2|000011_037_00000076|0.128425|[0.726376, 0.442409, 0.149642, 0.213477]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|3|
|tricycle|3|001060|0.127165|[0.585126, 0.567881, 0.081207, 0.146742]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|2|
|tricycle|4|000003_013_00000253|0.105457|[0.543082, 0.575119, 0.6164, 0.71467]|sft_wevis4, legacy_wevis4, epochs6, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|4|
|tricycle|5|000002_085_00000001|0.09016|[0.465237, 0.497324, 0.598732, 0.709542]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, b_highres, b_reverse|5|
|tricycle|6|000011_002_00000253|0.039101|[0.671848, 0.231998, 0.03856, 0.047242]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, b_highres, b_mirror, b_reverse, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles|6|
|tricycle|7|000011_002_00000337|0.03632|[0.713517, 0.262393, 0.037567, 0.047832]|sft_gray, sft_pseudocolor, legacy_gray, epochs6, wevis2_whole, highres, mirror, b_highres, b_mirror, b_reverse, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles|8|
|tricycle|8|001147|0.031311|[0.604721, 0.62072, 0.069485, 0.145799]|sft_gray, sft_pseudocolor, legacy_gray, wevis2_whole, vlm_cp16a_4b_1920_highres, highres, mirror, b_highres|7|
|tricycle|9|000002_085_00000001|0.028078|[0.498083, 0.587439, 0.533443, 0.532339]|vlm_cp16a_4b_1920_mirror, mirror, b_mirror|10|
|tricycle|10|000011_002_00000169|0.028017|[0.814614, 0.299835, 0.038705, 0.046903]|sft_wevis4, legacy_wevis4, epochs6, vlm_cp16a_4b_1920_highres, highres, mirror, b_highres, gray_cp11_tiles, wevis4_cp11_tiles, wevis4_tiles, wevis2_tiles|9|
|tricycle|11|shuming_59_00000105|0.012574|[0.905271, 0.893344, 0.189458, 0.213312]|sft_wevis4, legacy_gray, legacy_wevis4|11|
|tricycle|12|000002_085_00000001|0.003848|[0.2835, 0.385, 0.245, 0.526]|epochs6|12|
|tricycle|13|000318|0.001312|[0.755158, 0.491, 0.074315, 0.184]|epochs6, wevis4_whole|13|
|tricycle|14|shuming_629_00000132|0.000334|[0.601, 0.3975, 0.114, 0.201]|wevis4_whole|14|
|uav|1|shuming_795_00000006|0.220168|[0.109383, 0.445032, 0.120884, 0.122029]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|1|
|uav|2|000221|0.185465|[0.366508, 0.584993, 0.068978, 0.092302]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|3|
|uav|3|000241|0.184811|[0.648774, 0.465393, 0.108785, 0.093685]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|2|
|uav|4|00000246|0.16776|[0.601849, 0.310605, 0.15994, 0.123883]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|4|
|uav|5|00000492|0.165359|[0.491502, 0.406019, 0.110418, 0.072699]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|5|
|uav|6|00000274|0.162034|[0.676771, 0.405782, 0.085899, 0.083439]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|6|
|uav|7|000198|0.160496|[0.298163, 0.867088, 0.13063, 0.122716]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|7|
|uav|8|000240|0.159548|[0.273362, 0.483335, 0.099334, 0.088909]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|8|
|uav|9|00000493|0.154703|[0.495445, 0.402694, 0.133597, 0.078433]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|9|
|uav|10|00000492|0.153559|[0.717811, 0.140743, 0.094323, 0.089243]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|14|
|uav|11|00000286|0.152886|[0.68495, 0.216063, 0.092598, 0.077458]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|10|
|uav|12|00000270|0.152255|[0.406387, 0.240151, 0.082769, 0.068156]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|11|
|uav|13|00000213|0.150694|[0.467342, 0.441185, 0.07713, 0.092594]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|12|
|uav|14|00000442|0.150209|[0.601341, 0.306158, 0.254192, 0.145812]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|None|
|uav|15|00000274|0.148936|[0.426251, 0.210021, 0.108736, 0.0953]|sft_gray, sft_pseudocolor, sft_wevis4, legacy_gray, legacy_wevis4, epochs6, bidirectional, wevis4_whole, wevis2_whole, vlm_cp16a_4b_1920_highres, vlm_cp16a_4b_1920_mirror, highres, mirror, b_highres, b_mirror, b_reverse|13|

## 3way

 836324 bytes, SHA-256 0f6c7ad95462ece3fdc3211e1effd3c8a06046170ad79d6bf480e270fb02948c

 {'distribution': True, 'format_crc': True, 'mass': True, 'rank': False, 'rare': False, 'size': True}

|Class|Rank|Image|Score|xywh|Sources|Prior rank (#44/45)|
|---|---|---|---|---|---|---|
|ball|1|000102|0.572245|[0.572187, 0.34219, 0.040062, 0.070512]|vlm, tm, cp18a|1|
|ball|2|001717|0.46433|[0.446693, 0.612987, 0.019967, 0.034457]|vlm, tm, cp18a|3|
|ball|3|shuming_1304_00000027|0.457984|[0.366357, 0.272481, 0.018065, 0.032265]|vlm, tm, cp18a|2|
|ball|4|shuming_1321_00000177|0.377731|[0.414465, 0.628045, 0.016372, 0.032586]|vlm, tm|4|
|ball|5|shuming_1316_00000137|0.377138|[0.343258, 0.559579, 0.01535, 0.026472]|vlm, tm, cp18a|5|
|ball|6|shuming_1283_00000196|0.373735|[0.740014, 0.419623, 0.01687, 0.028748]|vlm, tm, cp18a|6|
|ball|7|shuming_1325_00000257|0.359617|[0.310624, 0.633375, 0.017529, 0.029235]|vlm, tm, cp18a|7|
|ball|8|shuming_1324_00000234|0.336366|[0.391529, 0.593855, 0.016375, 0.02963]|vlm, tm|10|
|ball|9|shuming_1319_00000289|0.329326|[0.210557, 0.582307, 0.015089, 0.02637]|vlm, tm|8|
|ball|10|001706|0.328991|[0.319244, 0.716174, 0.020764, 0.037573]|vlm, tm, cp18a|9|
|ball|11|001454|0.311503|[0.80638, 0.54887, 0.020467, 0.038659]|vlm, tm, cp18a|12|
|ball|12|shuming_1331_00000064|0.30938|[0.455058, 0.603948, 0.016651, 0.029557]|vlm, tm|11|
|ball|13|shuming_1329_00000025|0.296958|[0.452239, 0.580763, 0.015284, 0.026959]|vlm|13|
|ball|14|001756|0.290781|[0.347064, 0.431699, 0.021366, 0.051094]|vlm, tm, cp18a|14|
|ball|15|shuming_1330_00000094|0.288927|[0.456415, 0.645651, 0.015443, 0.031528]|vlm, tm|15|
|boat|1|000988|0.725349|[0.459586, 0.848341, 0.270844, 0.26473]|vlm, tm, cp18a|1|
|boat|2|000717|0.715204|[0.458784, 0.548079, 0.210277, 0.234429]|vlm, tm, cp18a|2|
|boat|3|000712|0.705054|[0.547428, 0.629704, 0.151982, 0.124818]|vlm, tm, cp18a|4|
|boat|4|000730|0.704793|[0.79348, 0.318296, 0.146616, 0.1181]|vlm, tm, cp18a|3|
|boat|5|000728|0.696972|[0.605237, 0.429059, 0.136476, 0.114552]|vlm, tm, cp18a|5|
|boat|6|000725|0.689804|[0.561078, 0.523005, 0.131274, 0.13611]|vlm, tm, cp18a|6|
|boat|7|001293|0.688408|[0.403316, 0.528379, 0.163397, 0.18659]|vlm, tm, cp18a|7|
|boat|8|000006_010_00000098|0.676787|[0.201417, 0.492832, 0.401472, 0.337257]|vlm, tm, cp18a|8|
|boat|9|001298|0.67491|[0.490536, 0.547105, 0.123238, 0.123281]|vlm, tm, cp18a|9|
|boat|10|shuming_705_00000162|0.653569|[0.438928, 0.57994, 0.121995, 0.057744]|vlm, tm, cp18a|10|
|boat|11|shuming_741_00000249|0.644611|[0.803572, 0.217896, 0.074679, 0.027182]|vlm, tm, cp18a|11|
|boat|12|000941|0.560076|[0.496295, 0.431682, 0.190353, 0.067719]|vlm, tm, cp18a|12|
|boat|13|shuming_741_00000249|0.536627|[0.658773, 0.250711, 0.116166, 0.036842]|vlm, tm, cp18a|13|
|boat|14|000948|0.526094|[0.374341, 0.515361, 0.190993, 0.069466]|vlm, tm, cp18a|14|
|boat|15|shuming_705_00000162|0.504457|[0.501965, 0.518907, 0.116988, 0.024399]|vlm, tm, cp18a|15|
|garbage_can|1|hehe_198_000002_030_00000225|0.784916|[0.466963, 0.655007, 0.277942, 0.488522]|vlm, tm, cp18a|1|
|garbage_can|2|shuming_136_00000326|0.770395|[0.416356, 0.410156, 0.070421, 0.165474]|vlm, tm, cp18a|2|
|garbage_can|3|shuming_136_00000326|0.769532|[0.179168, 0.507458, 0.08361, 0.168789]|vlm, tm, cp18a|3|
|garbage_can|4|shuming_136_00000326|0.761583|[0.276274, 0.422195, 0.068272, 0.149368]|vlm, tm, cp18a|4|
|garbage_can|5|000315|0.739998|[0.617339, 0.368731, 0.10192, 0.174252]|vlm, tm, cp18a|5|
|garbage_can|6|hehe_188_000002_028_00000148|0.723327|[0.46365, 0.583898, 0.123708, 0.269178]|vlm, tm, cp18a|6|
|garbage_can|7|000318|0.708527|[0.859201, 0.481653, 0.113207, 0.187957]|vlm, tm, cp18a|7|
|garbage_can|8|shuming_632_00000351|0.700005|[0.886785, 0.515216, 0.115206, 0.189238]|vlm, tm, cp18a|10|
|garbage_can|9|000011_019_00000329|0.698358|[0.470243, 0.36716, 0.056081, 0.135661]|vlm, tm, cp18a|8|
|garbage_can|10|shuming_981_00000209|0.697496|[0.414174, 0.608494, 0.192068, 0.338829]|vlm, tm, cp18a|9|
|garbage_can|11|000316|0.693416|[0.586249, 0.372883, 0.101718, 0.175145]|vlm, tm, cp18a|11|
|garbage_can|12|000319|0.689387|[0.800686, 0.557323, 0.113732, 0.189282]|vlm, tm, cp18a|13|
|garbage_can|13|000013_039_00000249|0.688109|[0.746689, 0.809421, 0.094288, 0.244881]|vlm, tm, cp18a|12|
|garbage_can|14|000023_006_00000001|0.674182|[0.617647, 0.763279, 0.059946, 0.137049]|vlm, tm, cp18a|14|
|garbage_can|15|000023_006_00000071|0.667055|[0.656539, 0.680246, 0.061907, 0.13118]|vlm, tm, cp18a|15|
|tricycle|1|001057|0.690799|[0.536367, 0.465831, 0.079752, 0.144926]|vlm, tm, cp18a|1|
|tricycle|2|001060|0.655362|[0.585544, 0.567707, 0.081638, 0.146755]|vlm, tm, cp18a|2|
|tricycle|3|000003_013_00000253|0.586965|[0.540274, 0.557609, 0.61296, 0.721484]|vlm, tm, cp18a|3|
|tricycle|4|000011_037_00000076|0.46433|[0.725195, 0.442903, 0.151495, 0.214401]|vlm, tm, cp18a|4|
|tricycle|5|000002_085_00000001|0.408112|[0.464327, 0.487406, 0.600417, 0.728054]|vlm, tm, cp18a|5|
|tricycle|6|000011_002_00000169|0.273997|[0.813573, 0.301801, 0.036085, 0.044575]|vlm, tm, cp18a|7|
|tricycle|7|001147|0.223029|[0.607642, 0.622099, 0.06438, 0.144113]|vlm, tm|8|
|tricycle|8|000002_085_00000001|0.172319|[0.483494, 0.576519, 0.546331, 0.513053]|vlm, tm|9|
|tricycle|9|000011_002_00000253|0.16071|[0.671847, 0.232034, 0.038532, 0.047133]|vlm, tm|10|
|tricycle|10|000011_002_00000337|0.15617|[0.713329, 0.26236, 0.037602, 0.047758]|vlm, tm|6|
|tricycle|11|000011_002_00000337|0.139547|[0.711393, 0.265774, 0.031123, 0.040398]|tm|None|
|tricycle|12|000011_002_00000253|0.136091|[0.66944, 0.236904, 0.032291, 0.041106]|tm, cp18a|11|
|tricycle|13|shuming_59_00000105|0.096709|[0.904766, 0.893362, 0.190447, 0.21313]|vlm, tm|12|
|tricycle|14|000618|0.031588|[0.650572, 0.587407, 0.698856, 0.825186]|tm|13|
|tricycle|15|000007_008_00000247|0.029424|[0.602831, 0.449516, 0.200248, 0.183174]|tm|14|
|uav|1|shuming_795_00000006|0.763333|[0.109445, 0.445391, 0.122106, 0.122445]|vlm, tm, cp18a|1|
|uav|2|000241|0.740028|[0.648504, 0.464981, 0.110045, 0.094842]|vlm, tm, cp18a|2|
|uav|3|00000246|0.718096|[0.601563, 0.312796, 0.160242, 0.123714]|vlm, tm, cp18a|4|
|uav|4|00000492|0.717816|[0.49133, 0.405274, 0.111186, 0.071978]|vlm, tm, cp18a|3|
|uav|5|00000274|0.716782|[0.676785, 0.408272, 0.086891, 0.082494]|vlm, tm, cp18a|6|
|uav|6|000221|0.716546|[0.366366, 0.584431, 0.070353, 0.09256]|vlm, tm, cp18a|5|
|uav|7|000198|0.713788|[0.298088, 0.866078, 0.132732, 0.124518]|vlm, tm, cp18a|7|
|uav|8|shuming_847_00000075|0.703578|[0.3855, 0.512118, 0.067526, 0.086324]|vlm, tm, cp18a|8|
|uav|9|00000286|0.702971|[0.684615, 0.217817, 0.093323, 0.078281]|vlm, tm, cp18a|9|
|uav|10|00000270|0.702244|[0.406494, 0.240392, 0.083451, 0.069375]|vlm, tm, cp18a|11|
|uav|11|00000213|0.701457|[0.467746, 0.440718, 0.075858, 0.087044]|vlm, tm, cp18a|10|
|uav|12|000240|0.701331|[0.273093, 0.483135, 0.100693, 0.089761]|vlm, tm, cp18a|14|
|uav|13|00000274|0.698017|[0.426886, 0.211614, 0.110192, 0.095959]|vlm, tm, cp18a|12|
|uav|14|00000493|0.695993|[0.495429, 0.403313, 0.132672, 0.076414]|vlm, tm, cp18a|13|
|uav|15|00000492|0.695506|[0.717197, 0.1419, 0.095498, 0.088765]|vlm, tm, cp18a|15|

# Swarm outcome variance under 05a and 05a2

Completed GPU holds used 4.473888888888889 of 4.5 GPU-hours.

The remaining GPU allowance is divided among unfinished T1 and T2 cells at dispatch. Every measured task includes all three chains. Optional T4 uses time left after the core cells.

Intervals resample tasks. Allocation intervals condition on the measured engine times. For the keep-all team comparison, outcome variance comes from the all-posts board. The continuous readout allocation gives the all-posts board twice as many readouts as each one-post removal when N = 4.

Earlier-round likelihood calibration fits a nondecreasing curve to the mean outcome over the final boards of the chain. It refits the curve in each bootstrap sample. Changed boards are scored by interpolating within the fitted range and clipping to the endpoints outside that range.

## Unmeasured cells

| Base | Task | Reason |
| --- | --- | --- |
| gemma4_12b | T1 | A49 closed the pilot before Gemma P-1 |
| gemma4_12b | T2 | A49 closed the pilot before Gemma P-1 |
| gemma4_12b | T4 | A49 closed the pilot before Gemma P-1 |

## qwen35_9b on T1

200 of 200 tasks have measurements under 05a and 05a2. 0 had gold answers over 64 tokens and 0 had no gold answer.
The context cap cut 0 boards. It also cut 0 earlier likelihood boards. 48 of 38400 readouts were unparsable.
The completion cap cut 228 of 38400 readouts (0.6%) and 206 of 7200 posts (2.9%).

| Engine time | Median seconds | Repeat range |
|---|---|---|
| One chain with one readout | 4.809700679033995 | 4.671568118035793 to 5.254188563674688 |
| Marginal board prefill | 0.022891483704249063 | 0.022803518176078796 to 0.023095146069924036 |
| Marginal readout decode | 0.013457359754697987 | 0.013414335773358274 to 0.013488838208335368 |

### All measured tasks under half writes (200)

| Measure | Estimate | 95% interval |
|---|---|---|
| Readout success probability | 0.2414453125 | [0.1965234375, 0.28761816406249996] |
| Outcome variance | 0.18314947357177735 | [0.1579019760131836, 0.20489395572662353] |
| Between tasks | 0.08678490413493248 | [0.0623242878362761, 0.11063065871042226] |
| Between chains | 0.052695231119791665 | [0.03749956868489584, 0.06960654296874999] |
| Between boards | 0.024356770833333333 | [0.018015462239583335, 0.03123076171875] |
| Between readouts | 0.0198828125 | [0.015442382812499997, 0.0248046875] |
| Share of tasks always wrong | 0.475 | [0.405, 0.54] |
| Share of tasks always correct | 0.06 | [0.03, 0.095] |
| Post contrast noise | 0.00031067314410373673 | [0.00024127912650586463, 0.00038757884375671805] |
| Post contrast variance after noise subtraction | 0.005013601793357176 | [0.0036344023913871958, 0.006481580602643089] |
| Team reward reliability proxy | 0.027374371848206902 | [0.020154601506632595, 0.035453197212680275] |
| Likelihood explained board variance | 0.2293235554648936 | [0.16070937997792853, 0.3074004743384734] |
| Likelihood and outcome contrast correlation | 0.48735399254730905 | [0.40879919459408237, 0.5656788032485504] |
| Optimal boards | 31.948979470962097 | [31.354675965184676, 32.731053248679444] |
| Optimal readouts | 1.1783819821562618 | [1.0105474672997872, 1.3895569219396047] |
| Minimum variance times cost | 0.03812526576717552 | [0.028328769645271142, 0.04840546953026961] |
| Gain over team outcome | 23.73775115115372 | [18.80196397489985, 31.282260148710044] |

### Tasks with both correct and incorrect readouts under half writes (93)

| Measure | Estimate | 95% interval |
|---|---|---|
| Readout success probability | 0.39020497311827956 | [0.3292170698924731, 0.4513608870967742] |
| Outcome variance | 0.2379450520720423 | [0.22083319078388758, 0.24763423669598722] |
| Between tasks | 0.030440863296772723 | [-0.00027122265716309683, 0.05878338200737238] |
| Between chains | 0.11332307767697132 | [0.08418212453096997, 0.14495817232302866] |
| Between boards | 0.05238015232974911 | [0.040862035170250895, 0.0648082577284946] |
| Between readouts | 0.04275873655913978 | [0.035001540098566306, 0.050767249103942653] |
| Share of tasks always wrong | 0.0 | [0.0, 0.0] |
| Share of tasks always correct | 0.0 | [0.0, 0.0] |
| Post contrast noise | 0.0006681246913395996 | [0.0005469191296749048, 0.0007932873787367884] |
| Post contrast variance after noise subtraction | 0.01065080833410216 | [0.008137300531513963, 0.013300576989787373] |
| Team reward reliability proxy | 0.04476162980215041 | [0.03449487628060272, 0.05622193960331187] |
| Likelihood explained board variance | 0.32232272352023333 | [0.24344248854853984, 0.4541743102626889] |
| Likelihood and outcome contrast correlation | 0.5705085691653228 | [0.496145866160152, 0.6824552178501138] |
| Optimal boards | 32.14505310982486 | [31.557950593471425, 32.90858446240997] |
| Optimal readouts | 1.1783819821562616 | [1.0068818998724651, 1.387749650912254] |
| Minimum variance times cost | 0.08119628068093555 | [0.06391794301027043, 0.09902733396544808] |
| Gain over team outcome | 14.725695174375275 | [12.117765899982295, 18.38462494434589] |

### Half writes

| Measure | Estimate | 95% interval |
|---|---|---|
| Accuracy averaged over all 16 boards | 0.2414453125 | [0.1965234375, 0.28761816406249996] |
| Between readouts | 0.0198828125 | [0.015442382812499997, 0.0248046875] |
| Post contrast variance after noise subtraction | 0.005013601793357176 | [0.0036344023913871958, 0.006481580602643089] |
| Half-write signal per variance-time | 0.13150339263139527 | [0.12687731124930732, 0.13513087160830078] |
| Leave-one-out contrast variance after noise subtraction | 0.02030561092870544 | [0.014258382924874921, 0.02677709579229205] |
| Leave-one-out contrast noise | 0.010731340877110694 | [0.007935181656504064, 0.013761288793777358] |
| Leave-one-out and inclusion contrast correlation | 0.7879532116264797 | [0.7258109065058708, 0.8393975543276821] |
| Leave-one-out likelihood and outcome contrast correlation | 0.39341155205022 | [0.30256449744135344, 0.4775974984835985] |
| First-order Walsh mean square after noise subtraction | 0.0050665283203125 | [0.003663726806640625, 0.00657752990722656] |
| Second-order Walsh mean square after noise subtraction | 0.00031941731770833334 | [0.00021525065104166668, 0.0004361979166666667] |

#### Round 1 likelihood scores

| Measure | Estimate | 95% interval |
|---|---|---|
| Chain outcome variance explained by monotone likelihood fit | 0.49470222975162126 | [0.4017467297387077, 0.615869632564214] |
| Post likelihood contrast variance on the probability scale | 0.035627315685427687 | [0.026998076147262514, 0.04694609326436606] |
| Mean probability contrast for written posts | 0.036714167610385186 | [0.020664161270801507, 0.051923742140647745] |

#### Round 2 likelihood scores

| Measure | Estimate | 95% interval |
|---|---|---|
| Chain outcome variance explained by monotone likelihood fit | 0.6828550974520116 | [0.591766521338186, 0.7883454084496064] |
| Post likelihood contrast variance on the probability scale | 0.020304629654442036 | [0.015021814179068982, 0.027899477597425837] |
| Mean probability contrast for written posts | 0.015598932679175425 | [0.006493224483397324, 0.026628655981809357] |

### Keep-all writes in earlier rounds

| Measure | Estimate | 95% interval |
|---|---|---|
| Accuracy averaged over all 16 boards | 0.296796875 | [0.24265429687499998, 0.35203125] |
| Between readouts | 0.029869791666666666 | [0.022369791666666666, 0.03794270833333333] |
| Post contrast variance after noise subtraction | 0.003777229267704422 | [0.0024971401324409416, 0.005198280280363475] |
| Leave-one-out contrast variance after noise subtraction | 0.017034704839382565 | [0.008585642534939509, 0.02668724740561118] |
| Leave-one-out contrast noise | 0.014011818158114309 | [0.00972273610241969, 0.018793335419274092] |
| Leave-one-out and inclusion contrast correlation | 0.6610368637713546 | [0.5601292237535065, 0.7460062863495142] |
| Leave-one-out likelihood and outcome contrast correlation | 0.11604276037464911 | [0.061307773996049385, 0.21687073506199414] |
| First-order Walsh mean square after noise subtraction | 0.003819173177083333 | [0.002521453857421875, 0.0052783203125] |
| Second-order Walsh mean square after noise subtraction | 0.0003181966145833334 | [0.0001619466145833334, 0.0004915364583333334] |
| Accuracy with all posts written (plain I5) | 0.31625 | [0.2575, 0.3775] |
| Outcome variance | 0.2162359375 | [0.19119375, 0.23499375000000003] |
| Optimal total keep-all readouts | 75.81310386736088 | [61.09019988510466, 104.08098632861733] |
| Minimum keep-all variance times cost | 0.12186846495680868 | [0.06805348024216862, 0.18071346739793426] |
| Keep-all signal per variance-time | 0.13977943223802664 | [0.12341339386539668, 0.14962468657578767] |
| Team outcome signal per variance-time | 0.015182961047316946 | [0.00812074168669235, 0.02297193443988734] |

#### Round 1 likelihood scores

| Measure | Estimate | 95% interval |
|---|---|---|
| Chain outcome variance explained by monotone likelihood fit | 0.5721334910376097 | [0.4654960646223871, 0.7112600769024517] |
| Post likelihood contrast variance on the probability scale | 0.027792303985128754 | [0.02085790594319113, 0.03872701888738606] |
| Mean probability contrast for written posts | 0.027910077444498044 | [0.015147589269949132, 0.0414673824622327] |

#### Round 2 likelihood scores

| Measure | Estimate | 95% interval |
|---|---|---|
| Chain outcome variance explained by monotone likelihood fit | 0.7207593773773652 | [0.6217906555165723, 0.8447737784932609] |
| Post likelihood contrast variance on the probability scale | 0.01134057049815519 | [0.007977206421960925, 0.01808795896067482] |
| Mean probability contrast for written posts | 0.013261800895018678 | [0.004995029567681552, 0.021568023771213595] |

## qwen35_9b on T2

20 of 200 tasks have measurements under 05a and 05a2. 0 had gold answers over 64 tokens and 0 had no gold answer.
The context cap cut 0 boards. It also cut 0 earlier likelihood boards. 67 of 3840 readouts were unparsable.
The cell reached its share of the GPU allowance.
The completion cap cut 82 of 3840 readouts (2.1%) and 543 of 720 posts (75.4%).
The checker recorded 1 timeout, 0 crash, 0 kill across 3840 answers.

| Engine time | Median seconds | Repeat range |
|---|---|---|
| One chain with one readout | 79.84992780536413 | 79.19607425108552 to 80.96653241664171 |
| Marginal board prefill | 0.22940982629855475 | 0.22880063553651173 to 0.22947638854384422 |
| Marginal readout decode | 0.1144581211306024 | 0.11445098132452311 to 0.11459256334717031 |

### All measured tasks under half writes (20)

| Measure | Estimate | 95% interval |
|---|---|---|
| Readout success probability | 0.317578125 | [0.16678710937500002, 0.48046875] |
| Outcome variance | 0.21672225952148436 | [0.13896916580200197, 0.24909530639648436] |
| Between tasks | 0.07052066200657894 | [-0.021833825362356084, 0.15111716822574014] |
| Between chains | 0.12687581380208332 | [0.0475, 0.2174227701822915] |
| Between boards | 0.006640625 | [-0.0002998046874999999, 0.01651139322916665] |
| Between readouts | 0.019401041666666664 | [0.007421875, 0.03450520833333333] |
| Share of tasks always wrong | 0.45 | [0.25, 0.65] |
| Share of tasks always correct | 0.05 | [0.0, 0.15] |
| Post contrast noise | 0.0003032308454533542 | [0.00011592840998427673, 0.0005387856025615828] |
| Post contrast variance after noise subtraction | 0.001507248468618973 | [2.1604142099056668e-05, 0.0037087718395816963] |
| Team reward reliability proxy | 0.0069547469279202245 | [0.00011653116480197708, 0.01683953616440609] |
| Likelihood explained board variance | 0.03371457024169668 | [0.0007153997027049089, 0.11867412326892622] |
| Likelihood and outcome contrast correlation | 0.2041910380482893 | [-0.010753218834740145, 0.36358401171842414] |
| Optimal boards | 39.160056367332416 | [34.417234589612086, 46.70768387567961] |
| Optimal readouts | 2.4198628257885395 | [1.599092379366219, 6.7978330994994085] |
| Minimum variance times cost | 0.18755366825796724 | [0.01988955775535574, 0.4403509753355894] |
| Gain over team outcome | 92.90999541551035 | [40.64541711671835, 805.0072784467956] |

### Tasks with both correct and incorrect readouts under half writes (10)

| Measure | Estimate | 95% interval |
|---|---|---|
| Readout success probability | 0.53515625 | [0.37263671875000004, 0.69765625] |
| Outcome variance | 0.2487640380859375 | [0.20937255859375, 0.2499945068359375] |
| Between tasks | -0.04923502604166667 | [-0.1700562540690104, 0.0643602159288194] |
| Between chains | 0.25375162760416664 | [0.12138387044270835, 0.3832796223958333] |
| Between boards | 0.013281249999999994 | [-0.0004954427083333329, 0.030755208333333336] |
| Between readouts | 0.038802083333333334 | [0.01927083333333333, 0.06171875] |
| Share of tasks always wrong | 0.0 | [0.0, 0.0] |
| Share of tasks always correct | 0.0 | [0.0, 0.0] |
| Post contrast noise | 0.0006066430973101266 | [0.000300076641613924, 0.000967631279667721] |
| Post contrast variance after noise subtraction | 0.0029850054390822794 | [8.653085443037977e-05, 0.006661338323279272] |
| Team reward reliability proxy | 0.011999344688443615 | [0.00034741026178509754, 0.02875314326840956] |
| Likelihood explained board variance | 0.07000619768617372 | [0.001998687833028689, 0.23194955814912196] |
| Likelihood and outcome contrast correlation | 0.2775848295125846 | [-0.013866073494339756, 0.4708789560335405] |
| Optimal boards | 39.35302924759 | [33.60731779320589, 46.4292376509127] |
| Optimal readouts | 2.41986282578854 | [1.6331523797064755, 7.4988063465498085] |
| Minimum variance times cost | 0.37216618936739315 | [0.04175756324328822, 0.8034478074539022] |
| Gain over team outcome | 54.01388821674494 | [24.169987905231864, 464.4661806450934] |

### Half writes

| Measure | Estimate | 95% interval |
|---|---|---|
| Accuracy averaged over all 16 boards | 0.317578125 | [0.16678710937500002, 0.48046875] |
| Between readouts | 0.019401041666666664 | [0.007421875, 0.03450520833333333] |
| Post contrast variance after noise subtraction | 0.001507248468618973 | [2.1604142099056668e-05, 0.0037087718395816963] |
| Half-write signal per variance-time | 0.00803635824678116 | [0.005660716460418391, 0.008688574784322318] |
| Leave-one-out contrast variance after noise subtraction | 0.00800412735849057 | [2.168404344971009e-19, 0.018317732900943396] |
| Leave-one-out contrast noise | 0.008495479559748425 | [0.0023142688679245282, 0.016230653007075452] |
| Leave-one-out and inclusion contrast correlation | 0.681666172141414 | [0.07784342997468859, 0.8973523393993336] |
| Leave-one-out likelihood and outcome contrast correlation | 0.0705111033125009 | [-0.06332280617975992, 0.1955319463945317] |
| First-order Walsh mean square after noise subtraction | 0.0015218098958333333 | [2.44140625e-05, 0.00377619425455729] |
| Second-order Walsh mean square after noise subtraction | 8.138020833333345e-06 | [-0.00010986328124999998, 0.0001749674479166667] |

#### Round 1 likelihood scores

| Measure | Estimate | 95% interval |
|---|---|---|
| Chain outcome variance explained by monotone likelihood fit | 0.36793594311466105 | [0.17058177611573058, 0.7205936391247301] |
| Post likelihood contrast variance on the probability scale | 0.012516028279286051 | [0.004751671366037137, 0.05936854075947066] |
| Mean probability contrast for written posts | -0.03901224978445628 | [-0.11336854804177364, -0.003717680200643915] |

#### Round 2 likelihood scores

| Measure | Estimate | 95% interval |
|---|---|---|
| Chain outcome variance explained by monotone likelihood fit | 0.40337180225424285 | [0.23767361892582692, 0.7526863682998675] |
| Post likelihood contrast variance on the probability scale | 0.009482320516331997 | [0.0038817238509877322, 0.03001890353062704] |
| Mean probability contrast for written posts | -0.021927395910338033 | [-0.05358487371287768, 0.013523084698553588] |

### Keep-all writes in earlier rounds

| Measure | Estimate | 95% interval |
|---|---|---|
| Accuracy averaged over all 16 boards | 0.328125 | [0.15, 0.521875] |
| Between readouts | 0.018749999999999996 | [0.006770833333333333, 0.03333333333333333] |
| Post contrast variance after noise subtraction | 0.003391803467827004 | [-5.5214926160337594e-05, 0.0086140667235298] |
| Leave-one-out contrast variance after noise subtraction | 0.011392405063291141 | [-0.004687499999999997, 0.036669303797468356] |
| Leave-one-out contrast noise | 0.009137658227848101 | [0.0, 0.022062895569620253] |
| Leave-one-out and inclusion contrast correlation | 0.7898268148977308 | [0.1851650200383346, 0.8692773513916138] |
| Leave-one-out likelihood and outcome contrast correlation | 0.4283370599580613 | [-0.03585834646445272, 0.6113591717896059] |
| First-order Walsh mean square after noise subtraction | 0.00341796875 | [-4.882812499999997e-05, 0.008756510416666667] |
| Second-order Walsh mean square after noise subtraction | 0.0007080078125 | [-4.069010416666665e-05, 0.0017822265624999997] |
| Accuracy with all posts written (plain I5) | 0.35 | [0.1625, 0.5625] |
| Outcome variance | 0.22749999999999998 | [0.13609375, 0.24984375] |
| Optimal total keep-all readouts | 102.23730103489572 | [42.67425454275304, 830.5447734584351] |
| Minimum keep-all variance times cost | 1.20607697622123 | [0.03800989058401019, 3.5243691494779976] |
| Keep-all signal per variance-time | 0.009445835786522335 | [0.001641201115415757, 0.010999496093761893] |
| Team outcome signal per variance-time | 0.0005972257817266865 | [-0.00025558148674913596, 0.00182838368047204] |

#### Round 1 likelihood scores

| Measure | Estimate | 95% interval |
|---|---|---|
| Chain outcome variance explained by monotone likelihood fit | 0.6166174664476702 | [0.33265385746648285, 0.9858122821660196] |
| Post likelihood contrast variance on the probability scale | 0.025800205922313562 | [0.0033758340333218265, 0.06893117871303926] |
| Mean probability contrast for written posts | 0.002064916705468936 | [-0.03271599623699511, 0.04087472974749944] |

#### Round 2 likelihood scores

| Measure | Estimate | 95% interval |
|---|---|---|
| Chain outcome variance explained by monotone likelihood fit | 0.6844976504385214 | [0.42827708829333533, 0.9988070028930179] |
| Post likelihood contrast variance on the probability scale | 0.0026916771280256174 | [0.00048122968823773894, 0.022300478751456132] |
| Mean probability contrast for written posts | -0.007498735213902291 | [-0.035888587384886254, 0.0019757007229728243] |

## qwen35_9b on T4

3 of 200 tasks have measurements under 05a and 05a2. 3 had gold answers over 64 tokens and 0 had no gold answer.
The context cap cut 0 boards. It also cut 0 earlier likelihood boards. 4 of 576 readouts were unparsable.
The cell reached its share of the GPU allowance.
For likelihood scoring, each APPS task uses the first solution in the pinned source record.
The completion cap cut 0 of 576 readouts (0.0%) and 98 of 108 posts (90.7%).

| Engine time | Median seconds | Repeat range |
|---|---|---|
| One chain with one readout | 25.921326242387295 | 25.75446516275406 to 25.927669867873192 |
| Marginal board prefill | 0.07527933393915494 | 0.07512519930799802 to 0.0753059965868791 |
| Marginal readout decode | 0.10595664828637354 | 0.1058833962418173 to 0.10604782252196679 |

### All measured tasks under half writes (3)

| Measure | Estimate | 95% interval |
|---|---|---|
| Readout success probability | 0.0 | [0.0, 0.0] |
| Outcome variance | 0.0 | [0.0, 0.0] |
| Between tasks | 0.0 | [0.0, 0.0] |
| Between chains | 0.0 | [0.0, 0.0] |
| Between boards | 0.0 | [0.0, 0.0] |
| Between readouts | 0.0 | [0.0, 0.0] |
| Share of tasks always wrong | 1.0 | [1.0, 1.0] |
| Share of tasks always correct | 0.0 | [0.0, 0.0] |
| Post contrast noise | 0.0 | [0.0, 0.0] |
| Post contrast variance after noise subtraction | 0.0 | [0.0, 0.0] |
| Team reward reliability proxy | Undefined |  |
| Likelihood explained board variance | Undefined |  |
| Likelihood and outcome contrast correlation | Undefined |  |
| Optimal readouts | Undefined |  |
| Upper bound on gain | Undefined |  |

The post contrast variance is indistinguishable from zero at the 95% level.

### Half writes

| Measure | Estimate | 95% interval |
|---|---|---|
| Accuracy averaged over all 16 boards | 0.0 | [0.0, 0.0] |
| Between readouts | 0.0 | [0.0, 0.0] |
| Post contrast variance after noise subtraction | 0.0 | [0.0, 0.0] |
| Half-write signal per variance-time | Undefined |  |
| Leave-one-out contrast variance after noise subtraction | 0.0 | [0.0, 0.0] |
| Leave-one-out contrast noise | 0.0 | [0.0, 0.0] |
| Leave-one-out and inclusion contrast correlation | Undefined |  |
| Leave-one-out likelihood and outcome contrast correlation | Undefined |  |
| First-order Walsh mean square after noise subtraction | 0.0 | [0.0, 0.0] |
| Second-order Walsh mean square after noise subtraction | 0.0 | [0.0, 0.0] |

#### Round 1 likelihood scores

| Measure | Estimate | 95% interval |
|---|---|---|
| Chain outcome variance explained by monotone likelihood fit | Undefined |  |
| Post likelihood contrast variance on the probability scale | 0.0 | [0.0, 0.0] |
| Mean probability contrast for written posts | 0.0 | [0.0, 0.0] |

#### Round 2 likelihood scores

| Measure | Estimate | 95% interval |
|---|---|---|
| Chain outcome variance explained by monotone likelihood fit | Undefined |  |
| Post likelihood contrast variance on the probability scale | 0.0 | [0.0, 0.0] |
| Mean probability contrast for written posts | 0.0 | [0.0, 0.0] |

### Keep-all writes in earlier rounds

| Measure | Estimate | 95% interval |
|---|---|---|
| Accuracy averaged over all 16 boards | 0.0 | [0.0, 0.0] |
| Between readouts | 0.0 | [0.0, 0.0] |
| Post contrast variance after noise subtraction | 0.0 | [0.0, 0.0] |
| Leave-one-out contrast variance after noise subtraction | 0.0 | [0.0, 0.0] |
| Leave-one-out contrast noise | 0.0 | [0.0, 0.0] |
| Leave-one-out and inclusion contrast correlation | Undefined |  |
| Leave-one-out likelihood and outcome contrast correlation | Undefined |  |
| First-order Walsh mean square after noise subtraction | 0.0 | [0.0, 0.0] |
| Second-order Walsh mean square after noise subtraction | 0.0 | [0.0, 0.0] |
| Accuracy with all posts written (plain I5) | 0.0 | [0.0, 0.0] |
| Outcome variance | 0.0 | [0.0, 0.0] |
| Optimal total keep-all readouts | Undefined |  |
| Minimum keep-all variance times cost | 0.0 | [0.0, 0.0] |
| Keep-all signal per variance-time | Undefined |  |
| Team outcome signal per variance-time | Undefined |  |

#### Round 1 likelihood scores

| Measure | Estimate | 95% interval |
|---|---|---|
| Chain outcome variance explained by monotone likelihood fit | Undefined |  |
| Post likelihood contrast variance on the probability scale | 0.0 | [0.0, 0.0] |
| Mean probability contrast for written posts | 0.0 | [0.0, 0.0] |

#### Round 2 likelihood scores

| Measure | Estimate | 95% interval |
|---|---|---|
| Chain outcome variance explained by monotone likelihood fit | Undefined |  |
| Post likelihood contrast variance on the probability scale | 0.0 | [0.0, 0.0] |
| Mean probability contrast for written posts | 0.0 | [0.0, 0.0] |

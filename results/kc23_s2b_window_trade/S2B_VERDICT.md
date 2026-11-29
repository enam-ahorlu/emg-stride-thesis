# KC-S2b verdict

Descriptive only (no halting letters). Rows lead with the transductive and balanced25 conditions; the causal-100 rows are reported separately.

| condition | model | accuracy_250 | accuracy_400 | accuracy_gain_pp | delay_median_250_s | delay_median_400_s | added_delay_paired_median_ms | n_paired |
|---|---|---|---|---|---|---|---|---|
| transductive | SVM | 0.7938 | 0.8278 | 3.4078 | 0.3250 | 0.4100 | 75.0000 | 727 |
| transductive | RESNET_SE_CD | 0.7189 | 0.7706 | 5.1773 | 0.4050 | 0.5000 | 75.0000 | 862 |
| transductive | soft | 0.8151 | 0.8435 | 2.8451 | 0.3400 | 0.4200 | 75.0000 | 820 |
| causal_balanced25 | SVM | 0.7557 | 0.7979 | 4.2172 | 0.3000 | 0.4000 | 75.0000 | 671 |
| causal_balanced25 | RESNET_SE_CD | 0.6754 | 0.7481 | 7.2622 | 0.4400 | 0.5400 | 75.0000 | 839 |
| causal_balanced25 | soft | 0.7735 | 0.8177 | 4.4220 | 0.3700 | 0.4400 | 100.0000 | 805 |
| causal100 | SVM | 0.6565 | 0.6614 | 0.4900 | 0.0700 | 0.1300 | 50.0000 | 478 |
| causal100 | RESNET_SE_CD | 0.2294 | 0.2496 | 2.0152 | 0.6300 | 0.5500 | 25.0000 | 252 |
| causal100 | soft | 0.4052 | 0.3595 | -4.5783 | 0.6825 | 0.5900 | 125.0000 | 348 |

Reading 2 (S2b, 400 ms against 250 ms; the locked SVM and ResNet-SE+CD, lead conditions):

- transductive, SVM: 400 ms adds +75 ms paired median delay (727 transitions) for a +3.41 pt accuracy change (0.794 to 0.828): does not meet the reading
- transductive, RESNET_SE_CD: 400 ms adds +75 ms paired median delay (862 transitions) for a +5.18 pt accuracy change (0.719 to 0.771): does not meet the reading
- causal_balanced25, SVM: 400 ms adds +75 ms paired median delay (671 transitions) for a +4.22 pt accuracy change (0.756 to 0.798): does not meet the reading
- causal_balanced25, RESNET_SE_CD: 400 ms adds +75 ms paired median delay (839 transitions) for a +7.26 pt accuracy change (0.675 to 0.748): does not meet the reading

So: no lead cell shows at least 100 ms added median delay for less than a 2-point accuracy gain, so the trade is reported as measured.

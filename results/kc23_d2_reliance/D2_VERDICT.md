# KC-D2 verdict

**Outcome: O-M**

Report per measure; permutation reliance is the reliance measure, occlusion the robustness measure.

Reduction factors (per realization, then mean and SD over 5 realizations; paired Wilcoxon on realization-averaged per-subject sums, n = 40):

| comparison | mean factor | SD | per realization | Wilcoxon p |
|---|---|---|---|---|
| permutation reliance, R2 against R1 | 1.43 | 0.04 | 1.420;1.445;1.475;1.383;1.451 | 1.82e-12 |
| zeroing occlusion, R3 against R1 (the cross-check) | 2.21 | 0.10 | 2.254;2.117;2.095;2.323;2.262 | 1.82e-12 |
| attenuation at alpha 0.5, R2 against R1 | 4.16 | 0.91 | 4.454;3.729;5.426;2.978;4.234 | 1.82e-12 |
| zeroing occlusion, R2 against R1 (C17) | 5.52 | 0.63 | 5.810;5.077;6.223;4.667;5.809 | 1.82e-12 |
| zeroing occlusion, R5 against R4 (C17) | 5.70 | 0.29 | 5.998;5.304;5.528;5.710;5.956 | 1.82e-12 |
| permutation reliance, R5 against R4 | 1.40 | 0.02 | 1.388;1.404;1.374;1.440;1.404 | 3.64e-12 |
| attenuation at alpha 0.5, R5 against R4 | 3.96 | 0.51 | 4.732;3.494;3.488;4.071;4.016 | 3.46e-11 |

Residual caveat: permuting one channel breaks cross-channel coherence, so it is not perfectly in-distribution either. It is the closest standard probe.

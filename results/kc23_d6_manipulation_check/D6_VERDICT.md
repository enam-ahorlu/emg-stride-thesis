# KC-D6 verdict

- **manipulation_adv_marginal: G-WEAK**
- **manipulation_sfc: G-FAIL**
- **manipulation_advps: G-WEAK**

SFC raw penultimate norm by weight (descriptive, not a stop condition): 9.3888;9.3880;9.3394;9.3573;9.3795

### adv_marginal (seed 42)

```
   knob     f1  domain_probe  subject_probe  silhouette  class_probe  embed_norm  diverged
 0.0000 0.8224        0.8230         0.6675      0.2488       0.9228      9.3605     False
 0.0300 0.8263        0.8129         0.6571      0.2443       0.9198      9.3928     False
 0.1000 0.8200        0.8186         0.6653      0.2267       0.9186      9.7905     False
 0.3000 0.7878        0.8290         0.6545      0.1611       0.9068     11.5648     False
 1.0000 0.7224        0.8208         0.6254      0.1067       0.8795     13.7685     False
 3.0000 0.6826        0.8150         0.6046      0.0621       0.8607     13.4808     False
10.0000 0.6308        0.7967         0.5552      0.0679       0.8368     14.8178     False
```

### sfc (seed 42)

```
     knob     f1  domain_probe  subject_probe  silhouette  class_probe  embed_norm  diverged
   0.1000 0.8277        0.8278         0.6723      0.2507       0.9231      9.3888     False
   1.0000 0.8270        0.8284         0.6716      0.2481       0.9224      9.3880     False
  10.0000 0.8240        0.8263         0.6669      0.2524       0.9220      9.3394     False
 100.0000 0.8345        0.8277         0.6695      0.2540       0.9242      9.3573     False
1000.0000 0.8269        0.8234         0.6705      0.2511       0.9225      9.3795     False
```

### advps (seed 42)

```
   knob     f1  domain_probe  subject_probe  silhouette  class_probe  embed_norm  diverged
 0.1000 0.8502        0.7866         0.5797      0.2623       0.9245      9.9943     False
 1.0000 0.7872        0.7981         0.5610      0.1403       0.8977     14.3032     False
10.0000 0.6823        0.7804         0.4892      0.0902       0.8526     16.4959     False
```

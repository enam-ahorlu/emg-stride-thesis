"""Deep-tier figures (CD frontier): model comparison, CNN adaptation, ensemble combiners."""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))  # restructure: src on sys.path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common.plot_theme import thesis_style
from common.headline_results import headline
import numpy as np, os
OUT="figures/report_figs/new_experiments"; os.makedirs(OUT, exist_ok=True)
thesis_style()

# ---- Fig 4.3: model comparison (ResNet-SE+CD 0.840, Ensemble 0.858) ----
models=["LDA","SimpleEMG\nCNN","ResNet\n(no SE)","RF","SVM","ResNet-SE","Ensemble\n(best: soft)"]
KEYS=["siat_lda","siat_cnn","siat_resnet","siat_rf","siat_svm","siat_resnet_se","ens_cd_svm_resnet_soft"]
f1,sd=zip(*[headline(k) for k in KEYS])   # mean and SD read from the result files (common/headline_results.py)
colors=["#9e9e9e","#8fb8de","#8fb8de","#f0a860","#e07b39","#2e6f9e","#3a923a"]
order=np.argsort(f1)
fig,ax=plt.subplots(figsize=(8.4,4.3)); x=np.arange(len(models))
ax.bar(x,[f1[i] for i in order],yerr=[sd[i] for i in order],capsize=3,
       color=[colors[i] for i in order],edgecolor="black",linewidth=0.4,error_kw={"elinewidth":0.8})
ax.set_xticks(x); ax.set_xticklabels([models[i] for i in order])
ax.set_ylabel("LOSO macro-F1"); ax.set_ylim(0.60,0.92)
ax.axhline(headline("siat_svm")[0],ls="--",lw=0.8,color="#666",zorder=0)
ax.text(0.02,headline("siat_svm")[0]+0.002,f"best classical (SVM {headline('siat_svm')[0]:.3f})",fontsize=8,color="#555",transform=ax.get_yaxis_transform())
for i,idx in enumerate(order): ax.text(i,f1[idx]+sd[idx]+0.004,f"{f1[idx]:.3f}",ha="center",fontsize=8.5)
plt.title("Cross-subject (LOSO) macro-F1 by model, per-subject normalization",fontsize=11,pad=12)
plt.tight_layout(); plt.savefig(f"{OUT}/model_comparison_loso.png"); plt.close(); print("wrote model_comparison_loso.png")

# ---- Fig 4.19: CNN-side adaptation on the ResNet-SE+CD backbone ----
meth=["Global norm\n(no adaptation)","AdaBN\n(label-free)","Deep CORAL\n(learned)","Per-subject norm\n(label-free)"]
HB=[headline(k) for k in ["cd_global_no_adaptation","cd_adabn","cd_deep_coral","siat_resnet_se_cd"]]
f1b=[h[0] for h in HB]; sdb=[None]+[h[1] for h in HB[1:]]; colb=["#9e9e9e","#8fb8de","#f0a860","#2e6f9e"]
fig,ax=plt.subplots(figsize=(7.4,4.3)); x=np.arange(len(meth))
ax.bar(x,f1b,yerr=[0 if s is None else s for s in sdb],capsize=3,color=colb,edgecolor="black",linewidth=0.4,error_kw={"elinewidth":0.8})
ax.set_xticks(x); ax.set_xticklabels(meth); ax.set_ylabel("LOSO macro-F1"); ax.set_ylim(0.60,0.92)
for i,(v,s) in enumerate(zip(f1b,sdb)): ax.text(i,v+(s or 0)+0.004,f"{v:.3f}",ha="center",fontsize=8.5)
plt.title("CNN-side adaptation on the ResNet-SE+CD backbone (SIAT, LOSO, n=40)",fontsize=11,pad=12)
plt.tight_layout(); plt.savefig(f"{OUT}/cnn_adaptation_loso.png"); plt.close(); print("wrote cnn_adaptation_loso.png")

# ---- Fig 4.12: ensemble combiner / composition ----
lab=["Best single\n(ResNet-SE+CD)","Classical soft\n(SVM+RF)","3-model soft\n(+ResNet-SE+CD)","Best soft\n(SVM+ResNet-SE+CD)"]
HV=[headline(k) for k in ["siat_resnet_se_cd","ens_svm_rf_soft","ens_cd_svm_rf_resnet_soft","ens_cd_svm_resnet_soft"]]
v=[h[0] for h in HV]; s=[h[1] for h in HV]
col=["#2e6f9e","#9e9e9e","#8fb8de","#3a923a"]
fig,ax=plt.subplots(figsize=(7.8,4.3)); x=np.arange(len(lab))
ax.bar(x,v,yerr=s,capsize=3,color=col,edgecolor="black",linewidth=0.4,error_kw={"elinewidth":0.8})
ax.set_xticks(x); ax.set_xticklabels(lab,fontsize=8.5); ax.set_ylabel("LOSO macro-F1"); ax.set_ylim(0.70,0.95)
for i,(a,b) in enumerate(zip(v,s)): ax.text(i,a+b+0.003,f"{a:.3f}",ha="center",fontsize=9)
plt.title("Ensemble composition (SIAT, LOSO, n=40): soft vote over SVM + ResNet-SE+CD",fontsize=10,pad=14)
plt.tight_layout(); plt.savefig(f"{OUT}/ensemble_combiner_loso.png"); plt.close(); print("wrote ensemble_combiner_loso.png")
print("DONE deeptier CD figs")

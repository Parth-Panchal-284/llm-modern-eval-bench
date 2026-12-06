from pathlib import Path
import json, yaml
import pandas as pd
import matplotlib.pyplot as plt
from nanolm.benchmarks import collect
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"results/final"; FIG=ROOT/"figures"; OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
rows=[]
for p in sorted((ROOT/"outputs/nanolm/hw3_eval_bpb").glob("*/metrics.json")):
    m=json.loads(p.read_text()); label=m["model"].split("/")[-1]; rows.append({"model":label,"hf_model":m["model"],"params":m["params"],"fineweb_bpb":m["val_bpb"],"bytes_per_token":m["bytes_per_token"],"eval_docs":m["eval_docs"],"eval_time_sec":m["eval_time_sec"]})
bpb=pd.DataFrame(rows); bench_root=ROOT/"outputs/nanolm/benchmarks/hw3_small_models"; b=pd.DataFrame(collect(bench_root))
if len(b):
    b=b[~b.task.str.startswith("mmlu_")].copy(); b.to_csv(OUT/"benchmark_long.csv",index=False); preferred={"arc_easy":"acc_norm","arc_challenge":"acc_norm","hellaswag":"acc_norm","mmlu":"acc","gsm8k":"exact_match_flexible-extract"}; prim=b[b.apply(lambda r: preferred.get(r.task)==r.metric,axis=1)].copy()
else: prim=pd.DataFrame()
if len(prim):
    pv=prim.pivot(index="model",columns="task",values="value").reset_index(); se=prim.pivot(index="model",columns="task",values="stderr").reset_index(); pv.columns=["model"]+[f"{x}_score" for x in pv.columns[1:]]; se.columns=["model"]+[f"{x}_stderr" for x in se.columns[1:]]; table=bpb.merge(pv,on="model",how="outer").merge(se,on="model",how="outer")
else: table=bpb
table.to_csv(OUT/"pretrained_eval_summary.csv",index=False)
pub=yaml.safe_load((ROOT/"references/model_card_numbers.yaml").read_text()); comp=[]
if len(prim):
    for model,vals in pub["models"].items():
        for task,key in [("hellaswag","hellaswag"),("mmlu","mmlu"),("gsm8k","gsm8k_5shot")]:
            x=prim[(prim.model==model)&(prim.task==task)]
            if len(x): comp.append({"model":model,"task":task,"ours":float(x.iloc[0].value),"stderr":x.iloc[0].stderr,"published":vals[key],"delta_ours_minus_published":float(x.iloc[0].value)-vals[key]})
pd.DataFrame(comp).to_csv(OUT/"model_card_comparison.csv",index=False)
if len(prim):
    tasks=["arc_easy","arc_challenge","hellaswag","mmlu","gsm8k"]; chance={"arc_easy":.25,"arc_challenge":.25,"hellaswag":.25,"mmlu":.25,"gsm8k":0.0}; fig,axes=plt.subplots(1,len(tasks),figsize=(15,4),sharey=True); models=list(dict.fromkeys(prim.model.tolist()))
    for ax,t in zip(axes,tasks):
        sub=prim[prim.task==t].set_index("model").reindex(models); y=sub.value.astype(float).values; e=pd.to_numeric(sub.stderr,errors="coerce").fillna(0).values; ax.bar(range(len(models)),y,yerr=e,capsize=2); ax.axhline(chance[t],linestyle="--",linewidth=1); ax.set_title(t); ax.set_xticks(range(len(models))); ax.set_xticklabels(models,rotation=70,ha="right",fontsize=7); ax.set_ylim(0,1); ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("accuracy / exact match"); fig.tight_layout(); fig.savefig(FIG/"pretrained_benchmarks.png",dpi=180); plt.close(fig)
print(table.to_string(index=False)); print("[analysis] pretrained evaluation ready")

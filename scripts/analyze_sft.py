from pathlib import Path
import json, math, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
ROOT=Path(__file__).resolve().parents[1]; SW=ROOT/"outputs/nanolm/ft_sweeps/sft_lora_rank"; OUT=ROOT/"results/final"; FIG=ROOT/"figures"; OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True); rows=[]
for p in sorted(SW.glob("*/metrics.json")):
    m=json.loads(p.read_text()); rows.append({"name":m["name"],"seed":m["seed"],"params":m["params"],"trainable_params":m["trainable_params"],"before_nll":m["before_val_response_nll"],"after_nll":m["after_val_response_nll"],"train_time_sec":m["train_time_sec"],"run_dir":str(p.parent)})
df=pd.DataFrame(rows); df.to_csv(OUT/"sft_runs.csv",index=False); order=["r4","r16","r64"]; out=[]; prev=None
for name in order:
    x=df[df.name==name].set_index("seed"); rec={"name":name,"n_seeds":len(x),"answer_nll_mean":x.after_nll.mean(),"answer_nll_std":x.after_nll.std(ddof=1),"trainable_params":x.trainable_params.iloc[0] if len(x) else None,"train_min_mean":x.train_time_sec.mean()/60 if len(x) else None}
    if prev is not None:
        a=df[df.name==prev].set_index("seed").after_nll; common=a.index.intersection(x.index); d=x.loc[common].after_nll-a.loc[common]; rec["delta_vs_previous"]=d.mean(); rec["paired_p"]=stats.ttest_rel(x.loc[common].after_nll,a.loc[common]).pvalue if len(common)>=2 else math.nan
    out.append(rec); prev=name
summ=pd.DataFrame(out); summ.to_csv(OUT/"sft_summary.csv",index=False); parts=[]
for _,r in df.iterrows():
    p=Path(r.run_dir)/"eval_log.jsonl"
    if p.exists(): c=pd.read_json(p,lines=True); c["name"]=r["name"]; c["seed"]=r["seed"]; parts.append(c)
if parts:
    curves=pd.concat(parts,ignore_index=True); fig,ax=plt.subplots(figsize=(7,4.5))
    for name,c in curves.groupby("name"):
        g=c.groupby("step")["val_response_nll"].agg(["mean","std"]).reset_index(); ax.plot(g.step,g["mean"],marker="o",label=name); ax.fill_between(g.step,g["mean"]-g["std"].fillna(0),g["mean"]+g["std"].fillna(0),alpha=.15)
    ax.set_xlabel("optimizer step"); ax.set_ylabel("held-out answer NLL (nats/token)"); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(FIG/"sft_learning_curves.png",dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(6,4)); ax.bar(range(len(summ)),summ.answer_nll_mean,yerr=summ.answer_nll_std.fillna(0),capsize=3); ax.set_xticks(range(len(summ))); ax.set_xticklabels(summ.name); ax.set_ylabel("held-out answer NLL (nats/token)"); ax.set_xlabel("LoRA rank"); ax.grid(axis="y",alpha=.25); fig.tight_layout(); fig.savefig(FIG/"sft_lora_rank.png",dpi=180); plt.close(fig); print(summ.to_string(index=False)); print("[analysis] SFT ready")

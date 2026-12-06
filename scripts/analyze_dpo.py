from pathlib import Path
import json, math, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
ROOT=Path(__file__).resolve().parents[1]; SW=ROOT/"outputs/nanolm/ft_sweeps/dpo_beta"; OUT=ROOT/"results/final"; FIG=ROOT/"figures"; OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True); rows=[]
for p in sorted(SW.glob("*/metrics.json")):
    m=json.loads(p.read_text()); rows.append({"name":m["name"],"seed":m["seed"],"reward_acc":m["after_val_reward_acc"],"reward_margin":m["after_val_reward_margin"],"policy_prefers_chosen":m["after_val_policy_prefers_chosen"],"train_time_sec":m["train_time_sec"],"run_dir":str(p.parent)})
df=pd.DataFrame(rows); df.to_csv(OUT/"dpo_runs.csv",index=False); order=["beta005","beta010","beta050"]; recs=[]; base="beta010"
for name in order:
    x=df[df.name==name].set_index("seed"); r={"name":name,"n_seeds":len(x),"reward_acc_mean":x.reward_acc.mean(),"reward_acc_std":x.reward_acc.std(ddof=1),"reward_margin_mean":x.reward_margin.mean(),"reward_margin_std":x.reward_margin.std(ddof=1),"policy_prefers_chosen_mean":x.policy_prefers_chosen.mean()}
    if name!=base:
        a=df[df.name==base].set_index("seed"); common=a.index.intersection(x.index); da=x.loc[common].reward_acc-a.loc[common].reward_acc; dm=x.loc[common].reward_margin-a.loc[common].reward_margin; r["acc_delta_vs_beta010"]=da.mean(); r["acc_paired_p"]=stats.ttest_rel(x.loc[common].reward_acc,a.loc[common].reward_acc).pvalue if len(common)>=2 else math.nan; r["margin_delta_vs_beta010"]=dm.mean(); r["margin_paired_p"]=stats.ttest_rel(x.loc[common].reward_margin,a.loc[common].reward_margin).pvalue if len(common)>=2 else math.nan
    recs.append(r)
s=pd.DataFrame(recs); s.to_csv(OUT/"dpo_summary.csv",index=False); xs=range(len(s)); fig,ax=plt.subplots(figsize=(6,4)); ax.errorbar(xs,s.reward_acc_mean,yerr=s.reward_acc_std,marker="o"); ax.set_xticks(list(xs)); ax.set_xticklabels(["0.05","0.10","0.50"]); ax.set_xlabel("DPO beta"); ax.set_ylabel("held-out reward accuracy"); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(FIG/"dpo_reward_accuracy.png",dpi=180); plt.close(fig); fig,ax=plt.subplots(figsize=(6,4)); ax.errorbar(xs,s.reward_margin_mean,yerr=s.reward_margin_std,marker="o"); ax.set_xticks(list(xs)); ax.set_xticklabels(["0.05","0.10","0.50"]); ax.set_xlabel("DPO beta"); ax.set_ylabel("held-out reward margin"); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(FIG/"dpo_reward_margin.png",dpi=180); plt.close(fig); print(s.to_string(index=False)); print("[analysis] DPO ready")

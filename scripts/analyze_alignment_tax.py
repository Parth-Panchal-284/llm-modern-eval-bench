from pathlib import Path
import pandas as pd
from scipy import stats
from nanolm.benchmarks import collect
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"results/final"; OUT.mkdir(parents=True,exist_ok=True); base=pd.DataFrame(collect(ROOT/"outputs/nanolm/benchmarks/hw3_small_models")); aft=pd.DataFrame(collect(ROOT/"outputs/nanolm/benchmarks/alignment_tax"))
for d in (base,aft):
    if len(d): d.drop(d[d.task.str.startswith("mmlu_")].index,inplace=True)
preferred={"arc_easy":"acc_norm","arc_challenge":"acc_norm","hellaswag":"acc_norm","mmlu":"acc","gsm8k":"exact_match_flexible-extract"}; rows=[]
for task,metric in preferred.items():
    b=base[(base.model=="SmolLM2-360M")&(base.task==task)&(base.metric==metric)]
    if not len(b): continue
    bv=float(b.iloc[0].value); vals=[]
    for model,seed in [("SFT-r16-s1337",1337),("SFT-r16-s42",42)]:
        x=aft[(aft.model==model)&(aft.task==task)&(aft.metric==metric)]
        if len(x): vals.append((seed,float(x.iloc[0].value)))
    if vals:
        ds=[v-bv for _,v in vals]; p=stats.ttest_1samp(ds,0).pvalue if len(ds)>=2 else float("nan"); rows.append({"task":task,"metric":metric,"base":bv,"sft_mean":sum(v for _,v in vals)/len(vals),"sft_std":pd.Series([v for _,v in vals]).std(ddof=1),"delta_sft_minus_base":sum(ds)/len(ds),"p_delta_zero":p,"n_sft_seeds":len(vals)})
df=pd.DataFrame(rows); df.to_csv(OUT/"alignment_tax_summary.csv",index=False); print(df.to_string(index=False))

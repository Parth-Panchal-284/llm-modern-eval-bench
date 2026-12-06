from __future__ import annotations
from pathlib import Path
import json, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from nanolm.benchmarks import arc_items
MODEL="HuggingFaceTB/SmolLM2-360M"; LIMIT=300; ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"results/final"; OUT.mkdir(parents=True,exist_ok=True); dev="cuda" if torch.cuda.is_available() else "cpu"; tok=AutoTokenizer.from_pretrained(MODEL); model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float32).to(dev).eval(); items=arc_items()[:LIMIT]; char_hits=token_hits=raw_hits=flips=0; examples=[]; t0=time.time()
for idx,it in enumerate(items):
    scores=[]; char_norm=[]; token_norm=[]; token_lengths=[]; char_lengths=[]
    for ch in it["choices"]:
        full=tok(it["context"]+ch,add_special_tokens=False)["input_ids"]; ctx=tok(it["context"],add_special_tokens=False)["input_ids"]; nctx=len(ctx); ids=torch.tensor([full],device=dev)
        with torch.no_grad(): lp=model(ids).logits.float().log_softmax(-1)[0,nctx-1:-1]
        s=lp.gather(-1,ids[0,nctx:,None]).sum().item(); nt=max(1,len(full)-nctx); nc=max(1,len(ch.lstrip(" "))); scores.append(s); char_norm.append(s/nc); token_norm.append(s/nt); token_lengths.append(nt); char_lengths.append(nc)
    arg=lambda a:max(range(len(a)),key=a.__getitem__); pr,pc,pt=arg(scores),arg(char_norm),arg(token_norm); gold=it["label"]; raw_hits+=pr==gold; char_hits+=pc==gold; token_hits+=pt==gold
    if pc!=pt:
        flips+=1
        if len(examples)<12: examples.append({"index":idx,"gold":gold,"char_pred":pc,"token_pred":pt,"choices":[c.strip() for c in it["choices"]],"char_lengths":char_lengths,"token_lengths":token_lengths,"scores":scores})
res={"model":MODEL,"n":LIMIT,"acc_raw":raw_hits/LIMIT,"acc_norm_char":char_hits/LIMIT,"acc_norm_token":token_hits/LIMIT,"prediction_flips":flips,"flip_fraction":flips/LIMIT,"examples":examples,"elapsed_sec":round(time.time()-t0,1)}; (OUT/"scoring_token_normalization.json").write_text(json.dumps(res,indent=2)); print(json.dumps({k:v for k,v in res.items() if k!="examples"},indent=2))

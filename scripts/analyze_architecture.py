from __future__ import annotations
from pathlib import Path
import json, re, pandas as pd, yaml, torch
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModelForCausalLM
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"results/final"; OUT.mkdir(parents=True,exist_ok=True); spec=yaml.safe_load((ROOT/"configs/architecture/models.yaml").read_text()); contexts=spec["contexts"]; dtype_bytes=spec["dtype_bytes"]; rows=[]; kv=[]
for kind,entry in spec["models"].items():
    model_id=entry["name"]; path=hf_hub_download(model_id,"config.json"); raw=json.loads(Path(path).read_text()); text=raw.get("text_config",raw); cfg=AutoConfig.from_pretrained(model_id); cfg=getattr(cfg,"text_config",cfg); groups={}
    try:
        with torch.device("meta"): model=AutoModelForCausalLM.from_config(cfg)
        layer_types=getattr(cfg,"layer_types",None)
        for name,p in model.named_parameters():
            n=p.numel(); group="other"
            if "embed_tokens" in name or "wte" in name: group="embeddings"
            elif "lm_head" in name: group="lm_head"
            elif ".mlp." in name: group="mlp"
            elif "norm" in name.lower(): group="norms"
            else:
                m=re.search(r"layers\.(\d+)\.",name)
                if m and layer_types and layer_types[int(m.group(1))]=="linear_attention": group="linear_attention"
                elif "attn" in name.lower() or "attention" in name.lower(): group="full_attention"
            groups[group]=groups.get(group,0)+n
    except Exception as e: groups={"meta_model_error":0}; print("[architecture] meta model count failed for",model_id,repr(e))
    total=sum(groups.values())
    for g,n in groups.items(): rows.append({"model":model_id,"architecture":kind,"component":g,"parameters":n,"parameters_M":n/1e6,"share":n/total if total else None})
    hidden=int(text["hidden_size"]); nl=int(text["num_hidden_layers"]); hd=int(text.get("head_dim",hidden//int(text["num_attention_heads"]))); nkh=int(text["num_key_value_heads"]); layer_types=text.get("layer_types"); nfull=sum(x=="full_attention" for x in layer_types) if layer_types else nl; nlinear=nl-nfull
    for ctx in contexts:
        cache_bytes=2*nfull*nkh*hd*ctx*dtype_bytes; rec_bytes=0
        if nlinear:
            kh=int(text.get("linear_num_key_heads",0)); kd=int(text.get("linear_key_head_dim",0)); vd=int(text.get("linear_value_head_dim",0)); rec_bytes=nlinear*kh*kd*vd*4
        kv.append({"model":model_id,"architecture":kind,"context":ctx,"full_attention_layers":nfull,"linear_attention_layers":nlinear,"kv_heads":nkh,"head_dim":hd,"kv_cache_bytes":cache_bytes,"kv_cache_GB":cache_bytes/1e9,"kv_cache_GiB":cache_bytes/(1024**3),"fixed_linear_state_bytes":rec_bytes,"fixed_linear_state_MB":rec_bytes/1e6})
pd.DataFrame(rows).to_csv(OUT/"architecture_parameters.csv",index=False); q=pd.DataFrame(kv); q.to_csv(OUT/"architecture_kv_cache.csv",index=False); print(q.to_string(index=False))

from pathlib import Path
import json, sys
root=Path(__file__).resolve().parents[1]; configs=sorted((root/"configs/eval_bpb").glob("*.yaml")); jobs=[]
for c in configs:
    name=c.stem; run_dir=root/"outputs/nanolm/hw3_eval_bpb"/name
    jobs.append({"name":name,"cmd":[sys.executable,"-m","nanolm.finetune","-c",str(c),f"run_dir={json.dumps(str(run_dir))}"],"done":str(run_dir/"metrics.json"),"log":str(run_dir/"stdout.log")})
out=root/"results/generated_configs/eval_jobs.json"; out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(jobs,indent=2)); print(out)

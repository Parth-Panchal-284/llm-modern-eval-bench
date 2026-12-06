#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import yaml
from nanolm.config import FTRunConfig, load_config

def gpu_ids():
    x=os.environ.get("NANOLM_GPUS","").strip()
    if x: return [v.strip() for v in x.split(",") if v.strip()]
    if os.environ.get("CUDA_VISIBLE_DEVICES"): raise SystemExit("CUDA_VISIBLE_DEVICES is set. unset it and set NANOLM_GPUS to physical ids.")
    import torch
    return [str(i) for i in range(torch.cuda.device_count())] or [None]

def q(v): return json.dumps(v)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--sweep",required=True); args=ap.parse_args(); sp=Path(args.sweep).resolve(); spec=yaml.safe_load(sp.read_text()); base=(sp.parent/spec["base"]).resolve(); root=(Path(spec.get("out_dir","outputs/nanolm/ft_sweeps"))/spec["name"]).resolve(); root.mkdir(parents=True,exist_ok=True); (root/"sweep.yaml").write_text(sp.read_text()); jobs=[]
    for run in spec["runs"]:
        for seed in spec.get("seeds",[1337]):
            ov={**(spec.get("common") or {}),**(run.get("overrides") or {})}; rd=root/f"{run['name']}_s{seed}"; overrides=[f"{k}={q(v)}" for k,v in ov.items()]+[f"name={q(run['name'])}",f"seed={seed}",f"run_dir={q(str(rd))}",f"tags={q([spec['name']])}"]; load_config(base,overrides,cls=FTRunConfig); jobs.append((run['name'],seed,rd,[sys.executable,"-m","nanolm.finetune","-c",str(base),*overrides]))
    todo=[j for j in jobs if not (j[2]/"metrics.json").exists()]; slots=gpu_ids(); print(f"[ft-sweep] {spec['name']}: {len(jobs)} runs ({len(jobs)-len(todo)} done)"); print("[ft-sweep] GPU slots:",",".join(str(x) for x in slots)); running={}; queue=list(todo)
    while queue or running:
        for gpu in slots:
            if gpu in running or not queue: continue
            name,seed,rd,cmd=queue.pop(0); rd.mkdir(parents=True,exist_ok=True); log=open(rd/"stdout.log","w"); env=dict(os.environ)
            if gpu is not None: env["CUDA_VISIBLE_DEVICES"]=str(gpu)
            running[gpu]=((name,seed,rd,cmd),subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT),time.time(),log); print(f"[ft-sweep] start {name} s{seed} on gpu {gpu}")
        time.sleep(3)
        for gpu,(job,p,t0,log) in list(running.items()):
            if p.poll() is None: continue
            log.close(); del running[gpu]; name,seed,rd,_=job; ok=p.returncode==0 and (rd/"metrics.json").exists(); print(f"[ft-sweep] {'done' if ok else 'FAIL'} {name} s{seed} ({(time.time()-t0)/60:.1f} min)" + ("" if ok else f" -> {rd/'stdout.log'}"))
    bad=[j for j in jobs if not (j[2]/"metrics.json").exists()]
    if bad: raise SystemExit(f"{len(bad)} runs incomplete")
if __name__=="__main__": main()

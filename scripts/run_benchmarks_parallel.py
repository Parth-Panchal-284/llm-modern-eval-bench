#!/usr/bin/env python3
from __future__ import annotations
import argparse, os, subprocess, time
from nanolm.benchmarks import load_bench_config, jobs_for

def gpu_ids():
    x=os.environ.get("NANOLM_GPUS","").strip()
    if x: return [v.strip() for v in x.split(",") if v.strip()]
    if os.environ.get("CUDA_VISIBLE_DEVICES"): raise SystemExit("CUDA_VISIBLE_DEVICES is set. unset it and set NANOLM_GPUS to physical ids.")
    import torch
    return [str(i) for i in range(torch.cuda.device_count())] or [None]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("-c","--config",required=True); args=ap.parse_args(); cfg=load_bench_config(args.config); jobs=jobs_for(cfg)
    for j in jobs:
        if not (j["dir"]/"DONE").exists() and any(j["dir"].rglob("results_*.json")): (j["dir"]/"DONE").write_text("results file present\n")
    queue=[j for j in jobs if not (j["dir"]/"DONE").exists()]; slots=gpu_ids(); print("[bench-runner] GPU slots:", ",".join(str(x) for x in slots)); print(f"[bench-runner] {len(jobs)} jobs ({len(jobs)-len(queue)} done)"); running={}
    while queue or running:
        for gpu in slots:
            if gpu in running or not queue: continue
            j=queue.pop(0); j["dir"].mkdir(parents=True,exist_ok=True); log=open(j["dir"]/"stdout.log","w"); env=dict(os.environ,TOKENIZERS_PARALLELISM="false")
            if gpu is not None: env["CUDA_VISIBLE_DEVICES"]=str(gpu)
            p=subprocess.Popen(j["cmd"],env=env,stdout=log,stderr=subprocess.STDOUT); running[gpu]=(j,p,time.time(),log); print(f"[bench-runner] start {j['model']} / {j['group']} on gpu {gpu}")
        time.sleep(5)
        for gpu,(j,p,t0,log) in list(running.items()):
            if p.poll() is None: continue
            log.close(); del running[gpu]; ok=p.returncode==0 and any(j["dir"].rglob("results_*.json"))
            if ok: (j["dir"]/"DONE").write_text(f"{time.time()-t0:.0f}s\n")
            print(f"[bench-runner] {'done' if ok else 'FAIL'} {j['model']} / {j['group']} ({(time.time()-t0)/60:.1f} min)")
    bad=[j for j in jobs if not (j["dir"]/"DONE").exists()]
    if bad: raise SystemExit(f"{len(bad)} benchmark jobs incomplete")
if __name__=="__main__": main()

#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, subprocess, time
from pathlib import Path

def gpu_ids():
    explicit = os.environ.get("NANOLM_GPUS", "").strip()
    if explicit:
        return [x.strip() for x in explicit.split(",") if x.strip()]
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise SystemExit("CUDA_VISIBLE_DEVICES is set. unset it and set NANOLM_GPUS to physical ids.")
    import torch
    return [str(i) for i in range(torch.cuda.device_count())] or [None]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--jobs", required=True); args=ap.parse_args()
    jobs=json.loads(Path(args.jobs).read_text()); todo=[j for j in jobs if not Path(j["done"]).exists()]; slots=gpu_ids()
    print("[runner] GPU slots:", ",".join(str(x) for x in slots)); print(f"[runner] {len(jobs)} jobs ({len(jobs)-len(todo)} already done)")
    running={}; queue=list(todo)
    while queue or running:
        for gpu in slots:
            if gpu in running or not queue: continue
            j=queue.pop(0); logp=Path(j.get("log", str(Path(j["done"]).parent/"stdout.log"))); logp.parent.mkdir(parents=True, exist_ok=True); env=dict(os.environ)
            if gpu is not None: env["CUDA_VISIBLE_DEVICES"]=str(gpu)
            log=open(logp,"w"); print(f"[runner] start {j['name']} on gpu {gpu}"); running[gpu]=(j,subprocess.Popen(j["cmd"],env=env,stdout=log,stderr=subprocess.STDOUT),time.time(),log)
        time.sleep(2)
        for gpu,(j,p,t0,log) in list(running.items()):
            if p.poll() is None: continue
            log.close(); del running[gpu]; ok=p.returncode==0 and Path(j["done"]).exists(); print(f"[runner] {'done' if ok else 'FAIL'} {j['name']} ({(time.time()-t0)/60:.1f} min)" + ("" if ok else f" -> {j.get('log')}"))
    failed=[j for j in jobs if not Path(j["done"]).exists()]
    if failed: raise SystemExit(f"{len(failed)} jobs incomplete")
if __name__=="__main__": main()

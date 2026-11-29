"""Prepare on CPU; start on the two explicitly allocated GPUs only with the run subcommand."""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from inputs import CONFIG, NAME, OUT, PROJECT, ROOT, RUN, prepare, read, read_prepared, save, sha


def waiting(processes):
    while processes:
        for p, label in list(processes.items()):
            rc = p.poll()
            if rc is None:
                continue
            if rc:
                raise RuntimeError(f"{label} failed with exit {rc}")
            del processes[p]
        if processes:
            time.sleep(1)


def gpu_assignment(requested):
    columns = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name","--format=csv,noheader"],text=True)
    inventories = [line.split(", ",2) for line in columns.splitlines()]
    mapping = {key:(i,uuid,model) for i,uuid,model in inventories for key in (i,uuid)}
    if len(requested)!=2 or any(k not in mapping for k in requested):
        raise ValueError("Select the two allocated GPUs by nvidia-smi index or full UUID")
    cards = [mapping[k] for k in requested]
    if len(set(c[1] for c in cards))!=2 or any("A100" not in c[2] for c in cards):
        raise ValueError(f"Two distinct A100s are required: {cards}")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        allowed = set(visible.split(","))
        if any(i not in allowed and uuid not in allowed for i,uuid,_ in cards):
            raise ValueError("Requested GPU is outside CUDA_VISIBLE_DEVICES")
    # vLLM 0.19 maps each CUDA_VISIBLE_DEVICES entry to an integer.
    return [index for index, _, _ in cards]


def pipeline(base, gpu_keys):
    from scripts.luffy_math_pilot.common import rpc
    from bank import finalize
    a,s=gpu_assignment(gpu_keys)
    cfg=read(CONFIG)
    prep=read_prepared(base)
    receipt=dict(model=str(base),model_step=prep["model_step"],actor=a,sampler=s)
    children=[]
    session="attempt-"+str(time.time_ns())
    lane=RUN/"rpc_workers"/session/"worker0"
    entry=Path(__file__).resolve()
    paths=[PROJECT,ROOT/"benchmark/eval/scripts",ROOT/"finetuning/rl/scripts"]
    common=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",PYTHONPATH=os.pathsep.join(map(str,paths)),
                VLLM_WORKER_MULTIPROC_METHOD="spawn",TOKENIZERS_PARALLELISM="false",
                PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1")
    def stage(label,**values):
        save(RUN/"status.json",dict(stage=label,unix=time.time(),**receipt,**values))
    def launch(args,card,label):
        env=dict(common,CUDA_VISIBLE_DEVICES=card)
        with (RUN/(label+".log")).open("a") as f:
            p=subprocess.Popen([sys.executable,"-u",*map(str,args)],cwd=ROOT,env=env,
                               stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        children.append((p,label))
        save(RUN/"owned_processes.json",dict(controller=os.getpid(),live={k:x.pid for x,k in children if x.poll() is None}))
        return p
    def sub(cmd,*args):
        return [entry,cmd,"--base",base,*args]
    try:
        stage("frozen_bank")
        jobs={launch(sub("bank","--language",lang),card,"bank_"+lang):lang for card,lang in ((a,"bo"),(s,"en"))}
        waiting(jobs)
        coverage=finalize(base)
        save(RUN/"effective_training_config.json",dict(cfg,model_path=str(base),positive_bank_sha256=sha(RUN/"bank_selected.json")))
        if not (RUN/"complete.json").exists():
            stage("online_training",bank_coverage=coverage)
            worker=launch([PROJECT/"scripts/luffy_math_pilot/worker.py","--model",base,"--rpc",lane,
                           "--max-lora-rank",cfg["lora_rank"],"--max-num-seqs","32"],s,"worker")
            deadline=time.monotonic()+900
            while not (lane/"ready.json").exists():
                if worker.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError("Sampling worker did not become ready; see worker.log")
                time.sleep(2)
            actor=launch(sub("actor","--session",session),a,"actor")
            while actor.poll() is None:
                if worker.poll() is not None:
                    raise RuntimeError("Sampling worker exited while training")
                time.sleep(2)
            if actor.returncode:
                raise RuntimeError(f"Actor exited {actor.returncode}; see actor.log")
            rpc(lane,dict(request_id="done-"+session,mode="shutdown"),timeout=90)
            if worker.wait(timeout=120):
                raise RuntimeError("Sampling worker failed on shutdown")
        final=read(RUN/"complete.json")
        adapter=Path(final["adapter"])
        assert final["tx"]==64 and sha(adapter/"adapter_model.safetensors")==final["adapter_sha256"]
        assert read(adapter/"training_config.json")["positive_bank_sha256"]==sha(RUN/"bank_selected.json")
        merged=OUT/"merged"
        if not merged.exists():
            stage("merging")
            tmp=OUT/(".merge-"+session)
            p=launch([ROOT/"finetuning/scripts/model/merge_same_source_dpo_adapter.py","--base",base,
                      "--adapter",adapter,"--output",tmp],"","merge")
            waiting({p:"merge"})
            m=read(tmp/"merge_manifest.json")
            assert m["adapter_sha256"]==final["adapter_sha256"]
            for f,rec in m["files"].items():
                assert sha(tmp/f)==rec["sha256"],f
            m["output"]=str(merged)
            save(tmp/"merge_manifest.json",m)
            tmp.rename(merged)
        assert read(merged/"merge_manifest.json")["adapter_sha256"]==final["adapter_sha256"]
        stage("evaluating_666dev")
        jobs={}
        analyses=ROOT/"benchmark/eval/analysis"/NAME
        result_dirs={}
        for seed,card in zip(cfg["eval_seeds"],(a,s),strict=True):
            arm=f"seed{seed}"
            if not (analyses/(arm+"_result.json")).exists():
                jobs[launch([ROOT/cfg["eval_entrypoint"],"--model",merged,"--arm",arm,"--replicas","1",
                             "--seed",seed,"--run-name",NAME],card,arm)]=arm
        waiting(jobs)
        for seed in cfg["eval_seeds"]:
            arm=f"seed{seed}"
            ev=read(analyses/(arm+"_result.json"))
            folder=Path(ev["run_dir"])
            with (folder/"predictions.jsonl").open(encoding="utf8") as f:
                rows=[json.loads(l) for l in f]
            assert len(rows)==666 and [r["sampling_seed"] for r in rows]==list(range(seed,seed+666))
            assert read(analyses/(arm+"_preflight.json"))["model"]==str(merged)
            result_dirs[arm]=str(folder)
        save(RUN/"pipeline_complete.json",dict(merged=str(merged),evaluation=result_dirs,adapter_sha256=final["adapter_sha256"]))
        stage("complete",evaluation=result_dirs)
    except BaseException as exc:
        stage("interrupted" if isinstance(exc,KeyboardInterrupt) else "failed",error=str(exc))
        raise
    finally:
        for p,_ in children:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
        for p,_ in children:
            if p.poll() is None:
                try:p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL)
                    p.wait()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    for name in ("prepare","run","bank","actor"):
        p=sub.add_parser(name)
        p.add_argument("--base",type=Path,required=True)
        if name=="run":
            p.add_argument("--gpus",nargs=2,required=True,metavar=("UPDATE","SAMPLE"))
        if name=="bank":
            p.add_argument("--language",choices=("bo","en"),required=True)
        if name=="actor":
            p.add_argument("--session",required=True)
    args=parser.parse_args()
    base=args.base.resolve(strict=True)
    RUN.mkdir(parents=True,exist_ok=True)
    if args.cmd=="bank":
        from bank import generate_bank
        generate_bank(base,args.language)
    elif args.cmd=="actor":
        from objective import train
        train(base,os.environ["CUDA_VISIBLE_DEVICES"],args.session)
    else:
        with (RUN/"controller.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.cmd=="prepare":
                print(json.dumps(prepare(base),indent=2))
            elif not (RUN/"pipeline_complete.json").exists():
                signal.signal(signal.SIGTERM, lambda signum,frame: sys.exit(128+signum))
                pipeline(base,args.gpus)


if __name__=="__main__":
    main()

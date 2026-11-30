"""Two-pass Tibetan outcome GRPO with a frozen merged SFT KL reference."""
import argparse
from collections import Counter
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import tempfile
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ROOT = PROJECT.parents[1]
sys.path.insert(0, str(PROJECT / "scripts/knowledge_grpo_intermittent_nll_v3"))
from checkpointing import commit, restore
from contract import read, text_sha, advantages, student_reward
from sampling import generate, sync
from train import finish_update
from scripts.luffy_math_pilot.common import adapter_hash, load_model, online_loss, response_logps_batch, save, sha
from scripts.crosslingual_grpo_512.weighted_hardware import inventory
from rlvr.answer_verifier import ANSWER_EXTRACTION_VERSION, verify_answer

NAME = "formateval_9339_priority512_grpo_kl_20261126"
CONFIG = PROJECT / "configs" / f"{NAME}.json"
RUN = PROJECT / "runs" / NAME
OUT = ROOT / "finetuning/model/rl" / NAME


def prompt_view(row, tok, request, cfg):
    options = dict(zip("ABCD", row["choices"], strict=True))
    content = "\n\n".join((row["question"].strip(), "\n".join(
        f"{label}. {text.strip()}" for label, text in options.items()), request))
    prompt = tok.apply_chat_template([dict(role="user", content=content)], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=True)
    tokens = tok(prompt, add_special_tokens=False)["input_ids"]
    assert len(tokens) + cfg["max_new_tokens"] <= cfg["max_model_len"]
    return dict(id=row["id"], domain="knowledge", options_bo=options, prompt=prompt,
                        prompt_token_ids=tokens, canonical_answer="ABCD"[row["answer"]],
                        source=row["source_dataset"], subject=row["source_subject"])


def preflight(cfg, *, config_file=CONFIG, run_dir=RUN):
    from difficulty8_generation import ANSWER_REQUEST, PROMPT_PROTOCOL
    from transformers import AutoTokenizer
    assert cfg["prompt_protocol"] == PROMPT_PROTOCOL
    ds = ROOT / cfg["training_data"]
    mf = read(ds.parent / "manifest.json")
    assert sha(ds.parent / "manifest.json") == cfg["dataset_manifest_sha256"]
    assert sha(ds) == mf["train_sha256"] == cfg["train_sha256"]
    quality = mf["quality"] if "quality" in mf else mf["verification"]
    assert quality["protected_matches"] == 0
    assert sha(ds.parent / "ordered_ids.txt") == cfg["id_order_sha256"]
    base = ROOT / cfg["model_path"]
    published = read(base / "publication.json")["source_identity"]
    weights = read(base / "merge_manifest.json")
    assert published["step"] == 9339 and published["epoch"] == 3.0 and published["dataset_rows"] == 49800
    assert weights["adapter_files_sha256"]["adapter_model.safetensors"] == published["sha256"]["adapter_model.safetensors"]
    if "required_merge_sha256" in cfg:
        assert sha(base / "merge_manifest.json") == cfg["required_merge_sha256"]
        assert published["sha256"]["adapter_model.safetensors"] == cfg["required_origin_adapter_sha256"]
    for key, digest in weights["merged_output_files_sha256"].items():
        assert sha(base / key) == digest, key
    assert ANSWER_EXTRACTION_VERSION == cfg["verifier_version"]
    assert sha(ROOT / "benchmark/eval/scripts/mcqa_answer_extraction_multilingual.py") == cfg["choice_verifier_sha256"]
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    prompts = {}
    for line in ds.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        uid = row["id"]
        assert uid not in prompts and row["answer"] in range(4)
        prompts[uid] = prompt_view(row, tok, ANSWER_REQUEST["bo"], cfg)
    assert len(prompts) == cfg["training_questions"]
    assert text_sha("\n".join(prompts) + "\n") == cfg["id_order_sha256"]
    assert Counter(p["source"] for p in prompts.values()) == mf["source_counts"]
    registry = read(ROOT / "benchmark/eval/scripts/multilingual_mcqa_data_registry.json")
    for split, expected in [("dev", 666), ("test", 1418)]:
        protected = registry["files"][split]["bo"]["4"]
        path = ROOT / "benchmark/eval" / protected["path"]
        assert sha(path) == protected["sha256"]
        ids = {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines()}
        assert len(ids) == expected and not ids.intersection(prompts)
    save(run_dir / "training_prompts.json", prompts)
    prompt_hash = sha(run_dir / "training_prompts.json")
    if "native_prompts_sha256" in cfg:
        assert prompt_hash == cfg["native_prompts_sha256"], "Tibetan prompts differ from the paired experiment"
    save(run_dir / "preflight.json", dict(config_sha256=sha(config_file), prompts_sha256=prompt_hash,
         model=cfg["model_path"], model_step=9339, model_hashes=weights["merged_output_files_sha256"],
         data_sha256=sha(ds), python=sys.executable,
         packages={k:importlib.metadata.version(k) for k in ("torch", "vllm", "transformers", "peft")}))


def score_group(cfg, uid, row, responses, shape):
    size = cfg["rollouts_per_question"]
    assert len(responses) == size
    rewards, judgments = [], []
    for j, p in enumerate(responses):
        assert p["id"] == uid and p["rollout_index"] == j
        v = verify_answer(row, prompt=row["prompt"], completion=p["completion"], finish_reason=p["finish_reason"],
                          output_tokens=len(p["response_token_ids"]), max_new_tokens=cfg["max_new_tokens"])
        assert v["verifier_version"] == cfg["verifier_version"]
        rewards.append(student_reward(v))
        judgments.append(dict(rep=j, seed=p["seed"], selected=v["extracted_answer"], gold=row["canonical_answer"],
                              status=v["parse_status"], method=v["choice_method"], finish_reason=p["finish_reason"]))
    adv = advantages(rewards, size)
    group_info = {}
    if shape is not None:
        adv, group_info = shape(rewards, responses, adv)
    group = dict(id=uid, rewards=rewards, advantages=adv, judgments=judgments, **group_info)
    return group, list(zip(responses, adv, strict=True))


def backward_rollouts(model, cfg, items, denom):
    import torch
    mae, pg_mean, kl_mean = 0., 0., 0.
    for p, adv in sorted(items, key=lambda item:len(item[0]["response_token_ids"])):
        args = ([p["prompt_token_ids"]], [p["response_token_ids"]], cfg["head_chunk"], cfg["likelihood_temperature"])
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            reference = response_logps_batch(model, *args)[0]
        model.train()
        values, raw = response_logps_batch(model, *args, return_raw=True)
        lp = values[0]
        err = float((raw[0].cpu() - torch.as_tensor(p["raw_logprobs"])).abs().mean())
        if err >= .05:
            raise RuntimeError(f"Sampler/actor logits mismatch: {err:.6f}, {p['id']}/{p['rollout_index']}")
        mae = max(mae, err)
        delta = reference.float() - lp.float()
        kl = (torch.expm1(delta) - delta).mean()
        pg = online_loss(lp, lp.detach(), adv, cfg["clip"])
        loss = (pg + cfg["kl_coef"] * kl) / denom
        assert torch.isfinite(loss)
        loss.backward()
        pg_mean += float(pg.detach()) / denom
        kl_mean += float(kl.detach()) / denom
        del values, raw, lp, reference, delta, kl, pg, loss
    return mae, pg_mean, kl_mean


def update(model, optimizer, params, cfg, state, ids, pred, data, times, *, shape=None, auxiliary=None, streamed=False):
    import torch
    started = time.monotonic()
    size = cfg["rollouts_per_question"]
    denom = len(ids)*size
    expected = set(ids)
    assert len(expected) == len(ids)
    if streamed:
        incoming = pred
    else:
        assert len(pred) == denom
        incoming = ((uid, pred[i*size:(i+1)*size]) for i,uid in enumerate(ids))
    optimizer.zero_grad(set_to_none=True)
    reviewed, pending, intervals = {}, [], []
    hist = Counter()
    truncated = output_tokens = 0
    mae = pg_mean = kl_mean = 0.
    for uid,responses in incoming:
        begin = time.monotonic()
        assert uid in expected and uid not in reviewed
        group, items = score_group(cfg, uid, data[uid], responses, shape)
        reviewed[uid] = group
        hist[sum(group["rewards"])] += 1
        truncated += sum(p["finish_reason"]=="length" for p in responses)
        output_tokens += sum(len(p["response_token_ids"]) for p in responses)
        if streamed:
            err,pg,kl = backward_rollouts(model,cfg,items,denom)
            mae = max(mae, err)
            pg_mean += pg
            kl_mean += kl
        else:
            pending.extend(items)
        intervals.append((begin,time.monotonic()))
    assert set(reviewed) == expected
    # Keep canonical question order for NLL and for the batch audit.
    groups = [reviewed[uid] for uid in ids]
    tail = time.monotonic()
    if pending:
        mae,pg_mean,kl_mean = backward_rollouts(model,cfg,pending,denom)
    extra = auxiliary(model, params, cfg, groups, data) if auxiliary is not None else {}
    stats = finish_update(optimizer, params, cfg, state["policy"])
    end = time.monotonic()
    active = sum(b-a for a,b in intervals) + end-tail
    perf = {}
    if streamed:
        gen_start, gen_end = times["generation_window_monotonic"]
        overlap = sum(max(0., min(b,gen_end)-max(a,gen_start)) for a,b in intervals)
        perf = dict(generation_update_wall_seconds=end-started, overlap_seconds=overlap,
                    first_group_delay_seconds=intervals[0][0]-started, actor_compute_seconds=active)
    return dict(kind="online", groups=groups, question_count=len(ids), online_responses=denom,
                group_histogram=[hist[k] for k in range(size+1)], correct_responses=sum(k*v for k,v in hist.items()),
                truncated=truncated, output_tokens=output_tokens,
                grpo_loss=pg_mean, sampled_kl=kl_mean, kl_coef=cfg["kl_coef"], raw_logprob_mae_max=mae,
                update_seconds=active if streamed else end-started, peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                **extra, **stats, **times, **perf)


def recovery_points(out):
    return sorted(p for p in out.glob("checkpoint-[0-9][0-9][0-9][0-9]") if p.is_dir())


def publish_rollout_adapter(model, out):
    target = out / "rollout_adapter"
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out, prefix=".rollout-") as staging:
        staged = Path(staging)
        model.save_pretrained(staged, safe_serialization=True)
        digest = sha(staged / "adapter_model.safetensors")
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            (staged / name).replace(target / name)
    return target, digest


def train(cfg, actor_gpu, session, *, run_dir=RUN, out_dir=OUT, root=ROOT,
          config_file=CONFIG, sampler_count=2, update_batch=update, generate_batch=generate):
    import torch
    assert os.environ["CUDA_VISIBLE_DEVICES"] == str(actor_gpu)
    free, total = torch.cuda.mem_get_info()
    cap = free - 3072 * 1024**2
    assert cap >= 24000 * 1024**2, f"GPU {actor_gpu} free memory changed: {free/1024**2:.0f} MiB"
    torch.cuda.set_per_process_memory_fraction(cap / total)
    pre = read(run_dir / "preflight.json")
    assert sha(config_file) == pre["config_sha256"] and sha(run_dir/"training_prompts.json") == pre["prompts_sha256"]
    data = read(run_dir / "training_prompts.json")
    first = list(data)
    second = first.copy()
    random.Random(cfg["order_seed"] + 1).shuffle(second)
    assert set(first) == set(second) and first != second
    orders = (first, second)
    size = cfg["batch_size"]
    batches = [order[i:i+size] for order in orders for i in range(0, len(order), size)]
    assert len(first) == cfg["training_questions"] and len(orders) == cfg["epochs"]
    assert len(first) % size == 0 and all(len(batch) == size for batch in batches)
    batches_per_epoch = len(first) // size
    expected_responses = len(batches) * size * cfg["rollouts_per_question"]
    cadence, keep = cfg["checkpoint_every_updates"], cfg["checkpoints_to_keep"]
    assert cadence > 0 and keep > 0 and len(batches) % cadence == 0
    save(run_dir/"training_plan.json", dict(ordered_batches=batches, train_sha256=cfg["train_sha256"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    base = root/cfg["model_path"]
    existing = recovery_points(out_dir)
    recovery = existing[-1] if existing else None
    model = load_model(str(base), cfg["initial_seed"], adapter=str(recovery) if recovery else None, trainable_adapter=bool(recovery),
                       lora_rank=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"])
    lora = model.peft_config["default"]
    assert (lora.r, lora.lora_alpha) == (32,64)
    params = [p for p in model.parameters() if p.requires_grad]
    assert params and all(p.dtype == torch.float32 for p in params)
    opt = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    if recovery:
        state, digest = restore(recovery, model, opt, cfg)
        assert state["tx"] == state["cursor"] and state["tx"] % cadence == 0
        if not (run_dir/"steps"/f"{recovery.name}.json").exists():
            save(run_dir/"steps"/f"{recovery.name}.json", read(recovery/"event.json"))
        last = recovery
    else:
        state = dict(tx=0, cursor=0, policy=0, online=0, nll=0, pending=[], due=[])
        last, digest = publish_rollout_adapter(model, out_dir)
        save(run_dir/"initialization.json", dict(base_step=9339, training_updates=0, seed=cfg["initial_seed"],
            initial_lora_sha256=adapter_hash(model), sampler_adapter_sha256=digest,
            parameters=sum(p.numel() for p in params), actor_gpu=actor_gpu, actor_mem_cap=cap))
    for event_file in (run_dir/"steps").glob("checkpoint-[0-9][0-9][0-9][0-9].json"):
        if int(event_file.stem.removeprefix("checkpoint-")) > state["cursor"]:
            event_file.unlink()
    save(run_dir/"progress.json", dict(updates=state["cursor"], recovery=str(recovery) if recovery else None,
         adapter_sha256=digest, actor_gpu=actor_gpu, sampling_session=session))
    lanes = [run_dir / "rpc_workers" / session / f"worker{i}" for i in range(sampler_count)]
    while state["cursor"] < len(batches):
        cursor = state["cursor"]
        tag = f"b{cursor+1:03d}-v{state['policy']:03d}-{digest[:16]}"
        p, timing = generate_batch(batches[cursor],data,cfg,lanes,tag,last,digest,cursor+1,"formal")
        event = update_batch(model,opt,params,cfg,state,batches[cursor],p,data,timing)
        assert event["grad_norm"] > 0
        del p
        for key in ("cursor","tx","policy","online"):
            state[key] += 1
        state["nll"] += int(event.get("nll_questions", 0) > 0)
        event.update(epoch=cursor//batches_per_epoch+1, batch=cursor+1, input_adapter_sha256=digest, sampling_session=session)
        if state["tx"] % cadence == 0:
            last, digest, _ = commit(out_dir, run_dir, model, opt, state, event, cfg, base)
            recovery = last
            for outdated in recovery_points(out_dir)[:-keep]:
                shutil.rmtree(outdated)
        else:
            last, digest = publish_rollout_adapter(model, out_dir)
            save(run_dir/"steps"/f'checkpoint-{state["tx"]:04d}.json',
                 dict(event, tx=state["tx"], policy_version=state["policy"], output_adapter_sha256=digest))
        assert digest != event["input_adapter_sha256"]
        save(run_dir/"progress.json", dict(updates=state["cursor"], recovery=str(recovery) if recovery else None,
             adapter_sha256=digest, actor_gpu=actor_gpu, sampling_session=session))
        print(f"Batch {cursor+1}/{len(batches)}: {event['group_histogram']}, KL={event['sampled_kl']:.7g}, "
              f"peak_reserved={event['peak_reserved_bytes']/1024**3:.2f} GiB", flush=True)
    assert recovery == last and last.name == f"checkpoint-{len(batches):04d}"
    sync(lanes, f"final-{digest[:16]}", last, digest)
    working_adapter = out_dir / "rollout_adapter"
    if working_adapter.exists():
        shutil.rmtree(working_adapter)
    events = [read(run_dir/"steps"/f"checkpoint-{i:04d}.json") for i in range(1,len(batches)+1)]
    assert [g["id"] for e in events for g in e["groups"]] == first + second
    assert sum(e["online_responses"] for e in events) == expected_responses
    assert len({(g["id"], j["seed"]) for e in events for g in e["groups"] for j in g["judgments"]}) == expected_responses
    save(run_dir/"complete.json",dict(state,epochs=len(orders),batches=len(batches),question_visits=len(first)*len(orders),online_responses=expected_responses,
         train_sha256=cfg["train_sha256"],adapter=str(last),adapter_sha256=digest,
         checkpoint_every_updates=cadence, retained_checkpoints=[p.name for p in recovery_points(out_dir)],
         output_tokens=sum(e["output_tokens"] for e in events),truncated=sum(e["truncated"] for e in events)))


def devices(cfg, actor_gpu, sampling_gpus, training):
    while True:
        first = inventory()
        time.sleep(3)
        second = inventory()
        idle = [i for i in sorted(first) if all(m[i][1]<128 and m[i][3]<5 for m in (first,second))]
        if not training:
            eval_pool = sampling_gpus if sampling_gpus else idle
            if len(eval_pool) >= cfg["eval_replicas"] and all(i in idle for i in eval_pool[:cfg["eval_replicas"]]):
                return eval_pool[:cfg["eval_replicas"]]
        else:
            lanes = sampling_gpus if sampling_gpus else [i for i in idle if i != actor_gpu]
            if len(lanes) >= 2 and all(i in idle for i in lanes[:2]) and min(first[actor_gpu][2],second[actor_gpu][2]) >= 27072:
                return [actor_gpu, *lanes[:2]]
        time.sleep(20)


def pipeline(cfg, actor_gpu, sampling_gpus, *, config_file=CONFIG, train_only=False):
    run_dir = PROJECT / "runs" / cfg["name"]
    out_dir = ROOT / "finetuning/model/rl" / cfg["name"]
    from concurrent.futures import ThreadPoolExecutor
    from scripts.luffy_math_pilot.common import rpc
    active = []
    def stage(name, **info):
        save(run_dir/"status.json",dict(stage=name,pid=os.getpid(),unix=time.time(),**info))
    def launch(args, gpus, log, background=False):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str,gpus)), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   PYTHONPATH=os.pathsep.join(map(str,(PROJECT, ROOT/"finetuning/rl/scripts", ROOT/"benchmark/eval/scripts"))),
                   VLLM_WORKER_MULTIPROC_METHOD="spawn", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
        with (run_dir/log).open("a") as f:
            proc = subprocess.Popen([sys.executable,"-u",*map(str,args)],cwd=ROOT,env=env,
                                    stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        active.append(proc)
        save(run_dir/"owned_processes.json",dict(controller=os.getpid(),pids=[p.pid for p in active if p.poll() is None]))
        if not background and proc.wait():
            raise RuntimeError(f"{log}: exit {proc.returncode}")
        return proc
    try:
        if not (run_dir/"preflight.json").exists():
            stage("preflight")
            preflight(cfg, config_file=config_file, run_dir=run_dir)
        if not (run_dir/"complete.json").exists():
            stage("waiting_for_training_gpus", actor_gpu=actor_gpu, sampling_gpus=sampling_gpus, min_free_mib=27072)
            gpus = devices(cfg, actor_gpu, sampling_gpus, True)
            stage("loading_training", gpus=gpus)
            save(run_dir/"effective_training_config.json", cfg)
            session = f"attempt-{time.time_ns()}"
            assigned = run_dir/"training_gpus.json"
            history = run_dir/"training_gpu_history.json"
            previous = read(history) if history.exists() else [read(assigned)] if assigned.exists() else []
            latest = run_dir/"latest.json"
            checkpoint = read(latest) if latest.exists() else None
            assignment = dict(actor=gpus[0], sampling=gpus[1:], unix=time.time(), sampling_session=session,
                              from_checkpoint=checkpoint["checkpoint"] if checkpoint else None,
                              from_adapter_sha256=checkpoint["adapter_sha256"] if checkpoint else None)
            save(history, [*previous, assignment])
            save(assigned, assignment)
            workers = []
            for i,gpu in enumerate(gpus[1:]):
                lane = run_dir / "rpc_workers" / session / f"worker{i}"
                worker = launch([PROJECT/"scripts/luffy_math_pilot/worker.py","--model",ROOT/cfg["model_path"],
                    "--rpc",lane,"--max-lora-rank",cfg["lora_rank"],
                    "--max-num-seqs",cfg.get("sampler_max_num_seqs",16)],[gpu],f"worker{i}.log",True)
                workers.append((worker,lane))
            actor = launch([Path(__file__), "train", "--config", config_file, "--actor-gpu", actor_gpu, "--sampling-session", session],
                           gpus[:1], "train.log", True)
            stage("training",gpus=gpus,batches=cfg["training_questions"]*cfg["epochs"]//cfg["batch_size"])
            while actor.poll() is None:
                if any(worker.poll() is not None for worker,_ in workers):
                    raise RuntimeError("A sampling process exited")
                time.sleep(4)
            if actor.returncode:
                raise RuntimeError(f"Training actor exited {actor.returncode}")
            with ThreadPoolExecutor(max_workers=2) as pool:
                pending = [pool.submit(rpc,lane,dict(request_id=f"shutdown-{os.getpid()}-{i}",mode="shutdown"),90)
                           for i,(_,lane) in enumerate(workers)]
                for response in pending:
                    response.result()
            for worker,_ in workers:
                worker.wait(timeout=90)
        final = read(run_dir/"complete.json")
        adapter = Path(final["adapter"])
        assert sha(adapter/"adapter_model.safetensors") == final["adapter_sha256"]
        if train_only:
            stage("training_complete", updates=final["tx"], adapter=str(adapter))
            return
        merged = out_dir/"merged"
        if not (merged/"merge_manifest.json").exists():
            stage("merging")
            staging = out_dir/f".merge-{os.getpid()}"
            launch([ROOT/"finetuning/scripts/model/merge_same_source_dpo_adapter.py","--base",ROOT/cfg["model_path"],
                    "--adapter",adapter,"--output",staging],[],"merge.log")
            manifest = read(staging/"merge_manifest.json")
            assert manifest["adapter_sha256"] == final["adapter_sha256"]
            for name,item in manifest["files"].items():
                assert sha(staging/name) == item["sha256"]
            manifest["output"] = str(merged)
            save(staging/"merge_manifest.json",manifest)
            staging.rename(merged)
        assert read(merged/"merge_manifest.json")["adapter_sha256"] == final["adapter_sha256"]
        analysis = ROOT/"benchmark/eval/analysis"/cfg["name"]
        if not (analysis/"candidate_result.json").exists():
            stage("waiting_for_eval_gpus", sampling_gpus=sampling_gpus)
            eval_cards = devices(cfg, actor_gpu, sampling_gpus, False)
            save(run_dir/"eval_gpu_assignment.json",dict(gpus=eval_cards,unix=time.time()))
            stage("evaluating_666DEV",gpus=eval_cards)
            launch([ROOT/cfg["eval_entrypoint"],"--model",merged,"--arm","candidate",
                    "--replicas",len(eval_cards),"--run-name",cfg["name"]],eval_cards,"eval.log")
        evidence = read(analysis/"candidate_result.json")
        result = Path(evidence["run_dir"])
        assert sum(1 for _ in (result/"predictions.jsonl").open("rb")) == 666
        save(run_dir/"pipeline_complete.json",dict(questions=666,run_dir=str(result),merged=str(merged),unix=time.time()))
        stage("complete",run_dir=str(result))
    except Exception as exc:
        stage("failed",error=str(exc))
        raise
    finally:
        for proc in active:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for proc in active:
            if proc.poll() is None:
                proc.wait(timeout=60)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("preflight", "run", "train"))
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--train-only", action="store_true", help="Stop after the final training checkpoint")
    ap.add_argument("--actor-gpu", type=int, help="Physical GPU index for updates")
    ap.add_argument("--sampling-gpus", type=int, nargs=2, help="Reuse these GPUs for sampling and final evaluation")
    ap.add_argument("--sampling-session", help=argparse.SUPPRESS)
    a = ap.parse_args()
    config_file = a.config.resolve(strict=True)
    cfg = read(config_file)
    if config_file.stem != cfg["name"]:
        ap.error("the configuration name must match its file stem")
    run_dir = PROJECT / "runs" / cfg["name"]
    out_dir = ROOT / "finetuning/model/rl" / cfg["name"]
    actor_gpu = cfg["actor_gpu"] if a.actor_gpu is None else a.actor_gpu
    sampling_gpus = a.sampling_gpus or cfg["sampling_gpus"]
    if len(set([actor_gpu, *sampling_gpus])) != 3:
        ap.error("the actor and the two sampling GPUs must be distinct")
    run_dir.mkdir(parents=True, exist_ok=True)
    if a.stage == "train":
        if not a.sampling_session or not a.sampling_session.removeprefix("attempt-").isdigit():
            ap.error("launch training through the run stage")
        options = {}
        if cfg.get("stream_complete_groups"):
            from functools import partial
            from scripts.luffy_math_pilot.stream_groups import generate_parallel_groups
            options = dict(update_batch=partial(update, streamed=True), generate_batch=generate_parallel_groups)
        train(cfg, actor_gpu, a.sampling_session, config_file=config_file, run_dir=run_dir, out_dir=out_dir,
              sampler_count=len(sampling_gpus), **options)
    else:
        with (run_dir/"controller.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if a.stage == "preflight":
                preflight(cfg, config_file=config_file, run_dir=run_dir)
            elif not (run_dir/"pipeline_complete.json").exists():
                pipeline(cfg, actor_gpu, sampling_gpus, config_file=config_file, train_only=a.train_only)


if __name__ == "__main__":
    main()

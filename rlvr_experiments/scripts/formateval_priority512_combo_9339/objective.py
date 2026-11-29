"""Correct-only length shaping and gated response-only NLL in the native AdamW step."""
import math
from functools import partial
import torch

from inputs import CONFIG, OUT, ROOT, RUN, bank_contract, read, read_prepared, sha
from scripts.formateval_online_grpo import run_9339_kl as baseline
from scripts.luffy_math_pilot.stream_groups import generate_online_groups
from scripts.luffy_math_pilot.common import response_logps_batch


def length_advantages(rewards, samples, advantages, weight):
    lengths = [len(row["response_token_ids"]) for row in samples]
    valid = [i for i,r in enumerate(rewards) if r]
    shifts = [0.0] * len(samples)
    if len(valid) >= 2:
        shortest = min(lengths[i] for i in valid)
        distance = {i:min(1.,math.log2(lengths[i]/shortest)) for i in valid}
        center = sum(distance.values())/len(valid)
        for i in valid:
            shifts[i] = weight*(center-distance[i])
    return [a+d for a,d in zip(advantages,shifts,strict=True)], dict(lengths=lengths,length_shifts=shifts)


def add_supervision(model, params, cfg, groups, data, refs):
    active = []
    missing = 0
    for group in groups:
        if any(group["rewards"]):
            continue
        uid = group["id"]
        if uid in refs:
            active.append((group,refs[uid]))
        else:
            missing += 1
    metrics = dict(nll_questions=len(active),zero_groups_no_reference=missing,
                   bo_positive=0,en_positive=0,nll_target_tokens=0,weighted_nll_loss=0.,
                   auxiliary_grad_norm=0.,main_grad_norm=None,aux_to_main_ratio=None,gradient_cosine=None)
    if not active:
        return metrics
    # Keep the unmodified main gradient while accumulating the weighted NLL separately.
    main_grads = [p.grad for p in params]
    for p in params:
        p.grad = None
    for group, ref in active:
        target = ref["target"]
        prompt = data[group["id"]]["prompt_token_ids"]
        assert len(prompt)+len(target)<=cfg["max_model_len"]
        lp = response_logps_batch(model,[prompt],[target],cfg["head_chunk"],cfg["nll_temperature"])[0]
        nll = -lp.mean()
        term = (cfg["nll_coef"]/len(groups))*nll
        term.backward()
        group["positive"] = dict(ref_id=ref["ref_id"],lang=ref["lang"],completion_sha256=ref["completion_sha256"],
                                 tokens=len(target),nll=float(nll.detach()))
        metrics[ref["lang"]+"_positive"] += 1
        metrics["nll_target_tokens"] += len(target)
        metrics["weighted_nll_loss"] += float(term.detach())
        del lp,nll,term
    with torch.no_grad():
        squared_main,squared_aux,dot=(torch.zeros((),device=params[0].device,dtype=torch.float64) for _ in range(3))
        for param,gmain in zip(params,main_grads,strict=True):
            gaux = param.grad
            if gmain is not None:
                squared_main += torch.dot(gmain.reshape(-1),gmain.reshape(-1))
            if gaux is not None:
                squared_aux += torch.dot(gaux.reshape(-1),gaux.reshape(-1))
            if gmain is not None and gaux is not None:
                dot += torch.dot(gmain.reshape(-1),gaux.reshape(-1))
                gmain.add_(gaux)
            if gmain is not None:
                param.grad=gmain
        mn,an=math.sqrt(squared_main.item()),math.sqrt(squared_aux.item())
        metrics.update(main_grad_norm=mn,auxiliary_grad_norm=an,aux_to_main_ratio=an/mn if mn else None,
                       gradient_cosine=dot.item()/(mn*an) if mn and an else None)
    return metrics


def train(base, actor, session):
    cfg=read(CONFIG)
    prep=read_prepared(base)
    bank=read(RUN/"bank_selected.json")
    assert bank["contract"] == bank_contract(cfg,prep)
    cfg.update(model_path=str(base.resolve()),positive_bank_sha256=sha(RUN/"bank_selected.json"))
    update=partial(baseline.update, streamed=True,
                   shape=partial(length_advantages,weight=cfg["length_coef"]),
                   auxiliary=partial(add_supervision,refs=bank["references"]))
    baseline.train(cfg,actor,session,run_dir=RUN,out_dir=OUT,root=ROOT,config_file=CONFIG,sampler_count=1,update_batch=update,
                   generate_batch=generate_online_groups)

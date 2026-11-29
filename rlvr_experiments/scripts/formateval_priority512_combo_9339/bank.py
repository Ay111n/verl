"""Generate independent frozen-S0 banks and select at most one demonstration per UID."""
import gzip
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

from inputs import CONFIG, RUN, bank_contract, read, read_prepared, save, stable_number, text_sha
from contract import reference_tokens, student_reward
from rlvr.answer_verifier import verify_answer

TIBETAN = re.compile(r"[\u0f40-\u0f6c\u0f90-\u0fbc]")
ENGLISH = re.compile(r"[A-Za-z]{2,}")
CJK = re.compile(r"[\u3400-\u9fff]")
CONCLUSION = re.compile(r"(?:the (?:correct |final )?answer is|(?:final answer|correct option)\s*[:=])\s*(?:option\s+)?[\s*({]*([A-D])[\s*}).!]*$", re.I)
ENGLISH_ONLY = re.compile(r"(?:only (?:works|makes sense) in (?:the )?English|not (?:present|available) in the Tibetan (?:question|version|text))", re.I)


def screen(view, completion, finish, ids, eos, lang, cfg):
    verdict = verify_answer(view, prompt=view["prompt"], completion=completion, finish_reason=finish,
                            output_tokens=len(ids), max_new_tokens=cfg["max_new_tokens"])
    assert verdict["verifier_version"] == cfg["verifier_version"]
    if not student_reward(verdict) or finish != "stop":
        return "failed_answer_or_stop"
    if completion.count("</think>") != 1:
        return "missing_or_multiple_reasoning_boundaries"
    thought, final = completion.split("</think>")
    thought = thought.replace("<think>", "").strip()
    final = re.sub(r"<\|[^>]*\|>", "", final).strip()
    alpha = sum(len(w) for w in ENGLISH.findall(thought))
    if not alpha or alpha <= len(TIBETAN.findall(thought))+len(CJK.findall(thought)):
        return "missing_english_reasoning"
    bo = len(TIBETAN.findall(final))
    if not bo or bo < sum(len(w) for w in ENGLISH.findall(final))+len(CJK.findall(final)):
        return "missing_tibetan_answer"
    conclusion = CONCLUSION.search(thought)
    if conclusion and conclusion.group(1).upper() != view["canonical_answer"]:
        return "conflicting_conclusion"
    if lang == "en" and ENGLISH_ONLY.search(thought):
        return "english_only_clue"
    if not ids or eos in ids[:-1] or len(ids) + int(ids[-1] != eos) > cfg["max_new_tokens"]:
        return "incomplete_token_target"
    return "eligible"


def file_for(lang, uid):
    return RUN/"bank"/lang/(uid+".json.gz")


def read_bank_file(path, contract, lang, uid, cfg):
    with gzip.open(path, "rt", encoding="utf8") as f:
        v = json.load(f)
    assert (v["contract"],v["lang"],v["uid"]) == (contract,lang,uid)
    rows = v["records"]
    n = cfg["offline_per_language"]
    assert len(rows) == n and [r["rep"] for r in rows] == list(range(n))
    for r in rows:
        assert r["seed"] == stable_number("offline",cfg["offline_seed"],lang,uid,r["rep"])
    return rows


def generate_bank(base, lang):
    from vllm import LLM, SamplingParams
    cfg, prep = read(CONFIG), read_prepared(base)
    contract = bank_contract(cfg, prep)
    native = read(RUN/"training_prompts.json")
    prompts = native if lang == "bo" else read(RUN/"english_prompts.json")
    pending = []
    for uid in native:
        f = file_for(lang, uid)
        if f.exists():
            read_bank_file(f, contract, lang, uid, cfg)
        else:
            pending.append(uid)
    if not pending:
        return
    llm = LLM(model=str(base),dtype="bfloat16",tensor_parallel_size=1,max_model_len=32768,
              gpu_memory_utilization=.9,max_num_seqs=32,max_num_batched_tokens=2048,
              enable_prefix_caching=False,enable_chunked_prefill=True,
              generation_config="vllm",safetensors_load_strategy="eager")
    n = cfg["offline_per_language"]
    for start in range(0,len(pending),8):
        batch = pending[start:start+8]
        jobs = [(uid,rep,stable_number("offline",cfg["offline_seed"],lang,uid,rep)) for uid in batch for rep in range(n)]
        params = [SamplingParams(temperature=cfg["temperature"],top_p=cfg["top_p"],top_k=cfg["top_k"],
                                 max_tokens=cfg["max_new_tokens"],seed=seed,skip_special_tokens=False) for uid, rep, seed in jobs]
        outputs = llm.generate([{"prompt_token_ids":prompts[uid]["prompt_token_ids"]} for uid,rep,seed in jobs],params,use_tqdm=False)
        grouped = {uid:[] for uid in batch}
        for (uid,rep,seed), result in zip(jobs,outputs,strict=True):
            assert list(result.prompt_token_ids) == prompts[uid]["prompt_token_ids"]
            out = result.outputs[0]
            ids = list(out.token_ids)
            if not ids or out.finish_reason not in ("stop","length"):
                raise ValueError(f"Incomplete bank response {uid}/{lang}/{rep}")
            status = screen(native[uid],out.text,out.finish_reason,ids,prep["eos"],lang,cfg)
            grouped[uid].append(dict(rep=rep,seed=seed,completion=out.text,response_token_ids=ids,
                                     finish_reason=out.finish_reason,status=status))
        for uid, records in grouped.items():
            path = file_for(lang,uid)
            path.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
                temp_name=tmp.name
            try:
                with gzip.open(temp_name,"wt",encoding="utf8",compresslevel=2) as f:
                    json.dump(dict(uid=uid,lang=lang,contract=contract,records=records),f,ensure_ascii=False)
                os.replace(temp_name,path)
            finally:
                Path(temp_name).unlink(missing_ok=True)
        print(f"Frozen {lang}: {len(native)-len(pending)+min(start+len(batch),len(pending))}/{len(native)}",flush=True)


def choose(uid, pools, seed):
    for lang in ("bo","en"):
        passed=[r for r in pools[lang] if r["status"]=="eligible"]
        if passed:
            chosen=min(passed,key=lambda r:(stable_number("select",seed,uid,lang,r["rep"]),r["rep"]))
            return lang,chosen
    return None


def finalize(base):
    cfg, prep = read(CONFIG), read_prepared(base)
    contract = bank_contract(cfg,prep)
    refs, coverage, counts = {}, Counter(), Counter()
    for uid in read(RUN/"training_prompts.json"):
        pools = {lang:read_bank_file(file_for(lang,uid),contract,lang,uid,cfg) for lang in ("bo","en")}
        flags = []
        for lang, records in pools.items():
            flags.append(any(r["status"]=="eligible" for r in records))
            counts.update(f"{lang}/{r['status']}" for r in records)
        coverage[{(True,True):"both",(True,False):"bo_only",(False,True):"en_only",(False,False):"neither"}[tuple(flags)]]+=1
        hit=choose(uid,pools,cfg["selection_seed"])
        if hit:
            lang,rec=hit
            ref_id=f"{uid}/{lang}/{rec['rep']}"
            ids=reference_tokens(dict(response_token_ids=rec["response_token_ids"],rollout_id=ref_id),prep["eos"])
            refs[uid]=dict(lang=lang,rep=rec["rep"],seed=rec["seed"],ref_id=ref_id,
                           completion_sha256=text_sha(rec["completion"]),target=ids)
    assert sum(counts.values())==8192 and sum(coverage.values())==512
    save(RUN/"bank_selected.json",dict(contract=contract,coverage=dict(coverage),counts=dict(counts),references=refs))
    return dict(coverage)

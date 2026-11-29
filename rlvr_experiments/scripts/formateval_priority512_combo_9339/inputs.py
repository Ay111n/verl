"""Pinned input sources, tokenization and validation without reserving a GPU."""
import hashlib
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT.parents[1]
NAME = "formateval_9339_priority512_length_nll_20261129"
CONFIG = PROJECT / "configs" / (NAME + ".json")
RUN = PROJECT / "runs" / NAME
OUT = ROOT / "finetuning/model/rl" / NAME
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts/knowledge_grpo_intermittent_nll_v3"))
sys.path.insert(0, str(ROOT / "benchmark/eval/scripts"))

from contract import read, text_sha
from scripts.same_source_dpo_316.paired_dpo import read_rows, save, sha
from scripts.formateval_online_grpo.run_9339_kl import prompt_view


def stable_number(*parts):
    key = "|".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % (2**31 - 1)


def prepare(base):
    from importlib import metadata
    from transformers import AutoTokenizer
    import eval_multilingual_mcqa_vllm as evaluator
    from rlvr.answer_verifier import ANSWER_EXTRACTION_VERSION

    cfg = read(CONFIG)
    base = base.resolve(strict=True)
    pub = read(base / "publication.json")["source_identity"]
    assert (pub["step"], pub["epoch"], pub["dataset_rows"]) == (9339, 3, 49800)
    assert sha(base / "merge_manifest.json") == cfg["required_merge_sha256"]
    merge = read(base / "merge_manifest.json")
    assert pub["sha256"]["adapter_model.safetensors"] == merge["adapter_files_sha256"]["adapter_model.safetensors"] == cfg["required_origin_adapter_sha256"]
    for key, digest in merge["merged_output_files_sha256"].items():
        assert sha(base/key) == digest, key
    ds = ROOT / cfg["training_data"]
    eng = ROOT / cfg["english_view"]
    assert sha(ds) == cfg["train_sha256"] and sha(eng) == cfg["english_sha256"]
    assert sha(ds.parent/"manifest.json") == cfg["dataset_manifest_sha256"]
    dataset_manifest = read(ds.parent/"manifest.json")
    assert dataset_manifest["verification"]["protected_matches"] == 0
    assert sha(ROOT/cfg["eval_entrypoint"]) == cfg["eval_wrapper_sha256"]
    assert sha(ds.parent/"ordered_ids.txt") == cfg["id_order_sha256"]
    assert cfg["verifier_version"] == ANSWER_EXTRACTION_VERSION
    assert sha(ROOT/"benchmark/eval/scripts/mcqa_answer_extraction_multilingual.py") == cfg["choice_verifier_sha256"]
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    native, english = {}, {}
    for row, en in zip(read_rows(ds), read_rows(eng), strict=True):
        uid = row["id"]
        assert uid not in native and 0 <= row["answer"] < 4
        assert all(row[key] == en[key] for key in ("id", "source_dataset", "source_subject", "answer"))
        for data, lang, target in [(row, "bo", native), (en, "en", english)]:
            assert len(data["choices"]) == 4 and data["question"].strip() and all(x.strip() for x in data["choices"])
            target[uid] = prompt_view(data, tok, cfg["answer_request"][lang], cfg)
    assert len(native) == cfg["training_questions"] == 512
    assert text_sha("\n".join(native)+"\n") == cfg["id_order_sha256"]
    save(RUN/"training_prompts.json", native)
    save(RUN/"english_prompts.json", english)
    assert sha(RUN/"training_prompts.json") == cfg["native_prompts_sha256"]
    root = ROOT/"benchmark/eval"
    registry_file = root/"scripts/multilingual_mcqa_data_registry.json"
    registry = evaluator.load_registry(registry_file)
    aligned = evaluator.load_all_aligned_data(root, registry, "dev", 4)["bo"]["records"]
    assert len(aligned) == 666 and not set(native).intersection(r["uid"] for r in aligned)
    prompts, _, _ = evaluator._make_prompts(tok, aligned, 4, "bo", "on")
    counts = [evaluator.tokenizer_encode_length(tok, p) for p in prompts]
    assert max(counts) + cfg["eval_output_limit"] <= cfg["eval_context"]
    eval_hash = text_sha("\n".join(text_sha(p) for p in prompts)+"\n")
    assert eval_hash == cfg["dev_prompt_order_sha256"]
    prep = dict(config_sha256=sha(CONFIG), model=str(base), model_step=9339,
                model_sha256=cfg["required_merge_sha256"], prompts_sha256=sha(RUN/"training_prompts.json"),
                english_prompts_sha256=sha(RUN/"english_prompts.json"), eos=tok.eos_token_id,
                train_count=len(native), dev_count=len(aligned), dev_prompt_order_sha256=eval_hash,
                dev_max_prompt_tokens=max(counts), python=sys.executable,
                versions={k:metadata.version(k) for k in ("torch","vllm","transformers","peft")})
    save(RUN/"preflight.json", prep)
    return prep


def bank_contract(cfg, prep):
    return dict(config_sha256=sha(CONFIG), model_sha256=prep["model_sha256"],
                native_prompts=prep["prompts_sha256"], english_prompts=prep["english_prompts_sha256"],
                bank_code=sha(Path(__file__).with_name("bank.py")), draws=cfg["offline_per_language"])


def read_prepared(base):
    prep = read(RUN/"preflight.json")
    assert prep["model"] == str(base.resolve()) and prep["config_sha256"] == sha(CONFIG)
    assert prep["prompts_sha256"] == sha(RUN/"training_prompts.json")
    assert prep["english_prompts_sha256"] == sha(RUN/"english_prompts.json")
    assert sha(base/"merge_manifest.json") == prep["model_sha256"]
    return prep

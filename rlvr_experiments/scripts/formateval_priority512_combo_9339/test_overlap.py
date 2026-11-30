"""Regression checks for changing execution order without changing the policy objective."""
import tempfile
import time
from threading import Barrier
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from inputs import read, save
from objective import add_supervision, baseline, length_advantages
from scripts.luffy_math_pilot import stream_groups


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=torch.nn.Parameter(torch.tensor([.19,-.11]))
        self.frozen=False

    @contextmanager
    def disable_adapter(self):
        self.frozen=True
        try: yield
        finally: self.frozen=False


def likelihood(model,prompts,targets,chunk,temp,return_raw=False):
    scores=[]
    for p,t in zip(prompts,targets,strict=True):
        target=torch.tensor(t,dtype=torch.float32)
        base=-1.5-.02*target
        if not model.frozen:
            base=base+model.weight[0]*(target+p[0])/10+model.weight[1]*target.square()/20
        scores.append(base/temp)
    return (scores,[torch.zeros_like(lp) for lp in scores]) if return_raw else scores


class OverlapTest(unittest.TestCase):
    def test_group_spool_requires_exact_seeds_and_final_digests(self):
        batch=["a","b"]; data={u:{"prompt_token_ids":[i+1]} for i,u in enumerate(batch)}
        cfg=dict(rollouts_per_question=8,sampling_seed=12,temperature=.6,top_p=1,top_k=-1,max_new_tokens=8192)
        def callbacks(llm, prompts, params, lora, publish):
            for i in reversed(range(len(prompts))): publish(i,i)
        def record(row,output,raw):
            return dict(row,response_token_ids=[3],finish_reason="stop",raw_logprobs=[-1.],completion=str(output))
        with tempfile.TemporaryDirectory() as tmp, patch("sampling.sync",return_value=.1), patch.object(stream_groups,"stream_generate",side_effect=callbacks):
            lane=Path(tmp)
            def publish(tag,corrupt):
                req=lane/(tag+"-gen-w0-r0.request.json")
                limit=time.monotonic()+8
                while not req.is_file():
                    if time.monotonic()>limit:raise TimeoutError(req)
                    time.sleep(.01)
                r=read(req)
                out=stream_groups.publish_groups(None,r["prompts"],[],None,r,lane,"digest",record)
                if corrupt:out["group_sha256"]["0"]="wrong"
                save(lane/(r["request_id"]+".response.json"),dict(request_id=r["request_id"],adapter_sha256="digest",elapsed_seconds=.2,**out))
            for tag,bad in [("valid",False),("changed",True)]:
                groups,times=stream_groups.generate_online_groups(batch,data,cfg,[lane],tag,"adapter","digest",1,"formal")
                with ThreadPoolExecutor(1) as executor:
                    job=executor.submit(publish,tag,bad)
                    if bad:
                        with self.assertRaises(AssertionError): list(groups)
                    else:
                        by_uid=dict(groups)
                        self.assertEqual(set(by_uid),set(batch))
                        self.assertEqual([x["rollout_index"] for x in by_uid["b"]],list(range(8)))
                        self.assertEqual(times["worker_seconds"],[.2])
                    job.result()

    def test_parallel_replicas_preserve_seeds_and_propagate_ack_failures(self):
        from sampling import rollout_prompts
        batch = list("abcdef")
        data = {uid: {"prompt_token_ids": [i]} for i, uid in enumerate(batch)}
        cfg = dict(sampling_seed=17, rollouts_per_question=8)
        expected = rollout_prompts(batch, data, cfg, 1, "formal")
        for broken in (False, True):
            gate = Barrier(2)
            def lane_groups(questions, data, cfg, lanes, tag, adapter, digest, cursor, stage):
                lane = lanes[0]
                self.assertEqual(questions, batch[lane::2])
                self.assertEqual((adapter, digest, cursor, stage), ("adapter", "digest", 1, "formal"))
                gate.wait(timeout=4)
                def emit():
                    for uid in questions:
                        yield uid, rollout_prompts([uid], data, cfg, cursor, stage)
                    if broken and lane == 1:
                        raise RuntimeError("invalid final digest")
                return emit(), dict(sync_seconds=.1, generation_window_monotonic=[lane, 4+lane],
                                    worker_seconds=[10+lane])
            with patch.object(stream_groups, "generate_online_groups", side_effect=lane_groups):
                groups, timing = stream_groups.generate_parallel_groups(batch, data, cfg, [0, 1], "b1",
                                                                         "adapter", "digest", 1, "formal")
                if broken:
                    with self.assertRaisesRegex(RuntimeError, "invalid final digest"):
                        list(groups)
                else:
                    by_uid = dict(groups)
                    self.assertEqual([r for uid in batch for r in by_uid[uid]], expected)
                    self.assertEqual(timing["worker_seconds"], [10, 11])
                    self.assertEqual(timing["generation_window_monotonic"], [0, 5])

    def test_ordered_and_overlap_paths_make_one_matching_combined_update(self):
        cfg=dict(rollouts_per_question=8,verifier_version="v3",max_new_tokens=8192,likelihood_temperature=.6,
                 head_chunk=128,kl_coef=.001,clip=.2,max_model_len=32768,nll_temperature=1.,nll_coef=.1)
        ids=["all_wrong","all_correct","mixed"]
        data={u:dict(prompt=u,prompt_token_ids=[i+1],canonical_answer="A") for i,u in enumerate(ids)}
        scores=[[0]*8,[1]*8,[1,0]*4]
        groups=[]
        for i,u in enumerate(ids):
            g=[]
            for j in range(8):
                target=[1+(j%3)]*(j+1)
                g.append(dict(id=u,rollout_index=j,prompt_token_ids=data[u]["prompt_token_ids"],
                              response_token_ids=target,raw_logprobs=[0.]*len(target),seed=i*8+j,
                              finish_reason="stop",completion="A" if scores[i][j] else "B"))
            groups.append(g)
        refs={ids[0]:dict(target=[3,2,1],lang="en",completion_sha256="sample",ref_id="r")}
        def verify(row,*,completion,**kwargs):
            return dict(verifier_version="v3",execution_valid=True,answer_correct=completion=="A",
                        answer_extractable=True,truncated=False,extracted_answer=completion,parse_status="ok",choice_method="letter")
        def finish(opt,params,cfg,policy):
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.))
            opt.step()
            return dict(grad_norm=norm)
        run=[]
        with patch.object(baseline,"verify_answer",side_effect=verify), patch.object(baseline,"response_logps_batch",side_effect=likelihood), patch("objective.response_logps_batch",side_effect=likelihood), patch.object(baseline,"finish_update",side_effect=finish) as step:
            for streamed in (False,True):
                model=TinyPolicy()
                opt=torch.optim.SGD(model.parameters(),lr=.1)
                rows=iter(reversed(list(zip(ids,groups)))) if streamed else sum(groups,[])
                times={"generation_window_monotonic":[0.,time.monotonic()]} if streamed else {}
                ev=baseline.update(model,opt,list(model.parameters()),cfg,{"policy":0},ids,rows,data,times,
                     streamed=streamed,shape=partial(length_advantages,weight=.1),auxiliary=partial(add_supervision,refs=refs))
                run.append((model.weight.detach().clone(),model.weight.grad.clone(),ev))
            self.assertEqual(step.call_count,2)
        for index in (0,1):torch.testing.assert_close(run[0][index],run[1][index])
        a,b=run[0][2],run[1][2]
        for key in ("groups","group_histogram","nll_questions","output_tokens","online_responses","correct_responses"):
            self.assertEqual(a[key],b[key])
        for key in ("sampled_kl","grpo_loss","grad_norm","weighted_nll_loss","main_grad_norm"):
            self.assertAlmostEqual(a[key],b[key],places=6)
        self.assertEqual(b["nll_questions"],1)
        self.assertEqual(b["online_responses"],24)


if __name__=="__main__":
    unittest.main()

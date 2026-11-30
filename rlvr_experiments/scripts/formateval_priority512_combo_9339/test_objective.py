"""CPU checks for the two training signals not present in the ordinary GRPO control."""
import unittest
from unittest.mock import patch

import torch

from scripts.formateval_priority512_combo_9339.run import gpu_assignment
from bank import choose, screen
from contract import advantages, reference_tokens
from inputs import CONFIG, read
from objective import add_supervision, length_advantages


class CompositeObjectiveTest(unittest.TestCase):
    def test_vllm_devices_use_ordinals_for_uuid_and_index_requests(self):
        inventory = "0, GPU-first, NVIDIA A100-SXM4-80GB\n1, GPU-second, NVIDIA A100-SXM4-80GB\n"
        with patch("scripts.formateval_priority512_combo_9339.run.subprocess.check_output", return_value=inventory), patch.dict(
            "os.environ", {"CUDA_VISIBLE_DEVICES": "0,1"}
        ):
            self.assertEqual(gpu_assignment(["GPU-second", "0"]), ["1", "0"])
            with self.assertRaises(ValueError):
                gpu_assignment(["0", "GPU-first"])

    def test_length_signal_preserves_correctness_and_center(self):
        for k in range(9):
            rewards = [int(i < k) for i in range(8)]
            samples = [{"response_token_ids": [1] * (i + 1)} for i in range(8)]
            original = advantages(rewards, 8)
            result, details = length_advantages(rewards, samples, original, .1)
            shifts = details["length_shifts"]
            self.assertEqual(result[k:], original[k:])
            self.assertAlmostEqual(sum(result), 0.)
            self.assertLessEqual(max(abs(x) for x in shifts), .1)
            if k < 2:
                self.assertEqual(result, original)
            else:
                self.assertGreater(result[0], result[k-1])
                if k < 8:
                    self.assertGreater(min(result[:k]), max(result[k:]))
        rewards = [1] * 8
        equal = [{"response_token_ids": [2, 3]}] * 8
        result, _ = length_advantages(rewards, equal, [0.] * 8, .1)
        self.assertEqual(result, [0.] * 8)

    def test_native_priority_and_frozen_selection(self):
        hits = [dict(rep=i, status="eligible") for i in (0, 3, 4)]
        miss = [dict(rep=2, status="failed_answer_or_stop")]
        ref = choose("uid", {"bo": hits, "en": hits}, 42)
        self.assertEqual(ref[0], "bo")
        self.assertEqual(ref, choose("uid", {"bo": list(reversed(hits)), "en": hits}, 42))
        self.assertEqual(choose("uid", {"bo": miss, "en": hits}, 42)[0], "en")
        self.assertIsNone(choose("uid", {"bo": miss, "en": miss}, 42))

    def test_verified_target_and_reasoning_boundary(self):
        cfg = read(CONFIG)
        view = dict(domain="knowledge", prompt="<think>\n", canonical_answer="A",
                    options_bo=dict(A="ཀ", B="ཁ", C="ག", D="ང"))
        text = "The evidence supports the first option. The correct answer is A.</think>\nལན་ཡང་དག་པ་ནི་ A ཡིན།"
        args = ([1,2,3], 3, "en", cfg)
        self.assertEqual(screen(view, text, "stop", *args), "eligible")
        self.assertNotEqual(screen(view, text.replace("is A.", "is B."), "stop", *args), "eligible")
        self.assertNotEqual(screen(view, text, "length", *args), "eligible")
        self.assertNotEqual(screen(view, text.replace(" A ཡིན", " B ཡིན"), "stop", *args), "eligible")
        self.assertNotEqual(screen(view, text.replace("</think>", "</think></think>"), "stop", *args), "eligible")
        self.assertEqual(reference_tokens(dict(response_token_ids=[1,2,3],rollout_id="r"),3), [1,2,3])
        self.assertEqual(reference_tokens(dict(response_token_ids=[1,2],rollout_id="r"),3), [1,2,3])

    def test_auxiliary_gradients_use_same_batch_step_and_native_prompts(self):
        param = torch.nn.Parameter(torch.tensor([1.,2.]))
        param.grad = torch.tensor([3.,4.])
        groups = [dict(id=str(i), rewards=[0]*8 if i < 3 else [1]+[0]*7) for i in range(16)]
        data = {g["id"]: {"prompt_token_ids":[100+i]} for i,g in enumerate(groups)}
        refs = {str(i):dict(target=[5]*(i+2),ref_id=str(i),lang=lang,completion_sha256="checked")
                for i,lang in ((0,"bo"),(1,"en"),(3,"bo"))}
        calls = []
        def fake(model,prompts,targets,chunk,temp):
            calls.append((prompts[0],temp))
            return [-(param[0] + 2*param[1]).expand(len(targets[0]))]
        cfg = dict(max_model_len=32768, head_chunk=128, nll_temperature=1., nll_coef=.1)
        with patch("objective.response_logps_batch", side_effect=fake):
            stats = add_supervision(None,[param],cfg,groups,data,refs)
        self.assertEqual(calls, [([100],1.),([101],1.)])
        self.assertEqual((stats["nll_questions"],stats["zero_groups_no_reference"]), (2,1))
        self.assertEqual((stats["bo_positive"],stats["en_positive"],stats["nll_target_tokens"]), (1,1,5))
        self.assertAlmostEqual(stats["weighted_nll_loss"], .1/16*2*5.)
        self.assertAlmostEqual(stats["main_grad_norm"], 5.)
        expected_aux = .1/16*2*torch.tensor([1.,2.])
        self.assertAlmostEqual(stats["auxiliary_grad_norm"], float(expected_aux.norm()), places=6)
        torch.testing.assert_close(param.grad, torch.tensor([3.,4.])+expected_aux)
        self.assertFalse(any("positive" in group for group in groups[2:]))
        with patch("objective.response_logps_batch", side_effect=AssertionError):
            stats = add_supervision(None,[param],cfg,groups,data,{})
        self.assertEqual(stats["nll_questions"], 0)


if __name__ == "__main__":
    unittest.main()

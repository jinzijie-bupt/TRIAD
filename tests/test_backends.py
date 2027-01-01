"""HFOracle and vLLM backends; skipped if the packages are missing.

The HFOracle test needs TRIAD_HF_MODEL=<small causal LM with one token per digit, e.g. Qwen2.5-0.5B>.
"""
import importlib.util
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

HAVE_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None
HAVE_VLLM = importlib.util.find_spec("vllm") is not None
HF_MODEL = os.environ.get("TRIAD_HF_MODEL")


@unittest.skipUnless(HAVE_TORCH and HF_MODEL, "needs torch + transformers and TRIAD_HF_MODEL")
class TestHFOracle(unittest.TestCase):
    def test_identity_and_teacher_forcing(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from triad.grammar import Grammar
        from triad.enumeration import exact_map
        from triad.oracles import HFOracle, tf_logprob
        tok = AutoTokenizer.from_pretrained(HF_MODEL)
        model = AutoModelForCausalLM.from_pretrained(HF_MODEL, dtype=torch.float32).eval()
        g = Grammar(tok)
        txt = ""
        for q, a in [("a man opens the door", "4 to 9"), ("a dog runs", "12 to 20"), ("a child claps", "7 to 15")]:
            txt += f"Video length: 30 seconds. Event: {q}.\n<answer>{a}</answer><|endoftext|>\n"
        txt += "Video length: 30 seconds. Event: a dog runs.\n<answer>"
        pids = tok.encode(txt, add_special_tokens=False)
        self.assertEqual(pids[-len(g.ANS):], g.ANS)
        orc = HFOracle(model, pids, topk=20, full_tail=True, eos=sorted(g.EOS))
        mp = exact_map(orc, g, 30, dict(bin_from=0, end_rep1=False, eps=1e-5))
        self.assertAlmostEqual(mp["identity"], 1.0, delta=1e-6)
        top = mp["entry_str"][:5]
        lp = tf_logprob(model, pids, [g.answer_tokens(s, e) for s, e in top], batch=5)
        for (s, e), x, line in zip(top, mp["entries"][:5], lp):
            self.assertLess(abs(x[3] - math.exp(line)), 1e-4)


@unittest.skipUnless(HAVE_VLLM, "needs vllm")
class TestVLLMImport(unittest.TestCase):
    def test_sampling_params(self):
        from triad.oracles import VLLMOracle
        o = VLLMOracle(None, "", None, topk=20)
        sp = o._params(3)
        self.assertEqual(sp.max_tokens, 3)
        self.assertEqual(sp.logprobs, 20)


if __name__ == "__main__":
    unittest.main()

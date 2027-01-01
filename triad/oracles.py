"""Next-token distributions at the nodes of the answer tree, from transformers (HFOracle) or vLLM (VLLMOracle).

torch, transformers and vllm are imported only when they are used.
"""
import copy


class HFOracle:
    """transformers backend with a cached prefix; nodes of equal length are batched.

    full_tail=True also returns the exact mass outside the top-k, which makes the mass identity of exact_map a real
    check. The softmax runs in float64 because float32 drifts by about 1e-6 per node over a large vocabulary.
    """

    def __init__(self, model, prefix_ids, topk=20, batch=64, full_tail=True, eos=()):
        import torch
        self.torch = torch
        self.m = model
        self.topk = int(topk)
        self.batch = int(batch)
        self.full_tail = bool(full_tail)
        self.eos = set(eos)
        self.dev = next(model.parameters()).device
        self.prefix = list(prefix_ids)
        with torch.inference_mode():
            out = model(input_ids=torch.tensor([self.prefix[:-1]], device=self.dev), use_cache=True)
        self.cache0 = out.past_key_values
        self.cache = {}
        self.n_forward = 0

    def _expand(self, B):
        return expand_cache(self.cache0, B, self.dev)

    def _record(self, node, row):
        torch = self.torch
        lp = torch.log_softmax(row.double(), -1)
        v, i = torch.topk(lp, self.topk)
        tail = None
        if self.full_tail:
            m = lp.clone()
            m[i] = -float("inf")
            tail = float(torch.exp(torch.logsumexp(m, -1)))
        self.cache[node] = ({int(a): float(b) for a, b in zip(i.tolist(), v.tolist())}, tail)
        return int(i[0])

    def run(self, nodes, k):
        torch = self.torch
        by = {}
        for n in nodes:
            by.setdefault(len(n), []).append(tuple(n))
        with torch.inference_mode():
            for L, grp in sorted(by.items()):
                for c0 in range(0, len(grp), self.batch):
                    ch = grp[c0:c0 + self.batch]
                    B = len(ch)
                    pkv = self._expand(B)
                    inp = torch.tensor([[self.prefix[-1]] + list(n) for n in ch], device=self.dev)
                    out = self.m(input_ids=inp, past_key_values=pkv, use_cache=True)
                    self.n_forward += 1
                    logits = out.logits[:, -1]
                    cur, alive = list(ch), [True] * B
                    for step in range(k):
                        gtok = [self._record(cur[b], logits[b]) if alive[b] else 0 for b in range(B)]
                        if step == k - 1:
                            break
                        for b in range(B):
                            if alive[b]:
                                if gtok[b] in self.eos:
                                    alive[b] = False
                                else:
                                    cur[b] = cur[b] + (gtok[b],)
                        if not any(alive):
                            break
                        out = self.m(input_ids=torch.tensor(gtok, device=self.dev).view(B, 1),
                                     past_key_values=out.past_key_values, use_cache=True)
                        self.n_forward += 1
                        logits = out.logits[:, -1]


def expand_cache(cache0, B, dev):
    import torch
    c = copy.deepcopy(cache0)
    if hasattr(c, "batch_repeat_interleave"):
        c.batch_repeat_interleave(B)
    else:
        c.reorder_cache(torch.zeros(B, dtype=torch.long, device=dev))
    return c


class VLLMOracle:
    """vLLM backend: one request per node, with automatic prefix caching.

    Every request repeats the prompt, the video and a fixed video id, so vLLM reuses the prefix. The returned prompt
    ids are checked against anchor + node.
    """

    def __init__(self, llm, base_text, tok, mm_data=None, mm_uuid=None, mm_kwargs=None, topk=20, check_ids=True,
                 sp_factory=None):
        self.llm, self.base, self.tok, self.mm, self.uuid, self.mmk = llm, base_text, tok, mm_data, mm_uuid, mm_kwargs
        self.topk, self.check = int(topk), bool(check_ids)
        self.cache = {}
        self.anchor_ids = None
        self.n_req = 0
        self._sp = {}
        self._spf = sp_factory

    def _params(self, k):
        if k not in self._sp:
            if self._spf is not None:
                self._sp[k] = self._spf(k, self.topk)
            else:
                from vllm import SamplingParams
                self._sp[k] = SamplingParams(max_tokens=int(k), temperature=0.0, logprobs=self.topk, detokenize=False,
                                             skip_special_tokens=False, n=1)
        return self._sp[k]

    def _req(self, node):
        txt = self.tok.decode(list(node), skip_special_tokens=False,
                              clean_up_tokenization_spaces=False) if node else ""
        r = {"prompt": self.base + txt}
        if self.mm is not None:
            r["multi_modal_data"] = self.mm
            if self.uuid is not None:
                r["multi_modal_uuids"] = {k: [self.uuid] * (len(v) if isinstance(v, list) else 1) for k,
                                          v in self.mm.items()}
            if self.mmk:
                r["mm_processor_kwargs"] = self.mmk
        return r

    def run(self, nodes, k):
        nodes = [tuple(n) for n in nodes]
        if self.anchor_ids is None and () not in nodes:
            self.run([()], 1)
        outs = self._gen(nodes, k)
        self._consume(nodes, outs)

    def _gen(self, nodes, k):
        return self.llm.generate([self._req(n) for n in nodes], sampling_params=self._params(k), use_tqdm=False)

    def _consume(self, nodes, outs):
        self.n_req += len(nodes)
        if () in nodes and self.anchor_ids is None:
            self.anchor_ids = list(outs[nodes.index(())].prompt_token_ids)
        for n, o in zip(nodes, outs):
            pid = list(o.prompt_token_ids)
            if self.check and pid != self.anchor_ids + list(n):
                raise ValueError(f"prompt ids of node {n} != anchor + node (len {len(pid)} vs "
                                 f"{len(self.anchor_ids) + len(n)}); tail {pid[-12:]}")
            g = o.outputs[0]
            toks, lps = list(g.token_ids), g.logprobs
            cur = n
            for j in range(len(lps)):
                pos = lps[j]
                self.cache[cur] = ({int(t): float(L.logprob) for t, L in pos.items()}, None)
                if j < len(toks):
                    cur = cur + (int(toks[j]),)


# ---- helpers for tests / checks
def tf_logprob(model, prefix_ids, conts, batch=32):
    """log P(continuation | prefix) by teacher forcing without a cache (used to check the maps)."""
    import torch
    dev = next(model.parameters()).device
    res = [None] * len(conts)
    by = {}
    for i, c in enumerate(conts):
        by.setdefault(len(c), []).append(i)
    n0 = len(prefix_ids)
    with torch.inference_mode():
        for L, idx in by.items():
            for c0 in range(0, len(idx), batch):
                ch = idx[c0:c0 + batch]
                x = torch.tensor([list(prefix_ids) + list(conts[i]) for i in ch], device=dev)
                lp = torch.log_softmax(model(input_ids=x).logits.double(), -1)
                for b, i in enumerate(ch):
                    tgt = x[b, n0:]
                    res[i] = float(lp[b, n0 - 1:n0 - 1 + L].gather(-1, tgt.view(-1, 1)).sum())
    return res


def mc_sample(model, prefix_ids, n, max_new, seed, batch, stop_seqs, eos):
    """Plain sampling at temperature 1, without top-k or top-p (used to check the maps)."""
    import torch
    dev = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    res = []
    with torch.inference_mode():
        out0 = model(input_ids=torch.tensor([list(prefix_ids[:-1])], device=dev), use_cache=True)
        cache0 = out0.past_key_values
        while len(res) < n:
            B = min(batch, n - len(res))
            c = expand_cache(cache0, B, dev)
            inp = torch.full((B, 1), int(prefix_ids[-1]), device=dev)
            seqs = [[] for _ in range(B)]
            done = [False] * B
            for step in range(max_new):
                out = model(input_ids=inp, past_key_values=c, use_cache=True)
                c = out.past_key_values
                pr = torch.softmax(out.logits[:, -1].double(), -1).cpu()
                nxt = torch.multinomial(pr, 1, generator=gen).view(-1)
                for b in range(B):
                    if not done[b]:
                        seqs[b].append(int(nxt[b]))
                        if int(nxt[b]) in eos or any(len(seqs[b]) >= len(s) and seqs[b][-len(s):] == list(s)
                                                     for s in stop_seqs):
                            done[b] = True
                if all(done):
                    break
                inp = nxt.view(B, 1).to(dev)
            res.extend(seqs)
            print(f"  mc {len(res)}/{n}", flush=True)
    return res

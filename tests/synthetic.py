"""Synthetic tokenizer, language models and engines with known next-token distributions (numpy only)."""
import hashlib
import math
import numpy as np

VOCAB = ["<", "answer", ">", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", " to", " ", "</", "none",
         "<|im_end|>", "x", "y", "\n", "Q", ":"]


class SynthTokenizer:
    def __init__(self, vocab=None):
        self.vocab = list(vocab or VOCAB)
        self.ids = {t: i for i, t in enumerate(self.vocab)}
        self.order = sorted(self.vocab, key=len, reverse=True)
        self.eos_token_id = self.ids["<|im_end|>"]
        self.unk_token_id = None

    def encode(self, s, add_special_tokens=False):
        out, i = [], 0
        while i < len(s):
            for t in self.order:
                if s.startswith(t, i):
                    out.append(self.ids[t])
                    i += len(t)
                    break
            else:
                raise ValueError(f"cannot tokenize {s[i:i + 10]!r}")
        return out

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        return "".join(self.vocab[i] for i in ids)

    def convert_tokens_to_ids(self, t):
        return self.ids.get(t, self.unk_token_id)


class SynthLM:
    def __init__(self, seed=0, bonus=None, scale=1.0, vocab=None):
        self.seed = int(seed)
        tk = SynthTokenizer(vocab)
        self.nv = len(tk.vocab)
        b = np.zeros(self.nv)
        for t, v in (bonus or {"digit": 3.0, ".": 1.0, " to": 2.0, " ": 2.0, "</": 2.0, "answer": 2.0, ">": 2.0,
                               "none": 0.5}).items():
            if t == "digit":
                for d in range(10):
                    b[tk.ids[str(d)]] = v
            else:
                b[tk.ids[t]] = v
        self.bonus = b
        self.scale = float(scale)
        self._memo = {}

    def logprobs(self, node):
        """float64 log-probabilities over the vocabulary at this node."""
        node = tuple(node)
        if node not in self._memo:
            h = int.from_bytes(hashlib.sha256(repr((self.seed, node)).encode()).digest()[:8], "little")
            z = np.random.default_rng(h).normal(0.0, self.scale, self.nv) + self.bonus
            z = z - z.max()
            self._memo[node] = z - math.log(np.exp(z).sum())
        return self._memo[node]

    def prob(self, node, tok):
        return float(np.exp(self.logprobs(node)[tok]))


class GrammarLM(SynthLM):
    """next-token logits = seeded noise (scale) + `allowed` on the tokens that keep the answer "S to E</answer>" well
    formed with S, E <= hi and at most max_dec decimals (+ `close` on " to" / "</" once the number is complete);
    deterministic in (seed, node). Most of the mass is on well-formed answers, so the maps are dense and eps
    pruning matters.
    """

    def __init__(self, seed=0, hi=6.0, max_dec=2, scale=1.5, allowed=8.0, close=1.0):
        super().__init__(seed, bonus={}, scale=scale)
        self.hi, self.max_dec, self.allowed, self.close = float(hi), int(max_dec), float(allowed), float(close)
        self.tk = SynthTokenizer()

    def _allowed(self, node):
        ids = self.tk.ids
        I2D = {ids[str(d)]: str(d) for d in range(10)}
        state, num = "s", ""
        for t in node:
            if state in ("s", "e"):
                if t in I2D:
                    num += I2D[t]
                elif t == ids["."]:
                    num += "."
                elif state == "s" and t == ids[" to"]:
                    state = "sp"
                elif state == "e" and t == ids["</"]:
                    state = "a"
                else:
                    return [], []
            elif state == "sp":
                state, num = ("e", "") if t == ids[" "] else ("x", "")
            elif state == "a":
                state = "g" if t == ids["answer"] else "x"
            elif state == "g":
                state = "z" if t == ids[">"] else "x"
            else:
                return [], []
        if state in ("s", "e"):
            ip, dot, dp = num.partition(".")
            al = []
            for d in range(10):
                if dot:
                    ok = len(dp) < self.max_dec
                else:
                    ok = ip != "0" and float(ip + str(d)) <= self.hi
                if ok:
                    al.append(ids[str(d)])
            if ip and not dot and self.max_dec > 0:
                al.append(ids["."])
            cl = []
            if ip and not (dot and not dp):
                cl = [ids[" to"] if state == "s" else ids["</"]]
            return al + cl, cl
        return {"sp": [ids[" "]], "a": [ids["answer"]], "g": [ids[">"]], "z": [ids["<|im_end|>"]]}.get(state, []), []

    def logprobs(self, node):
        node = tuple(node)
        if node not in self._memo:
            h = int.from_bytes(hashlib.sha256(repr((self.seed, "g", node)).encode()).digest()[:8], "little")
            z = np.random.default_rng(h).normal(0.0, self.scale, len(VOCAB))
            al, cl = self._allowed(node)
            for t in al:
                z[t] += self.allowed
            for t in cl:
                z[t] += self.close
            z = z - z.max()
            self._memo[node] = z - math.log(np.exp(z).sum())
        return self._memo[node]


def topk_of(lp, k):
    """top-k (token id -> logprob) in descending order, ties by token id."""
    o = sorted(range(len(lp)), key=lambda i: (-lp[i], i))[:k]
    return {int(i): float(lp[i]) for i in o}, o


class SynthOracle:
    def __init__(self, lm, topk=20, full_tail=True, eos=()):
        self.lm, self.topk, self.full_tail, self.eos = lm, int(topk), bool(full_tail), set(eos)
        self.cache = {}
        self.n_req = 0

    def _record(self, node):
        lp = self.lm.logprobs(node)
        d, o = topk_of(lp, self.topk)
        tail = None
        if self.full_tail:
            rest = np.ones(len(lp), bool)
            rest[o] = False
            tail = float(np.exp(lp[rest]).sum())
        self.cache[node] = (d, tail)
        return o[0]

    def run(self, nodes, k):
        for n in nodes:
            cur = tuple(n)
            self.n_req += 1
            for step in range(k):
                gt = self._record(cur)
                if step == k - 1 or gt in self.eos:
                    break
                cur = cur + (gt,)


class _LP:
    def __init__(self, v):
        self.logprob = v


class _Comp:
    def __init__(self, toks, lps):
        self.token_ids = toks
        self.logprobs = lps


class _Out:
    def __init__(self, ids, toks, lps):
        self.prompt_token_ids = ids
        self.outputs = [_Comp(toks, lps)]


class SP:
    """minimal sampling parameters: k generated tokens, top-k logprobs."""

    def __init__(self, k, topk):
        self.k, self.topk = int(k), int(topk)


class FakeLLM:
    """generate(requests, sampling_params): sampling_params = SP or a list of SP (one per request)."""

    def __init__(self, lm, tok, prefix_text, eos=()):
        self.lm, self.tok = lm, tok
        self.pids = tok.encode(prefix_text)
        self.eos = set(eos)
        self.calls = 0
        self.requests = 0

    def generate(self, reqs, sampling_params=None, use_tqdm=False):
        sps = sampling_params if isinstance(sampling_params, list) else [sampling_params] * len(reqs)
        self.calls += 1
        self.requests += len(reqs)
        outs = []
        for r, sp in zip(reqs, sps):
            k, topk = sp.k, sp.topk
            ids = self.tok.encode(r["prompt"])
            assert ids[:len(self.pids)] == self.pids, "text prompt does not re-tokenize to the prefix"
            cur = tuple(ids[len(self.pids):])
            toks, lps = [], []
            for j in range(k):
                d, o = topk_of(self.lm.logprobs(cur), topk)
                lps.append({t: _LP(v) for t, v in d.items()})
                toks.append(o[0])
                if o[0] in self.eos:
                    break
                cur = cur + (o[0],)
            outs.append(_Out(ids, toks, lps))
        return outs


def open_logprobs(lm, j, want, bonus):
    """stand-in distribution before the j-th answer-prefix token: SynthLM node (-1 - j,), plus `bonus` on the token
    `want`.
    """
    z = np.array(lm.logprobs((-1 - j,)), dtype=float)
    z[want] += bonus
    z = z - z.max()
    return z - math.log(np.exp(z).sum())


class _TOut:
    def __init__(self, ids, cached, toks, lps):
        self.prompt_token_ids = ids
        self.num_cached_tokens = cached
        self.outputs = [_Comp(toks, lps)]


class FakeTreeEngine:
    """generate(reqs) with the request kinds of tree_engine.TreeEngine. lm_of(gid, key) -> SynthLM of that anchor.
    Node requests return the top-k {token id: logprob} dict at every step (floats, like the tree engine) and up to
    k greedy tokens, stopping after an end-of-sequence token. "open" returns the distributions before each of the
    last n_open anchor tokens: open_logprobs(lm, j, want) (SynthLM node (-1 - j,) with open_bonus added to the
    answer-prefix token; a fixed, known stand-in). calls[i] = list of (gid, key, len(node), k) of the node requests
    of engine call i.
    """

    def __init__(self, lm_of, topk=20, eos=(), n_open=3, open_bonus=0.0):
        self.lm_of = lm_of
        self.topk = int(topk)
        self.eos = set(eos)
        self.n_open = int(n_open)
        self.open_bonus = float(open_bonus)
        self.groups = {}
        self.n_prefill = 0
        self.calls = []
        self.released = []

    def prefill(self, gid, maps, pixel_values_videos=None, video_grid_thw=None):
        assert gid not in self.groups, f"group {gid} prefilled twice"
        self.groups[gid] = {k: list(v) for k, v in maps.items()}
        self.n_prefill += 1

    def release(self, gid):
        self.groups.pop(gid, None)
        self.released.append(gid)

    def generate(self, reqs, sampling_params=None, use_tqdm=False):
        outs = [None] * len(reqs)
        for i, r in enumerate(reqs):
            if r["kind"] == "prefill":
                self.prefill(r["gid"], r["maps"], r.get("pixel_values_videos"), r.get("video_grid_thw"))
                outs[i] = _TOut([], 0, [], [])
        rec = []
        for i, r in enumerate(reqs):
            if r["kind"] != "node":
                continue
            A = self.groups[r["gid"]][r["map"]]
            lm = self.lm_of(r["gid"], r["map"])
            cur = tuple(r["node"])
            toks, lps = [], []
            for j in range(int(r["k"])):
                d, o = topk_of(lm.logprobs(cur), self.topk)
                lps.append(d)
                toks.append(o[0])
                if o[0] in self.eos:
                    break
                cur = cur + (o[0],)
            outs[i] = _TOut(A + list(r["node"]), len(A), toks, lps)
            rec.append((r["gid"], r["map"], len(r["node"]), int(r["k"])))
        if rec:
            self.calls.append(rec)
        for i, r in enumerate(reqs):
            if r["kind"] == "open":
                A = self.groups[r["gid"]][r["map"]]
                lm = self.lm_of(r["gid"], r["map"])
                ans = A[-self.n_open:]
                toks, lps = [], []
                for j in range(self.n_open):
                    d, o = topk_of(open_logprobs(lm, j, ans[j], self.open_bonus), self.topk)
                    lps.append(d)
                    toks.append(o[0])
                    if o[0] != ans[j] or o[0] in self.eos:
                        break
                outs[i] = _TOut(A[:-self.n_open], len(A) - self.n_open, toks, lps)
        return outs


# ---- brute force over the grammar
def canonical_numbers(hi, max_dec):
    """every canonical decimal string (no leading zero, at most max_dec decimals; "1.0" allowed) with value <= hi."""
    out = []
    for i in range(int(math.floor(hi)) + 1):
        out.append(str(i))
        if max_dec >= 1:
            for d1 in range(10):
                s1 = f"{i}.{d1}"
                if float(s1) <= hi:
                    out.append(s1)
                if max_dec >= 2:
                    for d2 in range(10):
                        s2 = f"{i}.{d1}{d2}"
                        if float(s2) <= hi:
                            out.append(s2)
    return out


def brute_force(lm, g, hi, max_dec):
    """{(s_str, e_str): P("S to E</answer>")} for all canonical S < E <= hi, S, E <= hi (full softmax, no top-k)."""
    nums = canonical_numbers(hi, max_dec)
    res = {}
    for s in nums:
        ps, node = 1.0, ()
        for t in g.num(s) + [g.TO]:
            ps *= lm.prob(node, t)
            node = node + (t,)
        for e in nums:
            if float(e) <= float(s):
                continue
            p, n2 = ps, node
            for t in [g.SP] + g.num(e) + list(g.END):
                p *= lm.prob(n2, t)
                n2 = n2 + (t,)
            res[(s, e)] = p
    return res


def string_prob(lm, g, s, e):
    """P("S to E</answer>" | prefix) under the full distribution."""
    p, node = 1.0, ()
    for t in g.answer_tokens(s, e):
        p *= lm.prob(node, t)
        node = node + (t,)
    return p

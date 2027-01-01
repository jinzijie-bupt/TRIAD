"""Tree reader, engine: batched scoring of answer-tree nodes for Qwen3-VL (torch and transformers).

The prompt with the video goes through the Hugging Face model once. Nodes are then scored by a suffix decoder that
attends to [shared prefix | the prompt's own tail | the node's tokens] without copying the prefix. Up to
floating-point order, this equals a plain forward of prompt + node.
"""
import inspect
import time
import torch

VER = "triad tree_engine 1.0"


class Out:
    """Minimal stand-in for a vLLM RequestOutput."""
    __slots__ = ("prompt_token_ids", "num_cached_tokens", "outputs")

    def __init__(self, pid, cached, toks, lps):
        self.prompt_token_ids = pid
        self.num_cached_tokens = cached
        self.outputs = [Gen(toks, lps)]


class Gen:
    __slots__ = ("token_ids", "logprobs")

    def __init__(self, toks, lps):
        self.token_ids = toks
        self.logprobs = lps


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def merge_lse(o1, l1, o2, l2):
    """Merge attention outputs over two disjoint key sets, given their log-sum-exp."""
    m = torch.maximum(l1, l2)
    w1 = torch.exp(l1 - m)
    w2 = torch.exp(l2 - m)
    s = w1 + w2
    o = (o1 * w1.unsqueeze(-1) + o2 * w2.unsqueeze(-1)) / s.unsqueeze(-1)
    return o, m + torch.log(s)


class TreeEngine:
    def __init__(self, model_path=None, device="cuda", dtype=torch.bfloat16, attn="flash", topk=20, eos=(),
                 max_tokens_fwd=16384, max_reqs_fwd=2048, hf_attn="sdpa", n_open=3, model=None, log=print):
        """model_path is a Qwen3-VL checkpoint; alternatively pass a loaded model.

        max_tokens_fwd and max_reqs_fwd bound one batched forward. n_open is the number of answer-prefix tokens that
        end every prompt. attn is "flash" (vLLM's flash-attention kernel) or "torch" (exact softmax).
        """
        self.dev = torch.device(device)
        self.dtype = dtype
        self.acc = torch.float64 if dtype == torch.float64 else torch.float32
        self.log = log
        t0 = time.time()
        if model is None:
            from transformers import Qwen3VLForConditionalGeneration
            kw = dict(device_map=str(self.dev)) if self.dev.type == "cuda" else {}   # straight onto the card
            model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, dtype=dtype,
                                                                    attn_implementation=hf_attn, **kw)
        self.model = model.to(self.dev).eval()
        self.t_load = time.time() - t0
        # transformers >= 5
        self._mm_types = "mm_token_type_ids" in inspect.signature(self.model.model.get_rope_index).parameters
        lm = self.model.model.language_model
        self.lm = lm
        self.layers = list(lm.layers)
        self.cfg = lm.config
        self.H = self.cfg.num_attention_heads
        self.Hkv = self.cfg.num_key_value_heads
        self.D = getattr(self.cfg, "head_dim", None) or self.cfg.hidden_size // self.H
        self.G = self.H // self.Hkv
        self.scale = self.D ** -0.5
        self.topk = int(topk)
        self.eos = set(int(e) for e in eos)
        self.n_open = int(n_open)
        self.attn = attn
        self.max_tokens_fwd = int(max_tokens_fwd)
        self.max_reqs_fwd = int(max_reqs_fwd)
        self.groups = {}
        self.fa = None
        self.fa_ver = None
        if attn == "flash":
            from vllm.vllm_flash_attn import flash_attn_varlen_func
            self.fa = flash_attn_varlen_func
            try:
                from vllm.attention.utils.fa_utils import get_flash_attn_version
                self.fa_ver = get_flash_attn_version() or 2
            except Exception:
                self.fa_ver = 3 if torch.cuda.get_device_capability(self.dev)[0] == 9 else 2
        self.n_fwd = 0
        self.n_tok = 0
        self.n_req = 0
        self.t_fwd = 0.0
        self.t_prefill = 0.0
        self.n_prefill = 0
        self.n_calls = 0

    # ---- attention parts
    def _seg_attn(self, q, k, v, cq=None, ck=None):
        """Attention of q [n, H, D] over a shared segment k, v [N, Hkv, D] -> (output, log-sum-exp)."""
        n, N = q.shape[0], k.shape[0]
        if self.attn == "flash":
            if cq is None:
                cq = torch.tensor([0, n], dtype=torch.int32, device=q.device)
                ck = torch.tensor([0, N], dtype=torch.int32, device=q.device)
            o, lse = self.fa(q.contiguous(), k, v, max_seqlen_q=n, cu_seqlens_q=cq, max_seqlen_k=N, cu_seqlens_k=ck,
                             causal=False, softmax_scale=self.scale, return_softmax_lse=True, fa_version=self.fa_ver)
            return o.to(self.acc), lse.transpose(0, 1).to(self.acc)
        qf = q.to(self.acc).view(n, self.Hkv, self.G, self.D)
        s = torch.einsum("nkgd,Nkd->nkgN", qf, k.to(self.acc)) * self.scale
        lse = torch.logsumexp(s, -1)
        o = torch.einsum("nkgN,Nkd->nkgd", torch.softmax(s, -1), v.to(self.acc))
        return o.reshape(n, self.H, self.D), lse.reshape(n, self.H)

    def _own_attn(self, q, KB, VB, ri, qi, plen_t, R, Lq, S):
        """Causal attention over each request's own tokens.

        Token t is new token qi[t] of request ri[t] and has position plen_t[t] in KB and VB [R, S, Hkv, D].
        """
        Qp = q.new_zeros((R, Lq, self.H, self.D), dtype=self.acc)
        Qp[ri, qi] = q.to(self.acc)
        Qp = Qp.view(R, Lq, self.Hkv, self.G, self.D)
        K = KB[:, :S].to(self.acc)
        V = VB[:, :S].to(self.acc)
        s = torch.einsum("rqkgd,rskd->rkgqs", Qp, K) * self.scale            # [R, Hkv, G, Lq, S]
        lim = q.new_full((R, Lq), -1, dtype=torch.long)
        lim[ri, qi] = plen_t
        ar = torch.arange(S, device=q.device)
        ok = ar.view(1, 1, S) <= lim.view(R, Lq, 1)                          # [R, Lq, S]
        # padding queries: one dummy key (discarded)
        ok[..., 0] |= lim < 0
        s = s.masked_fill(~ok.view(R, 1, 1, Lq, S), float("-inf"))
        lse = torch.logsumexp(s, -1)                                        # [R, Hkv, G, Lq]
        o = torch.einsum("rkgqs,rskd->rqkgd", torch.softmax(s, -1), V)       # [R, Lq, Hkv, G, D]
        o = o.reshape(R, Lq, self.H, self.D)[ri, qi]                         # [T, H, D]
        lse = lse.permute(0, 3, 1, 2).reshape(R, Lq, self.H)[ri, qi]         # [T, H]
        return o, lse

    # ---- one batched forward of new suffix tokens
    @torch.inference_mode()
    def _forward(self, reqs, KB, VB, n_logit_last=1):
        """One batched forward over the new tokens of all requests -> logits of the last n_logit_last of each.

        A request has new (token ids), plen (own tokens already cached), slot (row in KB, VB), pos0 (position of its
        first own token) and segs (the shared segments it attends to). Requests that share a segment must be adjacent.
        """
        dev = self.dev
        ids, pos, ri, qi, pl, last = [], [], [], [], [], []
        seg_rng = {}
        t = 0
        Lq = 0
        for r in reqs:
            n = len(r["new"])
            ids += r["new"]
            pos += [r["pos0"] + r["plen"] + i for i in range(n)]
            ri += [r["slot"]] * n
            qi += list(range(n))
            pl += [r["plen"] + i for i in range(n)]
            last += list(range(t + max(0, n - n_logit_last), t + n))
            for key, sg in r["segs"]:
                a = seg_rng.get(key)
                if a is None:
                    seg_rng[key] = [t, t + n, sg]
                else:
                    assert a[1] == t, f"requests of segment {key} not contiguous"
                    a[1] = t + n
            t += n
            Lq = max(Lq, n)
        T = t
        if T == 0:
            return torch.zeros((0, self.cfg.vocab_size), device=dev, dtype=self.acc)
        R = KB[0].shape[0]
        S = max(r["plen"] + len(r["new"]) for r in reqs)
        segs = list(seg_rng.values())
        cu = []
        for a, b, sg in segs:
            cu += [0, b - a, 0, int(sg["k"][0].shape[0])]
        # one host-to-device copy per forward
        meta = torch.tensor(ids + pos + ri + qi + pl + last + cu, dtype=torch.long)
        if dev.type == "cuda":
            meta = meta.pin_memory().to(dev, non_blocking=True)
        o_ = [0]
        for L_ in (T, T, T, T, T, len(last), len(cu)):
            o_.append(o_[-1] + L_)
        ids_t, pos_t, ri_t, qi_t, pl_t, last_t, cu_t = [meta[o_[i]:o_[i + 1]] for i in range(7)]
        cu_t = cu_t.to(torch.int32)
        segs = [(a, b, sg, cu_t[4 * j:4 * j + 2], cu_t[4 * j + 2:4 * j + 4]) for j, (a, b, sg) in enumerate(segs)]
        x = self.lm.embed_tokens(ids_t)                                    # [T, hidden]
        cos, sin = self.lm.rotary_emb(x, pos_t.view(1, 1, T).expand(3, 1, T))
        cos = cos[0].unsqueeze(1)                                          # [T, 1, D]
        sin = sin[0].unsqueeze(1)
        H, Hkv, D = self.H, self.Hkv, self.D
        for li, layer in enumerate(self.layers):
            at = layer.self_attn
            h = layer.input_layernorm(x)
            q = at.q_norm(at.q_proj(h).view(T, H, D))
            k = at.k_norm(at.k_proj(h).view(T, Hkv, D))
            v = at.v_proj(h).view(T, Hkv, D)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)
            KB[li][ri_t, pl_t] = k
            VB[li][ri_t, pl_t] = v
            o, lse = self._own_attn(q, KB[li], VB[li], ri_t, qi_t, pl_t, R, Lq, S)
            for a, b, sg, cq, ck in segs:
                o2, l2 = self._seg_attn(q[a:b], sg["k"][li], sg["v"][li], cq, ck)
                o[a:b], lse[a:b] = merge_lse(o[a:b], lse[a:b], o2, l2)
            x = x + at.o_proj(o.to(x.dtype).reshape(T, H * D))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        hl = self.lm.norm(x[last_t])
        logits = self.model.lm_head(hl).to(self.acc)
        self.n_fwd += 1
        self.n_tok += T
        return logits

    def _mm(self, ids, vid, img):
        """Token types, which transformers 5 requires and 4.57 does not accept."""
        return {"mm_token_type_ids": (ids == vid).int() * 2 + (ids == img).int()} if self._mm_types else {}

    def _alloc(self, R, S):
        L = len(self.layers)
        mk = lambda: [torch.zeros((R, S, self.Hkv, self.D), dtype=self.dtype, device=self.dev) for _ in range(L)]
        return mk(), mk()

    def _topk(self, logits):
        """(top-k ids, log-probabilities, argmax) as lists."""
        lp = torch.log_softmax(logits, -1)
        v, i = torch.topk(lp, self.topk, -1)
        g = torch.argmax(logits, -1)
        return i.tolist(), v.tolist(), g.tolist()

    # ---- group prefill
    @torch.inference_mode()
    def prefill(self, gid, maps, pixel_values_videos, video_grid_thw):
        """Encode the longest common prefix of the prompts once, then the rest of each prompt on top of it.

        maps is {key: prompt ids + answer-prefix ids}. The distributions at the last n_open + 1 positions are kept:
        they give the probability of the answer prefix and the root node of the tree.
        """
        t0 = time.time()
        n_open = self.n_open
        names = list(maps)
        A = [list(maps[m]) for m in names]
        lcp = len(A[0])
        for a in A[1:]:
            j = 0
            while j < min(lcp, len(a)) and a[j] == A[0][j]:
                j += 1
            lcp = j
        nc = min(lcp, min(len(a) for a in A) - (n_open + 1))
        vid = self.model.config.video_token_id
        img = self.model.config.image_token_id
        for a in A:
            last_v = max([j for j, x in enumerate(a) if x in (vid, img)] + [-1])
            if last_v >= nc:
                raise RuntimeError(f"common prefix {nc} does not cover the video (last video token at {last_v})")
        ids = torch.tensor([A[0][:nc]], device=self.dev)
        mm = self._mm(ids, vid, img)
        out = self.model.model(input_ids=ids, pixel_values_videos=pixel_values_videos.to(self.dev),
                               video_grid_thw=video_grid_thw.to(self.dev), use_cache=True, **mm)
        pkv = out.past_key_values
        pos, _ = self.model.model.get_rope_index(ids, video_grid_thw=video_grid_thw.to(self.dev), **mm)
        p_last = int(pos[:, 0, -1].max())
        assert int(pos[0, 0, -1]) == int(pos[1, 0, -1]) == int(pos[2, 0,
                                                                   -1]), "common prefix does not end with a text token"
        ks, vs = [], []
        for li in range(len(self.layers)):
            lk, lv = self._cache_kv(pkv, li)
            ks.append(lk[0].transpose(0, 1).contiguous())                 # [N, Hkv, D]
            vs.append(lv[0].transpose(0, 1).contiguous())
        del out, pkv
        common = {"k": ks, "v": vs, "n": nc}
        # anchor tails through the suffix decoder, one forward
        tl = [a[nc:] for a in A]
        S = max(len(x) for x in tl)
        KB, VB = self._alloc(len(names), S)
        reqs = [dict(new=tl[i], plen=0, slot=i, pos0=p_last + 1, segs=[(("c", gid), common)])
                for i in range(len(names))]
        logits = self._forward(reqs, KB, VB, n_logit_last=n_open + 1)
        ti, tv, tg = self._topk(logits)
        g = {"common": common, "maps": {}}
        for i, m in enumerate(names):
            n = len(tl[i])
            tail = {"k": [kb[i, :n].contiguous() for kb in KB], "v": [vb[i, :n].contiguous() for vb in VB], "n": n}
            rows = list(range(i * (n_open + 1), (i + 1) * (n_open + 1)))
            g["maps"][m] = dict(anchor=A[i], p_last=p_last + n, tail=tail,
                                last=[({a: b for a, b in zip(ti[r], tv[r])}, tg[r]) for r in rows])
        del KB, VB
        self.groups[gid] = g
        self.n_prefill += 1
        self.t_prefill += time.time() - t0
        return g

    @staticmethod
    def _cache_kv(pkv, li):
        if hasattr(pkv, "layers"):
            return pkv.layers[li].keys, pkv.layers[li].values
        return pkv.key_cache[li], pkv.value_cache[li]

    def release(self, gid):
        self.groups.pop(gid, None)

    # ---- node requests
    @torch.inference_mode()
    def run_nodes(self, reqs):
        """Score (gid, key, node, k) requests -> (prompt ids, cached, token ids, [{token: logprob}]) per request."""
        order = sorted(range(len(reqs)), key=lambda i: (str(reqs[i][0]), str(reqs[i][1])))
        res = [None] * len(reqs)
        chunk, ntok = [], 0
        chunks = []
        for i in order:   # chunks: contiguous in the sorted order, bounded by tokens and requests
            n = len(reqs[i][2]) + reqs[i][3]
            if chunk and (len(chunk) >= self.max_reqs_fwd or ntok + n > self.max_tokens_fwd):
                chunks.append(chunk)
                chunk, ntok = [], 0
            chunk.append(i)
            ntok += n
        if chunk:
            chunks.append(chunk)
        for ch in chunks:
            self._run_chunk([reqs[i] for i in ch], ch, res)
        self.n_req += len(reqs)
        return res

    def _run_chunk(self, rq, idx, res):
        st = []
        for slot, (gid, m, node, k) in enumerate(rq):
            gm = self.groups[gid]["maps"][m]
            st.append(dict(gid=gid, m=m, node=tuple(node), k=int(k), toks=[], lps=[], alive=True, plen=0, slot=slot,
                           pos0=gm["p_last"] + 1, segs=[(("c", gid), self.groups[gid]["common"]),
                                                        (("t", gid, m), gm["tail"])], new=list(node),
                           anchor=gm["anchor"]))
        S = max(len(s["node"]) + s["k"] for s in st)
        KB = VB = None
        for step in range(max(s["k"] for s in st)):
            act = [s for s in st if s["alive"]]
            if not act:
                break
            comp = [s for s in act if s["new"]]
            dist = {}
            if comp:
                if KB is None:
                    KB, VB = self._alloc(len(st), S)
                logits = self._forward(comp, KB, VB, 1)
                ti, tv, tg = self._topk(logits)
                for j, s in enumerate(comp):
                    dist[s["slot"]] = ({a: b for a, b in zip(ti[j], tv[j])}, tg[j])
            for s in act:
                if s["slot"] in dist:
                    d, g = dist[s["slot"]]
                    s["plen"] += len(s["new"])
                else:   # node () at step 0: the anchor's own last distribution
                    d, g = self.groups[s["gid"]]["maps"][s["m"]]["last"][-1]
                s["lps"].append(d)
                s["toks"].append(g)
                if g in self.eos or len(s["toks"]) >= s["k"]:
                    s["alive"] = False
                    s["new"] = []
                else:
                    s["new"] = [g]
        for s, i in zip(st, idx):
            res[i] = (s["anchor"] + list(s["node"]), len(s["anchor"]), s["toks"], s["lps"])

    # ---- engine entry used by tree.TreeOracle through batching.BatchCoord
    def generate(self, reqs, sampling_params=None, use_tqdm=False):
        """Engine entry point, called through batching.BatchCoord; returns one Out per request.

        Request kinds: "prefill" (gid, maps, pixel_values_videos, video_grid_thw), "node" (gid, map, node, k: the
        distribution at the node and along k - 1 greedy tokens) and "open" (gid, map: the distributions along the
        answer prefix).
        """
        self.n_calls += 1
        outs = [None] * len(reqs)
        for i, r in enumerate(reqs):
            if r["kind"] == "prefill":
                self.prefill(r["gid"], r["maps"], r["pixel_values_videos"], r["video_grid_thw"])
                outs[i] = Out([], 0, [], [])
        nodes = [(i, r) for i, r in enumerate(reqs) if r["kind"] == "node"]
        if nodes:
            t0 = time.time()
            rr = self.run_nodes([(r["gid"], r["map"], tuple(r["node"]), int(r["k"])) for _, r in nodes])
            self.t_fwd += time.time() - t0
            for (i, _), (pid, cached, toks, lps) in zip(nodes, rr):
                outs[i] = Out(pid, cached, toks, lps)
        for i, r in enumerate(reqs):
            if r["kind"] == "open":
                gm = self.groups[r["gid"]]["maps"][r["map"]]
                # distributions before each answer-prefix token (teacher forced)
                L = gm["last"][:-1]
                toks, lps = [], []
                ans = gm["anchor"][-len(L):]
                for j, (d, g) in enumerate(L):
                    lps.append(d)
                    toks.append(g)
                    # a greedy decoder leaves the answer prefix here: later steps are not used
                    if g != ans[j] or g in self.eos:
                        break
                outs[i] = Out(gm["anchor"][:-len(L)], len(gm["anchor"]) - len(L), toks, lps)
        return outs

    # ---- check against the plain HF forward
    @torch.inference_mode()
    def self_check(self, gid, key, nodes, pixel_values_videos, video_grid_thw, tol=0.25):
        """Compare nodes with the plain forward of prompt + node -> (worst logprob difference, disagreements)."""
        A = self.groups[gid]["maps"][key]["anchor"]
        got = self.run_nodes([(gid, key, tuple(n), 1) for n in nodes])
        vid = self.model.config.video_token_id
        worst, bad = 0.0, []
        for n, (_, _, toks, lps) in zip(nodes, got):
            ids = torch.tensor([A + list(n)], device=self.dev)
            mm = self._mm(ids, vid, self.model.config.image_token_id)
            lo = self.model(input_ids=ids, pixel_values_videos=pixel_values_videos.to(self.dev),
                            video_grid_thw=video_grid_thw.to(self.dev), logits_to_keep=1, **mm).logits[0,
                                                                                                       -1].to(self.acc)
            ref = torch.log_softmax(lo, -1)
            r1 = int(torch.argmax(lo))
            diff = abs(lps[0].get(r1, -99.0) - float(ref[r1]))
            worst = max(worst, diff)
            if toks[0] != r1 or diff > tol:
                bad.append(dict(node=list(n), argmax_tree=toks[0], argmax_hf=r1, diff=diff))
        return worst, bad

    def stats(self):
        return dict(engine=VER, attn=self.attn, fa_version=self.fa_ver, calls=self.n_calls, prefills=self.n_prefill,
                    t_prefill=round(self.t_prefill, 2), forwards=self.n_fwd, tokens=self.n_tok,
                    node_requests=self.n_req, t_nodes=round(self.t_fwd, 2), t_load=round(self.t_load, 1))

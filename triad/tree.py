"""Tree reader, scheduling: run exact_map for many maps in lock step on a shared prefix (standard library only).

Maps that share a video form a group, and the engine encodes the group's common prefix once. Every exact_map runs in
its own thread; when all are waiting, one engine call scores one depth of every tree (see
tree_engine.TreeEngine.generate).
"""
import threading as _threading
import traceback as _traceback

VER = "triad tree 1.0"


class TreeOracle:
    """Oracle for exact_map on a tree engine; same interface as VLLMOracle."""

    def __init__(self, coord, gid, key, anchor_ids):
        self.coord, self.gid, self.key = coord, gid, key
        self.anchor_ids = list(anchor_ids)
        self.cache = {}
        self.n_req = 0
        self.tok_prompt = self.tok_cached = self.tok_gen = 0

    def run(self, nodes, k):
        nodes = [tuple(n) for n in nodes]
        outs = self.coord.submit(lambda: [dict(kind="node", gid=self.gid, map=self.key, node=n, k=int(k))
                                          for n in nodes], int(k))
        self.n_req += len(nodes)
        for n, o in zip(nodes, outs):
            g = o.outputs[0]
            pid = list(o.prompt_token_ids)
            if pid != self.anchor_ids + list(n):
                raise ValueError(f"engine prompt ids of node {n} != anchor + node (len {len(pid)} vs "
                                 f"{len(self.anchor_ids) + len(n)})")
            self.tok_prompt += len(pid)
            self.tok_cached += int(o.num_cached_tokens or 0)
            self.tok_gen += len(g.token_ids)
            toks, lps = g.token_ids, g.logprobs
            cur = n
            for j in range(len(lps)):
                self.cache[cur] = ({int(t): float(v) for t, v in lps[j].items()}, None)
                if j < len(toks):
                    cur = cur + (int(toks[j]),)


def spawn(coord, fn, name=None):
    """Start fn in a worker thread that the batch scheduler counts from now on."""
    coord.started()

    def body():
        try:
            fn()
        finally:
            coord.finished()

    t = _threading.Thread(target=body, daemon=True, name=name)
    t.start()
    return t


class Group:
    """The maps of one group. tasks is a list of (key, function).

    done is called once with {key: ("ok", value) | ("error", exception, traceback)}.
    """

    def __init__(self, coord, tasks, done):
        self.coord, self.tasks, self.done = coord, list(tasks), done
        self.res = {}
        self.lock = _threading.Lock()

    def _put(self, key, r):
        with self.lock:
            self.res[key] = r
            full = len(self.res) == len(self.tasks)
        if full:
            self.done(dict(self.res))

    def _run(self, key, fn):
        try:
            self._put(key, ("ok", fn()))
        except BaseException as e:   # recorded for this map only
            self._put(key, ("error", e, _traceback.format_exc(limit=6)))

    def start(self):
        if not self.tasks:
            self.done({})
            return
        for key, fn in self.tasks:
            spawn(self.coord, (lambda key=key, fn=fn: self._run(key, fn)), name=f"map-{key}")


def run_groups(items, V, coord, start_group, emit, stop=None):
    """Keep up to V groups in flight; returns the number of groups started.

    start_group(item, done) and emit(item, result) run on the main thread, and each group must call done exactly once.
    stop() is checked before each new group; groups in flight still finish.
    """
    it = iter(items)
    lock = _threading.Lock()
    finished = []
    st = {"inflight": 0}

    def mk_done(x):
        fired = []

        def done(res):
            with lock:
                if fired:
                    return
                fired.append(1)
                finished.append((x, res))

        return done

    def drain():
        with lock:
            d = list(finished)
            finished.clear()
        for x, res in d:
            st["inflight"] -= 1
            emit(x, res)

    exhausted = stopped = False
    n = 0
    while True:
        while st["inflight"] < V and not exhausted and not stopped:
            if stop is not None and stop():
                stopped = True
                break
            try:
                x = next(it)
            except StopIteration:
                exhausted = True
                break
            st["inflight"] += 1
            n += 1
            try:
                start_group(x, mk_done(x))
            except BaseException as e:   # the group could not start: it is finished with this error
                mk_done(x)(("start_error", e, _traceback.format_exc(limit=6)))
        served = coord.step()
        drain()
        if served == 0 and coord.alive == 0:
            if st["inflight"] > 0:
                raise RuntimeError(f"run_groups: {st['inflight']} group(s) in flight but no live worker (a group "
                                   "never called done)")
            if exhausted or stopped:
                return n


def open_prob(out, prefix_ids):
    """P(answer prefix | prompt), or None if a prefix token is outside the top-k along the greedy path."""
    import math
    g = out.outputs[0]
    lp, cur_ok = 0.0, True
    for j, want in enumerate(prefix_ids):
        d = g.logprobs[j] if j < len(g.logprobs) else {}
        v = d.get(want) if cur_ok else None
        if v is None:
            return None
        lp += float(getattr(v, "logprob", v))
        cur_ok = j < len(g.token_ids) and int(g.token_ids[j]) == want
    return float(math.exp(lp))


def read_group(coord, engine, gid, anchors, duration, cfg, exact_map, grammar, prefix_ids, pixel_values_videos=None,
               video_grid_thw=None, durations=None, on_done=None, prefill=True):
    """Prefill one group and start its maps; returns the running Group.

    anchors maps each key to prompt ids + answer-prefix ids. The video length is duration, or durations[key].
    """
    if prefill:
        engine.generate([dict(kind="prefill", gid=gid, maps=anchors, pixel_values_videos=pixel_values_videos,
                              video_grid_thw=video_grid_thw)])
    tasks = []
    for key, anchor in anchors.items():
        orc = TreeOracle(coord, gid, key, anchor)
        dur = float((durations or {}).get(key, duration))

        def run(key=key, orc=orc, dur=dur):
            mp = exact_map(orc, grammar, dur, cfg)
            oo = coord.submit(lambda: [dict(kind="open", gid=gid, map=key)], len(prefix_ids))[0]
            mp.update(anchor_len=len(orc.anchor_ids), n_requests=orc.n_req,
                      tok_map=[orc.tok_prompt, orc.tok_cached, orc.tok_gen],
                      argmax=(mp["entries"][0] if mp["entries"] else None), p_open=open_prob(oo, prefix_ids))
            return mp

        tasks.append((key, run))
    grp = Group(coord, tasks, on_done or (lambda res: None))
    grp.start()
    return grp

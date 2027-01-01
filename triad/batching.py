"""Serve the engine calls of many queries with one llm.generate.

Each query runs exact_map in its own thread. The requests and the maps are those of the sequential reader.
"""
import threading as _threading
import traceback as _traceback

from .oracles import VLLMOracle

class BatchCoord:
    """Collects the engine calls of all live workers and runs them together.

    A worker that needs the engine calls submit() and waits. Once every live worker is waiting, step() on the main
    thread builds all pending requests, runs one llm.generate, and hands each worker its own slice of the outputs.
    The llm and the tokenizer are only touched by the main thread.
    """

    def __init__(self, llm):
        self.llm = llm
        self.cv = _threading.Condition()
        self.pending = []
        self.running = 0      # live workers that are computing (not waiting for an engine call)
        self.alive = 0        # live workers
        self.n_calls = 0
        self.n_reqs = 0
        self.n_subs = 0
        self.max_subs = 0
        self.max_reqs = 0

    # ---- worker side
    def submit(self, build, sp):
        """Run the requests returned by build() and return their outputs in order; blocks the calling worker.

        build is called on the main thread. sp is one SamplingParams for all requests, or a list with one per request.
        """
        slot = {"build": build, "sp": sp, "done": False}
        with self.cv:
            self.pending.append(slot)
            self.running -= 1
            self.cv.notify_all()
            while not slot["done"]:
                self.cv.wait()
        if "err" in slot:
            raise slot["err"]
        return slot["outs"]

    def finished(self):
        with self.cv:
            self.alive -= 1
            self.running -= 1
            self.cv.notify_all()

    # ---- main side
    def started(self):
        with self.cv:
            self.alive += 1
            self.running += 1

    def step(self):
        """Serve every pending submission with one engine call. Returns the number served (0 = nothing pending)."""
        with self.cv:
            while self.running > 0:
                self.cv.wait()
            batch, self.pending = self.pending, []
        if not batch:
            return 0
        reqs, sps, parts = [], [], []
        for s in batch:
            try:
                r = list(s["build"]())
                sp = s["sp"] if isinstance(s["sp"], (list, tuple)) else [s["sp"]] * len(r)
                if len(sp) != len(r):
                    raise ValueError("sampling params %d != requests %d" % (len(sp), len(r)))
                parts.append((s, len(reqs), len(r)))
                reqs += r
                sps += list(sp)
            except Exception as e:   # this submission only
                s["err"] = e
        outs, gerr = [], None
        if reqs:
            try:
                outs = self.llm.generate(reqs, sampling_params=sps, use_tqdm=False)
                if len(outs) != len(reqs):
                    raise RuntimeError("engine returned %d outputs for %d requests" % (len(outs), len(reqs)))
            except Exception as e:   # the whole call failed: every submission in it gets the error
                gerr = e
        with self.cv:
            for s, a, n in parts:
                if gerr is not None:
                    s["err"] = gerr
                else:
                    s["outs"] = list(outs[a:a + n])
            for s in batch:
                s["done"] = True
                self.running += 1
            self.cv.notify_all()
        self.n_calls += 1
        self.n_reqs += len(reqs)
        self.n_subs += len(batch)
        self.max_subs = max(self.max_subs, len(batch))
        self.max_reqs = max(self.max_reqs, len(reqs))
        return len(batch)

    def stats(self):
        return dict(engine_calls=self.n_calls, requests=self.n_reqs, submissions=self.n_subs,
                    max_submissions_per_call=self.max_subs, max_requests_per_call=self.max_reqs)


class BatchedOracle(VLLMOracle):
    """VLLMOracle whose engine calls go through a BatchCoord."""

    def __init__(self, coord, *args, **kw):
        super().__init__(None, *args, **kw)
        self.coord = coord

    def _gen(self, nodes, k):
        return self.coord.submit(lambda: [self._req(n) for n in nodes], self._params(k))


def run_batched(items, B, coord, process, emit, stop=None):
    """Keep up to B queries in flight; returns the number of queries started.

    process(item) runs in a worker thread. emit(ok, item, result or exception, traceback) runs on the main thread in
    completion order. stop() is checked before each new item; queries in flight still finish.
    """
    it = iter(items)
    lock = _threading.Lock()
    results = []

    def worker(x):
        try:
            out = (True, x, process(x), None)
        except BaseException as e:   # recorded for the main thread; this query only
            out = (False, x, e, _traceback.format_exc(limit=6))
        with lock:
            results.append(out)
        coord.finished()

    def drain():
        with lock:
            done = list(results)
            results.clear()
        for d in done:
            emit(*d)

    exhausted = stopped = False
    n = 0
    while True:
        while coord.alive < B and not exhausted and not stopped:
            if stop is not None and stop():
                stopped = True
                break
            try:
                x = next(it)
            except StopIteration:
                exhausted = True
                break
            coord.started()
            _threading.Thread(target=worker, args=(x,), daemon=True).start()
            n += 1
        served = coord.step()
        drain()
        if served == 0 and coord.alive == 0 and (exhausted or stopped):
            drain()
            return n

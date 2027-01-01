"""Interval map p(S, E) of a grounding model, read from its answer-token probabilities without sampling.

exact_map walks the tree of answer tokens: first the starts S, then the ends E of the most probable starts. Unlikely
branches are pruned and their mass is recorded, so that entries + approx + pruned = 1. An oracle supplies the
next-token distributions: run(nodes, k) fills cache[node] = ({token id: logprob}, mass outside the top-k or None).
"""
import math
import time

VER = "triad 1.0"


class Acct:
    def __init__(self):
        self.pruned = {}
        self.approx = 0.0

    def add(self, c, m):
        if m != 0.0:
            self.pruned[c] = self.pruned.get(c, 0.0) + m


def _dist(oracle, node):
    lp, tail = oracle.cache[node]
    P = {t: math.exp(v) for t, v in lp.items()}
    if tail is None:
        tail = max(0.0, 1.0 - sum(P.values()))
    return P, tail


def _need(oracle, nodes, k, stats):
    miss = [n for n in dict.fromkeys(nodes) if n not in oracle.cache]
    if miss:
        t0 = time.time()
        oracle.run(miss, k)
        stats["requests"] += len(miss)
        stats["rounds"] += 1
        stats["t_oracle"] += time.time() - t0
    for n in nodes:
        assert n in oracle.cache, f"oracle did not return node {n}"


def reachable(ns, st, lo, hi, max_dec):
    """Can the prefix ns still become a number v with lo < v <= hi?

    st is -1 inside the integer part and k >= 0 after k decimals.
    """
    q = 10.0 ** (-max_dec) if max_dec > 0 else 1.0
    if st >= 0:
        v = float(ns)
        up = v + (10.0 ** (-st) - q) if (st < max_dec) else v
        return up > lo and v <= hi
    x = int(ns)
    L = 0
    while True:
        a_ = x * 10 ** L
        if a_ > hi:
            return False
        b_ = (x + 1) * 10 ** L - q if max_dec > 0 else (x + 1) * 10 ** L - 1
        if min(float(b_), hi) > lo:
            return True
        if x == 0:
            return False
        L += 1


def bin1(ns):
    """0.1-s bin of a number string: "12.43" -> "12.4", "12" -> "12.0"."""
    i, _, f = ns.partition(".")
    return i + "." + (f[:1] or "0")


def enum_numbers(oracle, g, bases, term, hi, cfg, acct, stats, k_num=1, k_term=None):
    """Enumerate the numbers v with lo < v <= hi that follow each base and end with the token chain term.

    All bases are walked breadth first in lock step. With bin_from = 2, decimals after the first are not branched: the
    most probable digit (the representative) carries the mass of its siblings and its continuation stands in for
    theirs. With end_rep1, the first decimal of an end works the same way, but each sibling keeps its own mass.
    Returns leaves {(tag, number): [mass, node, exact part]}, approx {(tag, number): mass}, and the deferred start
    bins.
    """
    eps, md, grid = cfg["eps"], int(cfg["max_dec"]), cfg["grid"]
    # eps_cond (ends only): also prune by the probability given the start
    ec = float(cfg.get("eps_cond") or 0.0) if cfg.get("level") == 2 else 0.0
    bmass = {b[3]: b[1] for b in bases}

    def thr(tag):
        return max(eps, ec * bmass.get(tag, 0.0)) if ec > 0 else eps

    bf = int(cfg.get("bin_from", 0) or 0)
    lazy1 = bool(cfg.get("end_rep1")) and bf >= 2 and cfg.get("level") == 2
    ta = bool(cfg.get("term_any")) and cfg.get("level") == 2   # free end: any non-number token ends E
    k_term = k_term or len(term)
    leaves, approx = {}, {}
    # frontier: (node, mass, number string, state, lo, tag, is_base, exact fraction of the mass, siblings)
    #   state      -1 in the integer part, k >= 0 after k decimals
    #   siblings   None, or (char position, [(digit, share)], share of the representative)
    # bases may carry two more fields, number string and state, to start inside a number (deferred start bins)
    frontier = [(b[0], b[1], (b[5] if len(b) > 5 else ""), (b[6] if len(b) > 6 else -1), b[2], b[3], len(b) <= 5,
                 (b[4] if len(b) > 4 else 1.0), None) for b in bases]
    pending_chain = []   # (node incl term[:j], mass, value string, j, tag, fx, sib, lo)
    # Starts: the 0.1-s bins "S.d" are not requested here. Their mass is known from the node "S.", and exact_map then
    # requests only the most probable ones.
    defer = bool(cfg.get("defer_dec1")) and bf >= 2 and cfg.get("level") == 1
    deferred = []

    def bin_approx(tag, ns, lo, cm):
        if float(ns) + 1.0 > lo and float(ns) <= hi:
            approx[(tag, ns)] = approx.get((tag, ns), 0.0) + cm
            acct.approx += cm
        else:
            acct.add("order", cm)

    def emit(tag, ns, Lm, node, fx, sib, lo):
        def add(key, mass, ex, nd):
            if key in leaves:
                leaves[key][0] += mass
                leaves[key][2] += ex
            else:
                leaves[key] = [mass, nd, ex]

        if sib is None:
            add((tag, ns), Lm, Lm * fx, node)
            return
        pos, shares, rsh = sib
        add((tag, ns), Lm * rsh, Lm * fx, node)
        for dch, sh in shares:
            ns2 = ns[:pos] + dch + ns[pos + 1:]
            v2 = float(ns2)
            if v2 <= lo:
                acct.add("order", Lm * sh)
            elif v2 > hi:
                acct.add("range", Lm * sh)
            else:
                add((tag, ns2), Lm * sh, 0.0, None)

    while frontier or pending_chain:
        _need(oracle, [f[0] for f in frontier], k_num, stats)
        _need(oracle, [c[0] for c in pending_chain], k_term, stats)
        nxt, nchain = [], []
        for node, m, ns, st, lo, tag, is_base, fx, sib in frontier:
            P, tail = _dist(oracle, node)
            acct.add("tail", m * tail)
            mode = "R" if (bf >= 2 and st >= bf - 1 and st < md) else ("L" if (lazy1 and st == 0 and sib is None)
                                                                       else None)
            group = []   # (cm, token, nns, nst) of the digit children carried by one representative
            for t, p in P.items():
                cm = m * p
                if t in g.D2I:
                    d = g.D2I[t]
                    if st >= 0 and st >= md:
                        acct.add("fmt", cm)  # more decimals than max_dec
                        continue
                    if st == -1 and ns == "0":
                        acct.add("fmt", cm)  # leading zero
                        continue
                    nns = ns + str(d)
                    nst = -1 if st == -1 else st + 1
                    if float(nns) > hi:
                        acct.add("range", cm)
                        continue
                    if defer and st == 0:
                        if cm < thr(tag):
                            acct.add("eps", cm)
                        else:
                            deferred.append((node + (t,), cm, nns))
                        continue
                    if mode is not None:
                        if not reachable(nns, nst, lo, hi, md):
                            acct.add("order", cm)
                            continue
                        group.append((cm, t, nns, nst))
                        continue
                    if cm < thr(tag):
                        acct.add("eps", cm)
                        continue
                    if not reachable(nns, nst, lo, hi, md):
                        acct.add("order", cm)  # every completion <= lo: E <= S
                        continue
                    # 2-s grid: an integer node that cannot take another digit (10 v > hi) and is odd is not requested
                    if grid == 2 and nst == -1 and float(nns) * 10 > hi and int(nns) % 2 == 1:
                        if float(nns) > lo:
                            approx[(tag, nns)] = approx.get((tag, nns), 0.0) + cm
                            acct.approx += cm
                        else:
                            acct.add("order", cm)
                        continue
                    nxt.append((node + (t,), cm, nns, nst, lo, tag, False, fx, sib))
                # free end: a "." after >= 1 decimal ends E (terminator branch below)
                elif t == g.DOT and not (ta and st >= 1):
                    # 2-s mode: decimal branch binned to the integer value
                    if st == -1 and ns != "" and grid == 2 and md > 0:
                        bin_approx(tag, ns, lo, cm)
                        continue
                    if st != -1 or ns == "" or md == 0:
                        acct.add("fmt", cm)
                        continue
                    if cm < thr(tag):
                        acct.add("eps", cm)
                        continue
                    if not reachable(ns + ".", 0, lo, hi, md):
                        acct.add("order", cm)
                        continue
                    nxt.append((node + (t,), cm, ns + ".", 0, lo, tag, False, fx, sib))
                elif t == term[0] or ta:   # free end: every other token is a terminator
                    if ns == "" or st == 0:
                        acct.add("fmt", cm)
                        continue
                    v = float(ns)
                    if v <= lo:
                        acct.add("order", cm)
                        continue
                    if len(term) == 1:
                        emit(tag, ns, cm, node + (t,), fx, sib, lo)
                    else:
                        if cm < thr(tag):
                            acct.add("eps", cm)
                            continue
                        nchain.append((node + (t,), cm, ns, 1, tag, fx, sib, lo))
                elif g.NONE is not None and t == g.NONE and is_base and cfg.get("level") == 1:
                    acct.add("none", cm)
                else:
                    acct.add("fmt", cm)
            if group:
                B = sum(x[0] for x in group)
                if B < thr(tag):
                    acct.add("eps", B)
                else:
                    cm_r, t_r, nns_r, nst_r = max(group, key=lambda x: x[0])
                    nsib = sib
                    if mode == "L":
                        nsib = (len(ns), [(x[2][-1], x[0] / B) for x in group if x[1] != t_r], cm_r / B)
                    nxt.append((node + (t_r,), B, nns_r, nst_r, lo, tag, False, fx * (cm_r / B), nsib))
        for node, m, ns, j, tag, fx, sib, lo in pending_chain:
            P, tail = _dist(oracle, node)
            acct.add("tail", m * tail)
            for t, p in P.items():
                cm = m * p
                if t != term[j]:
                    acct.add("fmt", cm)
                    continue
                if j + 1 == len(term):
                    emit(tag, ns, cm, node + (t,), fx, sib, lo)
                else:
                    nchain.append((node + (t,), cm, ns, j + 1, tag, fx, sib, lo))
        frontier, pending_chain = nxt, nchain
    return leaves, approx, deferred


def exact_map(oracle, g, duration, cfg=None):
    """Read the interval map of one query. The returned entries are [s, e, p, p_exact], most probable first.

    p is the mass an entry carries; p_exact is the model probability of its own string (0 if it was not walked).
    cfg keys, with the defaults of the paper:
      eps 1e-6                       do not expand nodes with less mass
      cover 0.99, m_max 40           expand the top starts until this mass or this number is reached
      max_dec 2                      decimals per number
      bin_from 2, end_rep1 True      merge below the first decimal (see enum_numbers); 0 and False give the exact walk
      grid "auto", long_s 300        2-s grid for integer ends of videos longer than long_s
      slack_rel 0.05, slack_abs 1.0  numbers up to duration * 1.05 + 1 are allowed
      eps_cond 0                     also prune ends by their probability given the start
      term_any False                 free end: E stops at any token that cannot continue the number
      start_bins, start_strings      expand exactly these starts (reference runs)
    """
    c = dict(eps=1e-6, cover=0.99, m_max=40, max_dec=2, grid="auto", long_s=300.0, slack_rel=0.05, slack_abs=1.0,
             bin_from=2, end_rep1=True, start_bins=None, start_strings=None, bin_from_start=None, bin_from_end=None,
             eps_cond=0.0, term_any=False)
    c.update(cfg or {})
    if "decimals" in c:   # alias: True -> 2, False -> 0, int -> as is
        dv = c.pop("decimals")
        c["max_dec"] = (2 if dv else 0) if isinstance(dv, bool) else int(dv)
    if c["grid"] == "auto":
        c["grid"] = 2 if duration > c["long_s"] else 1
    stats = dict(requests=0, rounds=0, t_oracle=0.0)
    t0 = time.time()
    acct = Acct()
    hi = float(duration) * (1.0 + c["slack_rel"]) + c["slack_abs"]
    # anchor: the prefix itself (node ()), k=1
    _need(oracle, [()], 1, stats)
    entries, approx = [], []
    bfs = c["bin_from"] if c.get("bin_from_start") is None else c["bin_from_start"]
    bfe = c["bin_from"] if c.get("bin_from_end") is None else c["bin_from_end"]
    refsel = c.get("start_bins") is not None or c.get("start_strings") is not None
    c1 = dict(c, level=1, bin_from=bfs, defer_dec1=(int(bfs or 0) >= 2 and not refsel))
    s_leaves, s_approx, s_def = enum_numbers(oracle, g, [((), 1.0, -1.0, None)], [g.TO], hi, c1, acct, stats, k_num=3)
    # start candidates: whole-second starts, and 0.1-s bins with their prefix mass
    cands = [("leaf", L[0], ns, L[1], (L[2] / L[0] if L[0] > 0 else 0.0)) for (_, ns), L in s_leaves.items()]
    cands += [("bin", cm, nns, node, 1.0) for node, cm, nns in s_def]
    cands.sort(key=lambda x: -x[1])
    ps = [(x[1], x[2], x[3], x[4]) for x in cands]
    chosen, cum, sel = [], 0.0, []
    if c.get("start_strings") is not None:
        want = set(c["start_strings"])
        sel = [x for x in cands if x[2] in want]
    elif c.get("start_bins") is not None:
        want = set(c["start_bins"])
        sel = [x for x in cands if bin1(x[2]) in want and x[1] >= c["eps"]]
    else:
        for x in cands:
            if len(sel) >= c["m_max"] or cum >= c["cover"] or x[1] < c["eps"]:
                break
            sel.append(x)
            cum += x[1]
    if refsel:
        cum = sum(x[1] for x in sel)
    sel_ids = {id(x) for x in sel}
    for x in cands:
        if id(x) not in sel_ids:
            acct.add("unexpanded_s", x[1])
    chosen = [(x[1], x[2], x[3], x[4]) for x in sel if x[0] == "leaf"]
    selbins = [x for x in sel if x[0] == "bin"]
    n_bin_starts = len(selbins)
    if selbins:
        # Walk only the chosen bins. Each becomes one base for the ends: its most probable start string,
        # with the mass of the whole bin.
        cb = dict(c1, defer_dec1=False)
        b_leaves, b_approx, _ = enum_numbers(oracle, g, [(x[3], x[1], -1.0, x[2], 1.0, x[2], 1) for x in selbins],
                                             [g.TO], hi, cb, acct, stats, k_num=3)
        for (tag, ns), m in b_approx.items():
            approx.append([float(ns), None, m])   # 2-s grid only
        per = {}
        for (tag, ns), L in b_leaves.items():
            per.setdefault(tag, []).append((L[0], ns, L[1], L[2]))
        for tag, Ls in per.items():
            T = sum(z[0] for z in Ls)
            m_r, ns_r, node_r, ex_r = max(Ls, key=lambda z: z[0])
            chosen.append((T, ns_r, node_r, (ex_r / T) if T > 0 else 0.0))
    chosen.sort(key=lambda x: -x[0])
    # 2-s grid: these starts are not expanded, so they have no end
    for (_, ns), m in s_approx.items():
        approx.append([float(ns), None, m])
    c2 = dict(c, level=2, bin_from=bfe)
    # ends: after S " to", first the " " token for all chosen starts, then the numbers E
    sp_nodes = [x[2] for x in chosen]
    _need(oracle, sp_nodes, 3, stats)
    roots = []
    for m, ns, node, fx in chosen:
        P, tail = _dist(oracle, node)
        acct.add("tail", m * tail)
        for t, p in P.items():
            if t == g.SP:
                roots.append((m * p, ns, node + (t,), fx))
            else:
                acct.add("fmt", m * p)
    bases = []
    for mroot, ns, root, fx in roots:
        if mroot < c["eps"]:
            acct.add("eps", mroot)
            continue
        bases.append((root, mroot, float(ns), ns, fx))
    # with a free end any non-number token ends E; END[0] is only a placeholder
    eterm = [g.END[0]] if c.get("term_any") else list(g.END)
    e_leaves, e_approx, _ = enum_numbers(oracle, g, bases, eterm, hi, c2, acct, stats, k_num=4,
                                         k_term=(1 if c.get("term_any") else 3))
    for (ns, es), L in e_leaves.items():
        entries.append([float(ns), float(es), L[0], ns, es, L[2]])
    for (ns, es), me in e_approx.items():
        approx.append([float(ns), float(es), me])
    entries.sort(key=lambda x: -x[2])
    m_carried = sum(x[2] for x in entries)
    m_exact = sum(x[5] for x in entries)
    m_pruned = sum(acct.pruned.values())
    Z = m_carried
    H = -sum((x[2] / Z) * math.log(x[2] / Z) for x in entries if x[2] > 0) if Z > 0 else 0.0
    return dict(version=VER, duration=float(duration), hi=hi,
                cfg={k: v for k, v in c.items() if k not in ("start_bins", "start_strings")},
                entries=[[x[0], x[1], x[2], x[5]] for x in entries], entry_str=[[x[3], x[4]] for x in entries],
                approx=approx, mass_exact=m_exact, mass_rep=m_carried - m_exact, mass_entries=m_carried,
                mass_approx=acct.approx, mass_pruned=m_pruned, pruned=dict(acct.pruned),
                identity=m_carried + acct.approx + m_pruned, p_start=[[float(ns), m] for m, ns, _, _ in ps],
                n_start_expanded=len(chosen), n_start_bins=n_bin_starts, start_cover=cum,
                p_none=acct.pruned.get("none", 0.0), entropy=H, eff_intervals=math.exp(H), n_entries=len(entries),
                stats=dict(stats, t_total=time.time() - t0))

"""Answer grammar "<answer>S to E</answer>" as tokens: S " to" " " E "</answer>".

S and E are decimal numbers with one token per digit. The constructor checks this for the given tokenizer.
"""


class Grammar:
    def __init__(self, tok):
        enc = lambda s: tok.encode(s, add_special_tokens=False)
        self.tok = tok
        self.ANS = enc("<answer>")
        self.DIG = []
        for d in range(10):
            x = enc(str(d))
            assert len(x) == 1, f"digit {d} is not one token: {x}"
            self.DIG.append(x[0])
        self.D2I = {t: i for i, t in enumerate(self.DIG)}
        x = enc(".")
        assert len(x) == 1
        self.DOT = x[0]
        x = enc(" to ")
        assert len(x) == 2, x
        self.TO, self.SP = x
        assert enc(" to") == [self.TO] and enc(" ") == [self.SP]
        self.END = enc("</answer>")
        x = enc("none")
        self.NONE = x[0] if len(x) == 1 else None
        self.EOS = set()
        for t in ("<|im_end|>", "<|endoftext|>"):
            i = tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i != getattr(tok, "unk_token_id", None):
                self.EOS.add(i)
        if tok.eos_token_id is not None:
            self.EOS.add(int(tok.eos_token_id))
        bad = []
        for s, e in [("0", "1"), ("36", "60"), ("96", "150"), ("7.5", "12"), ("3", "4.5"), ("120.5", "755.0"),
                     ("9", "10"), ("110.06", "197.47")]:
            ids = enc(f"<answer>{s} to {e}</answer>")
            exp = self.ANS + self.num(s) + [self.TO, self.SP] + self.num(e) + self.END
            if ids != exp:
                bad.append((s, e, ids, exp))
        assert not bad, f"answer string does not tokenize compositionally: {bad[:2]}"

    def num(self, s):
        return [self.DOT if c == "." else self.DIG[int(c)] for c in s]

    def num_str(self, toks):
        return "".join("." if t == self.DOT else str(self.D2I[t]) for t in toks)

    def answer_tokens(self, s, e):   # tokens after "<answer>"
        return self.num(s) + [self.TO, self.SP] + self.num(e) + self.END

    def describe(self):
        return dict(ANS=self.ANS, DIG=self.DIG, DOT=self.DOT, TO=self.TO, SP=self.SP, END=self.END, NONE=self.NONE,
                    EOS=sorted(self.EOS))


def parse_answer(g, toks, max_dec=2):
    """Tokens after <answer> -> (S, E) as strings, or None unless they follow the grammar exactly."""
    import re
    END = list(g.END)
    if (len(toks) < len(END) or toks[-len(END):] != END):
        return None
    body = toks[:-len(END)]
    if g.TO not in body:
        return None
    i = body.index(g.TO)
    a, b = body[:i], body[i + 1:]
    if not b or b[0] != g.SP:
        return None
    b = b[1:]
    ok = lambda x: bool(x) and all(t in g.D2I or t == g.DOT for t in x)
    if not ok(a) or not ok(b):
        return None
    sa, sb = g.num_str(a), g.num_str(b)
    pat = re.compile(r"(0|[1-9][0-9]*)(\.[0-9]{1,%d})?$" % max(1, int(max_dec)))
    if not pat.match(sa) or not pat.match(sb):
        return None
    return sa, sb

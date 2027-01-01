"""Maps of models that answer in another format, e.g. "The event happens in 12.0 - 18.0 seconds".

The answer is <prefix> S <sep> E <end>. The prefix is part of the prompt and only the two numbers are enumerated.
The prefix is fixed by the user, or taken per query from the model's own greedy answer (greedy_anchor).
"""
import re

from .enumeration import exact_map

VER = "triad template 1.1"

TEST_NUMBERS = [("0", "1"), ("36", "60"), ("96", "150"), ("7.5", "12"), ("3", "4.5"), ("120.5", "755.0"), ("9", "10"),
                ("110.06", "197.47"), ("82.0", "150.0"), ("0.5", "2.0"), ("12.54", "17.83"), ("0.00", "2.50")]
FIXED_TAILS = ("", ".", "\n", "<|im_end|>")
# (not "."; after an integer E it is a decimal point)
FREE_TAILS = ("", "\n", " seconds.", "</answer>", "\n</answer>", "<|im_end|>")
SEPS = (" to ", " and ", " - ")


class GrammarError(AssertionError):
    pass


class TemplateGrammar:
    """Answer template for a tokenizer, with the same attributes as grammar.Grammar.

    end=None means a free end: E stops at any token that cannot continue the number. check_prefixes are further
    prefixes to test the tokenization with. none is an optional one-token refusal whose mass is booked separately.
    """

    def __init__(self, tok, prefix="", sep=" to ", end=None, check_prefixes=None, none=None):
        enc = lambda s: tok.encode(s, add_special_tokens=False)
        self.tok, self.PREFIX_TEXT, self.SEP_TEXT, self.END_TEXT = tok, prefix, sep, end
        self.free_end = end is None
        self.DIG = []
        for d in range(10):
            x = enc(str(d))
            if len(x) != 1:
                raise GrammarError(f"digit {d} is not one token ({x}); the walk appends one digit per token "
                                   "(see docs/READOUT.md)")
            self.DIG.append(x[0])
        self.D2I = {t: i for i, t in enumerate(self.DIG)}
        x = enc(".")
        if len(x) != 1:
            raise GrammarError(f'"." is not one token ({x})')
        self.DOT = x[0]
        x = enc(sep)
        if not sep.endswith(" ") or len(sep) < 2:
            raise GrammarError(f"separator {sep!r} must be one token followed by a space, e.g. ' - ' or ' to ' "
                               "(see docs/READOUT.md)")
        if len(x) != 2 or enc(sep[:-1]) != x[:1] or enc(" ") != x[1:]:
            raise GrammarError(f"separator {sep!r} must tokenize as [{sep[:-1]!r}, ' '] (got {x}, {enc(sep[:-1])}, "
                               f"{enc(' ')})")
        self.TO, self.SP = x
        if self.TO in self.D2I or self.TO == self.DOT:
            raise GrammarError(f"separator token {self.TO} is a number token")
        self.ANS = enc(prefix) if prefix else []
        if self.free_end:
            self.END = None
        else:
            self.END = enc(end)
            if not self.END:
                raise GrammarError("end text tokenizes to nothing; use end=None for a free end")
            if self.END[0] in self.D2I or self.END[0] == self.DOT:
                raise GrammarError(f"end text {end!r} starts with a number token")
        self.NONE = None
        if none is not None:
            x = enc(none)
            self.NONE = x[0] if len(x) == 1 else None
        self.EOS = set()
        for t in ("<|im_end|>", "<|endoftext|>"):
            i = tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i != getattr(tok, "unk_token_id", None):
                self.EOS.add(i)
        if getattr(tok, "eos_token_id", None) is not None:
            self.EOS.add(int(tok.eos_token_id))
        bad = []
        for pre in dict.fromkeys([prefix] + list(check_prefixes or [])):
            for s, e in TEST_NUMBERS:
                exp = (enc(pre) if pre else []) + self.num(s) + [self.TO, self.SP] + self.num(e)
                if self.free_end:
                    for tail in FREE_TAILS:
                        ids = enc(f"{pre}{s}{sep}{e}{tail}")
                        if ids[:len(exp)] != exp or (len(ids) > len(exp) and ids[len(exp)] in self.DIG + [self.DOT]):
                            bad.append((pre, s, e, tail, ids[-12:], exp[-12:]))
                else:
                    exp = exp + self.END
                    for tail in FIXED_TAILS:
                        ids = enc(f"{pre}{s}{sep}{e}{end}{tail}")
                        if ids[:len(exp)] != exp or (tail == "" and ids != exp):
                            bad.append((pre, s, e, tail, ids[-12:], exp[-12:]))
        if bad:
            raise GrammarError("the answer does not tokenize compositionally after the prefix (prefix, S, E, tail, "
                               f"ids, expected): {bad[:2]}")

    def num(self, s):
        return [self.DOT if c == "." else self.DIG[int(c)] for c in s]

    def num_str(self, toks):
        return "".join("." if t == self.DOT else str(self.D2I[t]) for t in toks)

    def answer_tokens(self, s, e):
        """Tokens after the prefix."""
        return self.num(s) + [self.TO, self.SP] + self.num(e) + ([] if self.free_end else list(self.END))

    def text(self, s, e):
        return f"{self.PREFIX_TEXT}{s}{self.SEP_TEXT}{e}{'' if self.free_end else self.END_TEXT}"

    def describe(self):
        return dict(kind="template", PREFIX_TEXT=self.PREFIX_TEXT, SEP=self.SEP_TEXT, END_TEXT=self.END_TEXT,
                    free_end=self.free_end, ANS=self.ANS, DIG=self.DIG, DOT=self.DOT, TO=self.TO, SP=self.SP,
                    END=self.END, NONE=self.NONE, EOS=sorted(self.EOS))


class _FreeEndView:
    """Grammar with a placeholder END; with a free end, exact_map never compares it."""

    def __init__(self, g):
        self.__dict__.update(g.__dict__)
        self.END = [g.SP]


def template_map(oracle, g, duration, cfg=None):
    """exact_map for a template answer. Unlike exact_map, end_rep1 is off by default, as for Table 4."""
    c = dict(end_rep1=False)
    c.update(cfg or {})
    if "term_any" in c and bool(c["term_any"]) != g.free_end:
        raise ValueError("cfg term_any contradicts the grammar's end (free_end)")
    c["term_any"] = g.free_end
    return exact_map(oracle, _FreeEndView(g) if g.free_end else g, duration, c)


# ---- answer parsers, answer location
# A location is (offset of S, S, separator, E), all but the offset as strings; a prediction is [S, E] as floats.
NUM = r"(\d+\.?\d*)"
_NUMBER = re.compile(r"\d+\.?\d*")


def _number_at(text, i):
    """The number that starts at i, unless it is part of a longer number or a clock time."""
    if i > 0 and (text[i - 1].isdigit() or text[i - 1] in ".:"):
        return None
    m = _NUMBER.match(text, i)
    if m is None or text[m.end():m.end() + 1] == ":":
        return None
    return m


def _pair_at(text, i, seps, end):
    """S at i, one of seps, E, then end -> (offset of S, S, separator, E) or None."""
    m1 = _number_at(text, i)
    if m1 is None:
        return None
    for sep in seps:
        if text.startswith(sep, m1.end()):
            m2 = _number_at(text, m1.end() + len(sep))
            if m2 is not None and (end is None or text.startswith(end, m2.end())):
                return (i, m1.group(0), sep, m2.group(0))
    return None


def _pred(loc):
    return None if loc is None else [float(loc[1]), float(loc[3])]


def parse_template(text, prefix="", sep=" - ", end=None):
    """First <prefix> S <sep> E <end> in the text -> ([S, E], location), or (None, None).

    Without a prefix this is the first S <sep> E <end> anywhere. Numbers next to ":" are clock times and do not count.
    """
    if prefix:
        i = text.find(prefix)
        while i >= 0:
            loc = _pair_at(text, i + len(prefix), (sep,), end)
            if loc is not None:
                return _pred(loc), loc
            i = text.find(prefix, i + 1)
        return None, None
    return locate_first_pair(text, (sep,), end)


def locate_first_pair(text, seps=None, end=None):
    """First "S sep E" in the text -> ([S, E], location), or (None, None)."""
    seps = SEPS if seps is None else tuple(seps)
    for m in _NUMBER.finditer(text):
        loc = _pair_at(text, m.start(), seps, end)
        if loc is not None:
            return _pred(loc), loc
    return None, None


def locate_last_to_and(text):
    """Last "x to y" or "x and y" in the text, the answer rule of models such as Time-R1."""
    ms = list(re.finditer(NUM + r" (to|and) " + NUM, text))
    if not ms:
        return None, None
    m = ms[-1]
    try:
        return [float(m.group(1)), float(m.group(3))], (m.start(1), m.group(1), text[m.end(1):m.start(3)], m.group(3))
    except ValueError:
        return None, None


TIMELENS_MODULE = "timelens.utils"   # TencentARC/TimeLens repository, file timelens/utils.py, function extract_time


def timelens_extract_time(paragraph):
    """TimeLens's own answer parser, imported from an installed TimeLens repository.

    It is only needed to score greedy answers exactly as TimeLens does; the maps never use it.
    """
    try:
        from timelens.utils import extract_time
    except ImportError as e:
        raise ImportError(
            "--parser timelens_official needs TimeLens's own extract_time (from timelens.utils import "
            "extract_time), which this package does not include. Obtain the TencentARC/TimeLens repository yourself "
            "under its license (License Term of TimeLens, academic use only) and put its root on PYTHONPATH, or use "
            "the package's own parser (--parser template, the default of --preset timelens8b).") from e
    return [(float(s), float(t)) for s, t in extract_time(paragraph)]


def locate_timelens_official(text, extract_time=None):
    """TimeLens's official prediction, and its place in the text if it is written as S sep E."""
    pairs = (extract_time or timelens_extract_time)(text)
    pred = [float(pairs[0][0]), float(pairs[0][1])] if pairs else None
    if pred is None:
        return None, None
    for m in _NUMBER.finditer(text):
        loc = _pair_at(text, m.start(), SEPS, None)
        if loc is not None and (float(loc[1]), float(loc[3])) == (pred[0], pred[1]):
            return pred, loc
    return pred, None


def make_locator(name, prefix="", sep=" - ", end=None):
    """Parser name -> function text -> (pred, location)."""
    if name == "template":
        return lambda text: parse_template(text, prefix, sep, end)
    if name == "pair":
        return locate_first_pair
    if name == "last_to_and":
        return locate_last_to_and
    if name == "timelens_official":
        timelens_extract_time("")   # fail at start-up, not at the first query, if TimeLens is not installed
        return locate_timelens_official
    raise ValueError(f"unknown parser {name!r}")


PARSERS = ("template", "pair", "last_to_and", "timelens_official")


def prefix_token_count(tok, ids, prefix_text):
    """j such that the first j tokens decode to prefix_text, or None if it ends inside a token."""
    if prefix_text == "":
        return 0
    for j in range(1, len(ids) + 1):
        t = tok.decode(list(ids[:j]), skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if t == prefix_text:
            return j
        if len(t) > len(prefix_text) or not prefix_text.startswith(t):
            return None
    return None


def greedy_anchor(tok, grammars, text, token_ids, locate, default_prefix, default_sep=" to "):
    """Prefix and separator of one query, taken from its greedy answer.

    grammars maps each separator to a free-end TemplateGrammar. If no answer is found, or the prefix ends inside a
    token, the default prefix and separator are returned with kind "default".
    """
    pred, loc = locate(text)
    out = dict(kind="default", prefix=default_prefix, sep=default_sep, n_greedy_tok=None, greedy_pred=pred,
               ans_in_grammar=None)
    if loc is not None and loc[2] in grammars:
        j = prefix_token_count(tok, token_ids, text[:loc[0]])
        if j is not None:
            g = grammars[loc[2]]
            want = g.answer_tokens(loc[1], loc[3])
            out.update(kind="greedy", prefix=text[:loc[0]], sep=loc[2], n_greedy_tok=j,
                       ans_in_grammar=(list(token_ids[j:j + len(want)]) == want))
    return out


def rank_in_map(entries, s, e, binned=False):
    """1-based rank of (s, e) in the map, or None. binned compares 0.1-s bins."""
    import math
    if s is None or not entries:
        return None
    f = (lambda v: math.floor(v * 10 + 1e-6) / 10.0) if binned else (lambda v: v)
    key = (f(s), f(e))
    for i, x in enumerate(entries):
        if abs(f(x[0]) - key[0]) < 1e-6 and abs(f(x[1]) - key[1]) < 1e-6:
            return i + 1
    return None


# ---- TimeLens-8B prompt
# Input format of TimeLens-8B; the model and the TimeLens code have their own license.
TIMELENS_PROMPT = ("Please find the visual event described by the sentence '{query}', determining its starting and "
                   "ending times. The format should be: 'The event happens in <start time> - <end time> seconds'.")


def clean_query_timelens(q):
    """Collapse whitespace and drop periods at both ends, as TimeLens does."""
    return re.sub(r"\s+", " ", str(q)).strip().strip(".").strip()

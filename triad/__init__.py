"""Read the interval distribution of a grounding model and turn it into windows, lists and highlight scores.

enumeration and template walk the answer-token tree, tree and tree_engine do it in batches for Qwen3-VL;
mbr, joint_list and hd are the readouts; targets builds the training targets. See docs/READOUT.md.
"""
from .grammar import Grammar, parse_answer
from .enumeration import exact_map, VER
from .template import TemplateGrammar, GrammarError, template_map, greedy_anchor

__all__ = ["Grammar", "parse_answer", "exact_map", "VER", "TemplateGrammar", "GrammarError", "template_map",
           "greedy_anchor"]

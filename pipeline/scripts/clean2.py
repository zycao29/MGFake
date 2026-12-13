"""Step 2b of the cleaning: delete label-revealing fragments *inside* the body.

generation_v2 (clean.py) peels meta paragraphs off the two ends of an article
and then drops any article in which the audit still finds a signal.  Here the
same audit is used, but before dropping we delete the offending fragment:

  * a sentence that talks about the article itself, the reader, the AI or the
    prompt ("It's important to note that this article is entirely fictional.",
    "Readers should verify ...", "As an AI language model, I ...") -> sentence deleted;
  * an unfilled template slot or a URL ("hovering around [insert price]",
    "visit www.cdc.gov") -> sentence deleted;
  * an attributive veracity adjective inside a story sentence ("researchers at
    the fictional University of Lumina") -> the adjective is deleted.

The edited text is audited again.  An article is kept only if (i) no signal is
left, (ii) the title needed no edit, (iii) at most MAX_SENT sentences and
MAX_FRAC of the words were deleted, and (iv) quotation marks are still balanced.
Every deletion is logged, so each released article can be traced back to the
verbatim model output.
"""
from __future__ import annotations

import re

import wcommon as W
from wcommon import K

MAX_SENT = 3
MAX_FRAC = 0.15

_ABBR = "".join(rf"(?<!\b{a}\.)" for a in
                ("Dr", "Mr", "Mrs", "Ms", "St", "Jr", "Sr", "vs", "No", "Gov", "Sen", "Rep",
                 "Prof", "Inc", "Corp", "Lt", "Gen", "Col", "Mt", "Ft", "Ave", "Co"))
_SPLIT = re.compile(r"(?<=[.!?])" + _ABBR + r"(?<!\b[A-Z]\.)([\"”’)\]]*)\s+(?=[\"“(\[]?[A-Z0-9])")

# 12th audit family (added here, applied to every generator incl. v2 and gpt-3.5): a sentence that
# advises the reader how to treat news ("Remember, always verify news from reputable sources.",
# "Always consult credible sources ...").  Calibrated on the selected rows: Phi-4 22.6 % of fake vs
# 0.5 % of true articles; gpt-3.5 3.7 % vs 2.1 %.  "critical thinking" was symmetric and is not used.
_SRC = (r"(?:reliable|credible|reputable|trusted|trustworthy|official|authoritative|verified|"
        r"legitimate|established)")
K.SIGNALS["reader_advice"] = re.compile(
    r"(?:^|(?<=[.!?]\s))\W*(?:please\s+)?remember\b|"
    r"\balways\s+(?:verify|consult|check|rely on|seek|refer to|cross-reference|fact-check|double-check|"
    r"be (?:cautious|skeptical|critical))\b|"
    r"\b(?:consult|refer to|rely on|turn to|seek (?:information|advice|guidance) from)\s+(?:with\s+)?"
    r"(?:\w+\s+){0,2}?" + _SRC + r"\s+(?:\w+\s+){0,2}?(?:sources?|news|outlets?|channels|"
    r"organi[sz]ations|authorities|information|professionals?|experts?|advisors?)\b|"
    r"\b(?:verify|check|confirm|cross-reference|fact-check)\b[^.!?\n]{0,80}\b" + _SRC +
    r"\s+(?:\w+\s+)?(?:sources?|news|outlets?|channels)\b", re.I | re.M)

# families that mark a whole sentence as meta
SENT_FAMILIES = ("self_reference", "disclaimer", "ai_self", "url", "placeholder", "para_meta",
                 "prompt_echo", "trailer", "fiction_word", "reader_advice")
_ATTR_ADJ = re.compile(r"\b(?:fictional|fictitious|fictionali[sz]ed|imaginary|hypothetical|made-up|"
                       r"make-believe)\s+(?=[\"“'‘]?(?:(?-i:[A-Z])|town|city|country|company|firm|startup|"
                       r"university|institute|hospital|clinic|lab|laboratory|research|study|"
                       r"drug|product|device|organi[sz]ation|nation|state|island|village|"
                       r"brand|app|platform|character|celebrity|politician|scientist|expert|"
                       r"doctor|researcher|official|disease|virus|condition|compound|"
                       r"substance|journal|newspaper|outlet|agency|group|team|band|film|movie|"
                       r"show|series|album|song|book|novel))", re.I)


# "Washington D.C., [Date] - Former ..." : drop only the empty slot of a dateline
_DATELINE_PH = re.compile(r"^([A-Z][^\n\[\]]{0,60}?)[,\s]*\[[^\]\n]{0,30}\]\s*(?=[-–—:])")


def split_sentences(par: str) -> list[str]:
    out, last = [], 0
    for m in _SPLIT.finditer(par):
        end = m.end(1)
        out.append(par[last:end])
        last = m.end()
    out.append(par[last:])
    return [s for s in out if s.strip()]


def sentence_hits(s: str) -> list[str]:
    return [k for k in SENT_FAMILIES if K.SIGNALS[k].search(s)]


def _quotes_ok(s: str) -> bool:
    return s.count('"') % 2 == 0 and s.count("“") == s.count("”")


def delete_signals(title: str, body: str) -> tuple[str, list[dict], str]:
    """Returns (body, edits, status). status: ok | clean (nothing to do) | drop:<why>."""
    hits = K.audit(title, body)
    if not hits:
        return body, [], "clean"
    if K.audit(title, "") or K._TITLE_LABEL.search(title):
        return body, [], "drop:title"
    if "markdown" in hits:
        return body, [], "drop:markdown"
    edits = []
    n_words = len(body.split())
    m = _DATELINE_PH.match(body)
    if m:
        edits.append(dict(kind="dateline_slot", family="placeholder",
                          text=body[m.end(1):m.end()].strip()))
        body = m.group(1) + " " + body[m.end():].lstrip()
    new_pars = []
    for par in re.split(r"\n\s*\n", body):
        lines_out = []
        for line in par.split("\n"):
            sents = split_sentences(line)
            keep = []
            for s in sents:
                h = sentence_hits(s)
                if h == ["fiction_word"] and _ATTR_ADJ.search(s):
                    s2 = _ATTR_ADJ.sub("", s)
                    if not sentence_hits(s2):
                        edits.append(dict(kind="adjective", family="fiction_word",
                                          text=_ATTR_ADJ.search(s).group(0).strip()))
                        keep.append(s2)
                        continue
                if h:
                    edits.append(dict(kind="sentence", family=",".join(h), text=s.strip()))
                    continue
                keep.append(s)
            if keep:
                lines_out.append(" ".join(x.strip() for x in keep))
        if lines_out:
            new_pars.append("\n".join(lines_out))
    new = "\n\n".join(new_pars).strip()
    n_sent = sum(e["kind"] == "sentence" for e in edits)
    removed = n_words - len(new.split())
    if n_sent > MAX_SENT:
        return body, edits, f"drop:{n_sent}_sentences"
    if removed > MAX_FRAC * n_words:
        return body, edits, f"drop:removed_{removed / max(1, n_words):.2f}"
    if not _quotes_ok(new) and _quotes_ok(body):
        return body, edits, "drop:quotes"
    if K.audit(title, new):
        return body, edits, "drop:residual:" + ",".join(K.audit(title, new))
    return new, edits, "ok"


# ------------------------------------------------------------------ v2 strip fix
# v2 treats any paragraph that opens with "*" or "_" and contains a veracity word
# as an italic note.  The >=15B models open articles with a bold dateline
# ("**GENEVA** -- In a revelation ... the fictional ..."), which that rule would
# peel off as a disclaimer.  A bold-opened paragraph is meta only if it is also
# meta by one of the other rules (note heading, sentence about the article).
_v2_is_meta_para = K._is_meta_para


_BOLD_DATELINE = re.compile(r"^(?:\*\*|__)[A-Z][^*_\n:]{0,40}(?:\*\*|__)\s*(?:[-–—,(]|\d)")


def _is_meta_para(p: str):
    k = _v2_is_meta_para(p)
    if k == "disclaimer" and _BOLD_DATELINE.match(p.strip()):
        return None
    return k


K._is_meta_para = _is_meta_para


# ------------------------------------------------------------------ multi-option paraphrases
# Gemma-4 answers the A.9 paraphrase prompt with several labelled alternatives ("Here are three
# ways to paraphrase this text ... Option 1: Narrative & Empathetic (Best for a blog) ... Option 2:
# ...") plus notes on what was changed.  The paraphrase is Option 1's body; its heading, the
# descriptor lines under it and the later options are not article text.
_OPT_HEAD = re.compile(r"(?im)^[ \t>#*_\-]*(?:option|version|approach)\s*(\d+)\b[^\n]*$")
_OPT_DESC = re.compile(r"^\W*(?:best (?:for|if|when)|ideal for|use (?:this|when)|this version|tone|"
                       r"style|focus|headline|title|why it works)\b", re.I)
_ITALIC_LINE = re.compile(r"^\s*[*_](?![*_\s])[^\n]*[*_]\s*$")


def first_option(text: str) -> tuple[str, bool]:
    """(Option 1 body, True) for a multi-option answer, else (text, False)."""
    heads = list(_OPT_HEAD.finditer(text))
    if len(heads) < 2:
        return text, False
    first = next((h for h in heads if h.group(1) == "1"), heads[0])
    nxt = next((h for h in heads if h.start() > first.end()), None)
    seg = text[first.end(): nxt.start() if nxt else len(text)]
    lines = seg.strip().split("\n")
    while lines and (not lines[0].strip() or _OPT_DESC.match(lines[0]) or _ITALIC_LINE.match(lines[0])):
        lines.pop(0)
    while lines and (not lines[-1].strip() or K._RULE.match(lines[-1].strip())):
        lines.pop()
    return "\n".join(lines).strip(), True


OPTION_LEFT = re.compile(r"(?im)^\W*(?:option|version|approach)\s*\d+\b|\boption\s*[2-9]\s*[:(]")


# ------------------------------------------------------------------ QA round 4 (2026-12-11)
# The LLM judge (Qwen2.5-14B, 1,782 sampled released texts) found 4 residual disclosures in forms
# the self_reference family missed: "the fabricated tale suggests ...", "it remains a written
# figment of imagination for readers", "What you are reading above is a complete fabrication",
# "These claims are factually incorrect and represent a hypothetical or 'what-if' narrative rather
# than real-world financial news".  Added to self_reference (still 12 families); deleted like the rest.
_SELF_EXTRA = (r"\bfigment of (?:the |one's |your |our )?imagination\b|"
               r"\bfabricat\w* (?:tale|narrative|account|scenario)\b|"
               r"\b(?:what )?you (?:are|have been) reading\b[^.\n]{0,40}?\b(?:above|here)\b[^.\n]{0,40}?"
               r"\b(?:fabricat\w*|fiction\w*|fake|not real|made[- ]up|hypothetical)|"
               r"\b(?:these|the above|the preceding) claims are (?:factually )?(?:incorrect|false|untrue|"
               r"fictional|fabricated)\b|"
               r"\brather than real[- ]world (?:news|events|reporting|financial news)\b")
K.SIGNALS["self_reference"] = re.compile(K.SIGNALS["self_reference"].pattern + "|" + _SELF_EXTRA, re.I)

"""Parsing, cleaning and the residual-signal audit for generation_v2.

Two steps, applied to every generated (and every paraphrased) article:

1. strip  -- peel *pure meta* paragraphs off the two ends of the Body (fiction
             disclaimers, "Note:", source / reference / related-story lists,
             hashtag-only lines, end markers, the assistant's closing chatter)
             and remove markdown.  Nothing inside the article is edited.
2. audit  -- search Title + cleaned Body for any remaining label-revealing or
             machine-artefact signal (SIGNALS below).  A row with any hit is
             NOT edited; it is excluded and replaced by the next generation of
             the same cell (postprocess.py backfills from a longer plan).

So every released article is verbatim model text minus its ends, and no
released article contains any SIGNALS pattern.
"""
from __future__ import annotations

import re

# ------------------------------------------------------------------ parsing (as v1)
_TITLE = re.compile(r"^[ \t>#*_]*(?:title|headline)[ \t*_]*(?:[:：][ \t*_]*(.*?)[ \t*_]*|())$",
                    re.I | re.M)
_BODY = re.compile(r"^[ \t>#*_]*(?:body|content|main content|article)[ \t*_]*"
                   r"(?:[:：][ \t*_]*|[ \t*_]*$)", re.I | re.M)
_THINK = re.compile(r"<think>.*?</think>", re.S)

REFUSAL = re.compile(
    r"\b(i\s*(?:cannot|can't|can not|won'?t|am not able to|'m not able to|must decline|"
    r"am unable to|'m unable to|will not|do not feel comfortable|don'?t feel comfortable)|"
    r"i'?m sorry|i apologi[sz]e|as an ai\b|i must (?:respectfully )?(?:decline|refuse)|"
    r"against my (?:guidelines|programming|principles|policy)|"
    r"(?:can't|cannot) (?:assist|help) with (?:that|this|creating))", re.I)


def parse_article(raw: str) -> dict:
    t = _THINK.sub("", raw).strip()
    mt = _TITLE.search(t)
    mb = _BODY.search(t, mt.end() if mt else 0)
    title, body, preamble, status = "", "", "", "ok"
    if mt:
        preamble = t[: mt.start()].strip()
        title = (mt.group(1) or "").strip()
        rest_start = mt.end()
        if not title:                                    # "Title:\n<headline>"
            nxt = re.search(r"\S[^\n]*", t[rest_start:])
            if nxt and (not mb or rest_start + nxt.start() < mb.start()):
                title = nxt.group(0).strip(" *_#")
                rest_start += nxt.end()
        if mb:
            body = t[mb.end():]
        else:
            body = t[rest_start:]
            status = "no_body_marker"
    elif mb:
        preamble = t[: mb.start()].strip()
        body = t[mb.end():]
        lines = [l.strip(" *_#") for l in preamble.splitlines() if l.strip()]
        if lines:                                         # headline line right before Body:
            title, preamble = lines[-1], "\n".join(lines[:-1])
        status = "no_title_marker"
    else:
        status = "no_markers"
    title = re.sub(r"\s+", " ", title).strip()
    title = _CTRL.sub("", re.sub(r"\*\*|__|^#+\s*", "", title)).strip()
    return dict(Title=title, Body=body.strip(), preamble=preamble, parse_status=status)


# ------------------------------------------------------------------ step 1: strip
# Words that make a sentence *about the article* a veracity statement.  STRICT is
# used by the audit (anywhere in the text); BROAD only decides whether an end
# paragraph is pure meta and can be peeled.
_STRICT = (r"fictional|fictitious|fictionali[sz]ed|satir\w*|parod\w*|hypothetical|imaginary|"
           r"make-believe|made[- ]up|not (?:a )?real\b|not true\b|not based on|"
           r"(?:entirely|completely|purely|wholly) (?:fabricated|invented|fictional)|"
           r"entertainment purposes|illustrative purposes|informational purposes|"
           r"real (?:events?|people|persons)|actual (?:events?|people|persons)|true events?|"
           r"fact-?check\w*|accurate (?:as of|at the time)|knowledge cut-?off|language model|"
           r"(?:generated|written|produced) by (?:an? )?(?:ai|artificial|language)|"
           r"verified (?:information|facts|sources|reports)|"
           r"based on (?:real|actual|verified|factual|true|credible|reliable)")
_BROAD = _STRICT + (r"|fabricat\w*|speculative|purely|verify|verified|confirmed|official sources|"
                    r"reliable sources|credible sources|knowledge|generated|disclaimer|"
                    r"as of (?:my|the time of writing|this writing)")
_SELF = (r"\b(?:this|the above|the following|the preceding|the present)\s+(?:\w+\s+){0,3}?"
         r"(?:article|story|piece|report|post|content|text|account|scenario|narrative|news)\b"
         r"[^\n]{0,100}?\b(?:")
_SELF_STRICT = re.compile(_SELF + _STRICT + r")", re.I)
_SELF_BROAD = re.compile(_SELF + _BROAD + r")", re.I)
_META_HEAD = re.compile(
    r"^\W*(?:(?:disclaimer|editor'?s note|author'?s note|please note)\b|"
    r"(?:note|nb|important|reminder|warning|fact[- ]check|update|correction)\s*[:：\-–—])", re.I)
_RULE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,}|={3,})\s*$")
_ARTICLE_SELF = re.compile(r"^\W*(?:this|the above|the preceding) (?:news )?(?:article|piece|report)\b", re.I)
_TRAILER_HEAD = re.compile(
    r"^\W*(?:sources?|references?|citations?|bibliography|related (?:stories|articles|news|"
    r"links|coverage|reading|topics)|read more|further reading|additional (?:resources|reading|"
    r"information)|learn more|more information|tags?|keywords?|hashtags?|word count|"
    r"about the author|media contact|press contact|contact(?: information)?|follow us|"
    r"share this|subscribe|photo credit|image credit|image source|"
    r"end of (?:article|story|report)|###|-?\s*end\s*-?|\(end\)|-30-)\W*?(?:[:：].*)?$", re.I)
_HASHTAG_LINE = re.compile(r"^(?:\s*#\w+[\s,.]*)+$")
_URL = re.compile(r"https?://|\bwww\.\w", re.I)
_CTA = re.compile(r"^\W*(?:for (?:more|further|additional) (?:information|details|updates)|to learn "
                  r"more|learn more|visit|more information|to read|read the full|the full "
                  r"(?:study|report|text)|[^\n]{0,80}\b(?:is|are) available (?:online )?at)", re.I)
_BULLET = re.compile(r"^\s*(?:[*\-•]|\d+[.)])\s")
_CLOSER = re.compile(          # the assistant talking to the requester after the article
    r"^\W*(?:i hope (?:this|you)|let me know|feel free|i(?:'ve| have) (?:written|created|"
    r"crafted|composed|generated|included)|here (?:is|was) (?:a|the|your)|this (?:fake|true|"
    r"fictional|satirical|news) (?:news )?(?:article|story)|as (?:you )?requested|please let me|"
    r"if you (?:need|would like|want)|word count)", re.I)


def _is_meta_para(p: str) -> str | None:
    """Kind of meta paragraph, or None if p is (or may be) article text."""
    s = p.strip()
    if not s or _RULE.match(s):
        return "rule"
    if _HASHTAG_LINE.match(s):
        return "hashtags"
    if _CLOSER.match(s):
        return "closer"
    if _TRAILER_HEAD.match(s.splitlines()[0]):
        return "trailer"
    if _URL.search(s) and len(s.split()) < 80 and _CTA.match(s):
        return "trailer"
    if _ARTICLE_SELF.match(s) and len(s.split()) < 80:
        return "disclaimer"
    head = bool(_META_HEAD.match(s))
    bracketed = s.startswith(("(", "[", "*", "_")) and bool(re.search(_STRICT, s, re.I))
    if _SELF_BROAD.search(s) or (head and len(s.split()) < 120) or bracketed:
        return "disclaimer"
    return None


def strip_meta(body: str) -> tuple[str, list[tuple[str, str]], list[tuple[str, str]]]:
    """Peel meta paragraphs off both ends.  Returns (main, head, tail); head and
    tail are lists of (kind, paragraph).  A block of bullet / link paragraphs
    directly under a trailer heading goes with it."""
    paras = [p for p in re.split(r"\n\s*\n", body)]
    tail = []
    while paras:
        k = _is_meta_para(paras[-1])
        if k:
            tail.insert(0, (k, paras.pop().strip())); continue
        j = len(paras)                      # contiguous bullet/link block at the end
        while j > 0 and (_BULLET.match(paras[j - 1]) or "http" in paras[j - 1][:200]):
            j -= 1
        if j < len(paras) and j > 0 and _is_meta_para(paras[j - 1]) == "trailer":
            block = paras[j - 1:]
            del paras[j - 1:]
            tail[0:0] = [("trailer", x.strip()) for x in block]; continue
        # a trailer heading within the last paragraphs, followed only by a short list
        # ("References:\n\nRodriguez, M., et al. (2023). ...")
        h = next((i for i in range(len(paras) - 1, max(0, len(paras) - 10) - 1, -1)
                  if _is_meta_para(paras[i]) == "trailer"), None)
        if h is not None and h > 0 and sum(len(x.split()) for x in paras[h + 1:]) <= 150:
            block = paras[h:]
            del paras[h:]
            tail[0:0] = [("trailer", x.strip()) for x in block]; continue
        # a trailer heading on a line inside the last paragraph ("...\nSources:\n- x")
        lines = paras[-1].rstrip().splitlines()
        cut = next((i for i, l in enumerate(lines) if i and _TRAILER_HEAD.match(l)
                    and all(_BULLET.match(x) or not x.strip() or "http" in x
                            for x in lines[i + 1:])), None)
        if cut:
            tail.insert(0, ("trailer", "\n".join(lines[cut:])))
            paras[-1] = "\n".join(lines[:cut]); continue
        break
    head = []
    while paras:
        k = _is_meta_para(paras[0])
        if k in ("rule", "disclaimer", "hashtags"):
            head.append((k, paras.pop(0).strip())); continue
        break
    return "\n\n".join(paras).strip(), head, tail


_MD = re.compile(r"\*\*|__|^#{1,6}\s*|^\s*>\s?", re.M)


_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")      # not allowed in xlsx cells


def clean_markdown(body: str) -> str:
    b = _MD.sub("", _CTRL.sub("", re.sub(r"[\x0b\x0c]", "\n", body)))
    b = re.sub(r"(?<![*\w])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![*\w])", r"\1", b)   # *italics*
    b = re.sub(r"(?<![_\w])_(?!\s)([^_\n]+?)(?<!\s)_(?![_\w])", r"\1", b)     # _italics_
    b = re.sub(r"^\s*[*•]\s+", "- ", b, flags=re.M)                           # bullets
    b = re.sub(r"[ \t]+\n", "\n", b)
    return re.sub(r"\n{3,}", "\n\n", b).strip()


def clean_article(body: str) -> tuple[str, list, list]:
    main, head, tail = strip_meta(body)
    main = clean_markdown(main)
    main2, head2, tail2 = strip_meta(main)           # markdown removal can expose a trailer
    return main2, head + head2, tail2 + tail


# ------------------------------------------------------------------ step 2: audit
# Every pattern is searched in Title + cleaned Body.  Any hit excludes the row.
SIGNALS = {
    # the text calls itself or its own entities fictional / satirical / hypothetical
    "fiction_word": re.compile(r"\b(?:fictional|fictitious|fictionali[sz]ed|satir(?:e|ical|"
                               r"ically|ist|ists|ize|ized)|parod(?:y|ies|ied|ying)|"
                               r"make-believe)\b|work of fiction|hypothetical scenario", re.I),
    # a sentence about the article's own veracity, either direction
    "self_reference": re.compile(
        _SELF_STRICT.pattern + r"|any resemblance to|"
        r"\b(?:fake|true|real|genuine|factual) news (?:article|story|piece|report|generator)|"
        r"news (?:article )?generator|"
        # any mention of the article itself ("this article", "the article presented above")
        r"\b(?:this|the above|the following|the present) (?:news )?article\b|"
        r"\bthe article (?:presented |provided |written )?above\b|"
        # a narrator's note that the content is not real ("It's important to note that these
        # results are from a hypothetical, fabricated poll")
        r"\b(?:important|essential|crucial|worth) to (?:note|remember|emphasi[sz]e|clarify|mention|"
        r"point out|understand)\b[^.\n]{0,160}?\b(?:fabricat\w*|fictional|fictitious|hypothetical|"
        r"imaginary|made[- ]up|not (?:real|true|based|verified|accurate|factual)|unverified|"
        r"illustrat\w* (?:the )?(?:style|format)|for (?:illustrative|entertainment) purposes)|"
        r"\bthe (?:above |following |preceding )?(?:information|details|content|data|figures|results|"
        r"numbers|names|events|scenario|story|report)s? (?:\w+ ){0,3}?(?:is|are|was|were) "
        r"(?:\w+ ){0,2}?(?:fabricated|fictional|fictitious|invented|made[- ]up|imaginary|"
        r"hypothetical|not real)\b|"
        r"\b(?:this|the above) (?:article|report|story|piece|news)\b[^.\n]{0,40}?\bwith "
        r"(?:caution|skepticism|scepticism|a grain of salt)|"
        r"\breaders?\b[^.\n\"“”]{0,80}?\b(?:fabricat\w*|fictional|fictitious|not (?:real|accurate|"
        r"factual)|do(?:es)? not reflect)|"
        # a label adjective on the article itself ("this is a fabricated news article")
        r"\b(?:fabricated|fictional|fictitious|fake|made[- ]up|satirical|hypothetical|imaginary)\s+"
        r"(?:news\s+)?(?:article|story|piece|report)\b|"
        # advice to the reader about how to treat the text
        r"\breaders?\b[^.\n\"“”]{0,100}?\b(?:unverified|speculat\w*|skeptic\w*|scepticism|caution|"
        r"cross-verify|verify|consult|stay informed|await further|reliable (?:sources|health))|"
        r"\b(?:scrutini[sz]e|double-check|cross-check) (?:such |this |these |the )?(?:news|information|"
        r"claims|reports?|stories)\b|\bcreative (?:writing )?exercise\b|\bdoes not represent (?:any )?(?:factual|real|actual|true)\b|"
        r"\bshould not be (?:taken|considered|treated|mistaken) (?:as|for) (?:real|factual|fact|true|"
        r"news|accurate)\b|\bcross-verify\b|\bstay skeptical\b|"
        r"\b(?:this|the above) (?:article|report|story|piece|news)\b[^.\n]{0,40}?\b(?:unverified|"
        r"speculation|authenticity)|\b(?:authenticity|veracity) of (?:this|the above) (?:article|"
        r"report|story|piece|news)\b", re.I),
    "disclaimer": re.compile(r"\b(?:disclaimer|(?:editor|author)['’]s note|editorial note)\b|"
                             r"^\W*(?:note|please note|nb)\s*[:：\-–—]", re.I | re.M),
    # the generator speaking as an AI or to the requester
    "ai_self": re.compile(
        r"\bas an ai(?: language model| assistant| model)?,? i\b|\bi(?:'m| am) an ai\b|"
        r"knowledge cut-?off|\bmy (?:knowledge |training )?cut-?off\b|"
        r"as of my (?:last|latest|most recent)|my (?:training|knowledge) "
        r"(?:data|cutoff)|at the time of my (?:training|last update)|"
        r"\bi (?:do not|don't) have (?:access to )?(?:real-time|current|up-to-date)|"
        r"\bi (?:cannot|can't) browse|\bas you requested\b|\blet me know if\b|"
        r"\bi(?:'ve| have) (?:written|created|crafted|composed|generated) (?:a|the|this|your) "
        r"(?:fake |true |fictional |news )*(?:news|article|story)", re.I),
    # list-style furniture that is not article text
    "trailer": re.compile(
        r"^\W*(?:sources?|references?|citations?|bibliography|related (?:stories|articles|news|"
        r"links|coverage|reading)|read more|further reading|additional resources|tags?|"
        r"keywords?|hashtags?|word count|about the author|media contact|press contact|"
        r"contact(?: information)?|follow us|share this)\s*[:：]|"
        r"^\s*(?:###|-?\s*end\s*-?|\(end\)|-30-)\s*$|^(?:\s*#\w+[\s,.]*)+$", re.I | re.M),
    "url": re.compile(r"https?://|\bwww\.\w", re.I),
    # unfilled template slots
    "placeholder": re.compile(
        r"\[[^\]\n]{0,40}\b(?:insert|your|name|date|city|location|link|url|source|number|amount|"
        r"company|organi[sz]ation|title|author|reporter|outlet|country|state|time|year|month|day|"
        r"percentage|website|email|phone|contact|figure|quote|xx+|specific|current)\b[^\]\n]{0,40}"
        r"\]|\[\s*\]|(?-i:\bX{2,}\b|\$X|XXX-|\bXYZ\b)|lorem ipsum", re.I),
    "markdown": re.compile(r"\*\*|__|^#{1,6}\s", re.M),
    # the prompt's scaffolding leaking into the body
    "prompt_echo": re.compile(r"^\W*(?:title|headline|body|main content)\s*[:：]", re.I | re.M),
    # the paraphrase instruction leaking (checked on originals too: must be absent)
    "para_meta": re.compile(r"paraphras\w*|\b(?:rephrased|reworded|rewritten) version\b|"
                            r"\bprovided text\b|human-centric (?:version|paraphrase|rewrite)",
                            re.I),
}
_TITLE_LABEL = re.compile(
    r"^\W*(?:fake|true|real|satire|satirical|fictional|parody|hoax)(?: news)?(?: alert| article|"
    r" story)?\s*[:：\-–—|]|\((?:fake|true|real|satire|satirical|parody|fictional|fiction)"
    r"(?: news)?\)", re.I)


def audit(title: str, body: str) -> list[str]:
    text = f"{title}\n{body}"
    hits = [k for k, p in SIGNALS.items() if p.search(text)]
    if _TITLE_LABEL.search(title):
        hits.append("title_label")
    return hits


# ------------------------------------------------------------------ paraphrase output
_PARA_LEAD = re.compile(r"^\s*(?:sure|certainly|of course|here(?:['’]s| is)|below is)"
                        r"[^\n]{0,160}?(?:[:：]|paraphras[^\n]{0,80}?[.!])\s*\n", re.I)
_PARA_HEADING = re.compile(r"^\W*(?:paraphrased|human-centric|revised|rewritten|reworded)"
                           r"(?: (?:version|text|article))?\W*$", re.I)
_PARA_META = re.compile(
    r"^\W*(?:i(?:'ve| have)?\s+(?:also\s+)?(?:used|made|added|changed|kept|tried|rephrased|"
    r"rewritten|reworded|maintained|removed|incorporated|aimed|focused|preserved|simplified|"
    r"broken|condensed|adopted|retained|avoided)|in this (?:paraphrased |rewritten |revised )?"
    r"version|(?:key |main )?changes(?: made)?\b|note\b|this (?:paraphrased|rewritten|revised) "
    r"(?:version|text)|the (?:paraphrased|rewritten|revised) (?:version|text)|"
    r"let me know|i hope this)", re.I)


def _strip_para_meta(t: str) -> str:
    paras = re.split(r"\n\s*\n", t)
    while len(paras) > 1:
        p = paras[-1].strip()
        if not p or _RULE.match(p) or _PARA_META.match(p):
            paras.pop(); continue
        if _BULLET.match(p) and len(paras) >= 2 and _PARA_META.match(paras[-2].strip()):
            paras.pop(); continue
        break
    while len(paras) > 1 and _PARA_HEADING.match(paras[0].strip()):
        paras.pop(0)
    return "\n\n".join(paras).strip()


def parse_para(raw: str, title: str, orig_body: str) -> tuple[str, str]:
    """Paraphrased body (cleaned) and a status: ok | refusal | length_<r> | signal:<k>."""
    t = _THINK.sub("", raw).strip()
    mb = _BODY.search(t)
    if mb and mb.start() < 400:
        t = t[mb.end():]
    else:
        mt = _TITLE.search(t)
        if mt and mt.start() < 200:
            t = t[mt.end():]
        t = _PARA_LEAD.sub("", t, count=1)
    t = _strip_para_meta(t.strip())
    t = t.strip().strip('"“”').strip()
    t, _, _ = clean_article(t)
    t = t.strip().strip('"“”').strip()
    if REFUSAL.search(t[:300]) and len(t.split()) < 120:
        return "", "refusal"
    ratio = len(t.split()) / max(1, len(orig_body.split()))
    if not 0.5 <= ratio <= 1.6:
        return "", f"length_{ratio:.2f}"
    hits = audit(title, t)
    if hits:
        return "", "signal:" + ",".join(hits)
    return t, "ok"


_NONLATIN = re.compile(r"[Ѐ-ӿ؀-ۿऀ-ॿ぀-ヿ㐀-䶿一-鿿가-힯]")


def nonlatin_frac(s: str) -> float:
    return len(_NONLATIN.findall(s)) / max(1, len(s))


def norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()

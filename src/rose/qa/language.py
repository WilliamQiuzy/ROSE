from __future__ import annotations

import re


def clean(question):
    text = " ".join(question.lower().strip("?. ").split())
    return re.sub("\\b(?:trun|turining|tunring|turing)\\b", "turn", text)


def reference(question):
    """What evidence is relevant? No access to option values or graph axes."""
    q = clean(question)
    if re.search("\\b(how many|how often|number of|count)\\b", q):
        return "count"
    if re.search(
        "\\b(camera|viewer|camera wearer|cameraman) (?:is |was )?(?:moving|move|turn|pann|rotat|go|travell)",
        q,
    ):
        return "camera"
    if re.search(
        "\\b(own (?:views?|perspectives?|point)|from (?!(?:the )?(?:camera|viewer)\\b)[^,?]+? perspectives?|its left|its right|their left|their right|backwards?|forwards?)\\b",
        q,
    ):
        return "body"
    if re.search(
        "\\b(turn\\w*|spin\\w*|rotat\\w*|(?:counter[ -]?)?clockwise|fac(?:e|es|ing)|flip\\w*|revol\\w*)\\b",
        q,
    ):
        return "rotation"
    if re.search(
        "\\b(closer|approach\\w*|further|farther|away from (?:the )?(?:camera|viewer)|towards? (?:the )?(?:camera|viewer))\\b",
        q,
    ):
        return "depth"
    if re.search(
        "(?:respect to|relative to|compared to) (?!(?:the )?(?:camera|viewer)\\b)\\w+|\\b(uphill|downhill|incline|ramp|slope)\\b",
        q,
    ):
        return "relative"
    if re.search(
        "\\b(throw\\w*|hit\\w*|kick\\w*|lift\\w*|put\\w*|pick\\w*|plac\\w*|toss\\w*|touc\\w*|hand\\w*|swip\\w*)\\b",
        q,
    ):
        return "action"
    if re.search(
        "\\b(mov\\w*|walk\\w*|travel\\w*|run\\w*|towards?|direction|which way)\\b", q
    ):
        return "travel"
    return "other"


def target(question):
    """Conservative English noun phrase. Keep descriptive colors and role modifiers."""
    q = clean(question)
    q = re.sub(
        "^(?:at (?:the )?(?:start|end|beginning) of (?:the )?(?:video|clip)|from [^,]+? perspective)\\s*,\\s*",
        "",
        q,
    )
    q = re.sub(
        "^how many (?:times|(?:clockwise |counter[- ]?clockwise )?(?:spins|steps|turns|rotations|rounds|flips|jumps|laps)) (?:do|did|does|dose|are|is|was|were) ",
        "",
        q,
    )
    q = re.sub("^how many ", "", q)
    q = re.sub(
        "^(?:(?:in |to |towards? )?(?:what|which) (?:direction|way|side) |how )?(?:is|are|was|were|do|did|does|dose|has|have|will|can) ",
        "",
        q,
    )
    q = re.sub("^(?:what|which) ", "", q)
    if re.search(
        "\\b(?:person|worker|man|woman|girl|boy|he|she) (?:moving|move|moved|put|place|placed|pick up|lift|throw|hit|toss|tossing|throwing) (?:the |a )",
        q,
    ):
        return ""
    q = re.sub("^(?:the|a|an|these|those) ", "", q)
    q = re.split(
        "\\s+(?:is|are|was|were|does|do|did|has|have|not|got|being|that|take|crawl\\w*|dribbl\\w*|somersault\\w*|move\\w*|moving|walk(?:s|ing|ed)?|run(?:s|ning)?|travel\\w*|turn\\w*|rotat\\w*|spinn?\\w*|jump\\w*|go(?!-)|goes|going|come|coming|swim\\w*|flying|fly|drives?|driving|rides?|riding|facing|face\\w*|towards?|away|getting|closer|further|farther|clockwise|counter\\w*|approach\\w*|flip\\w*|throw\\w*|hit\\w*|kick\\w*|lift\\w*|put|pick\\w*|plac\\w*|toss\\w*|touch\\w*|swip\\w*|fall\\w*|rolling|rolls?|from|during|before|after)\\b",
        q,
        maxsplit=1,
    )[0]
    q = re.sub("^(?:the|a|an|these|those) ", "", q).strip(" ,")
    if len(q.split()) > 10 or re.match(
        "^(?:the|a|an|do|did|does|for|he|she|they|it|camera|viewer|from|how|what|which|to|in|at|on|of|when|where|who|is|are)\\b",
        q,
    ):
        return ""
    return q

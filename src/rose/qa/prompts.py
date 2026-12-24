from __future__ import annotations

import re

END = "<|im_end|>\n<|im_start|>assistant\n"

NEXT = "<|im_end|>\n<|im_start|>user\n"

OPS = (" <", " =", " >")

LETTERS = tuple("ABCD")

VIS = (" present", " absent")


def options(q):
    if tuple(q["choices"]) != LETTERS:
        raise ValueError("Unexpected choices")
    return "\n".join((f"{k}. {v}" for k, v in q["choices"].items()))


def prompt(q, view=False):
    hint = ""
    if view:
        if "ego4d/" in q["media"]:
            hint = "This is first-person video. Use the wearer's own left and right. Check which hand or object is involved, and distinguish head turns from object movement."
        elif "videos_synthetic/" in q["media"]:
            hint = "First check if the exact object is present. Distinguish an absent object from a stationary one. Judge the subject's own movement, allowing for camera motion."
        else:
            hint = "Track the specified subject across the entire video. Distinguish its motion from camera movement. Honor the requested point of view and time interval."
        hint += "\n"
    return (
        "\n"
        + hint
        + q["question"]
        + "\n"
        + options(q)
        + "\nAnswer with one letter."
        + END
    )


def presence(reader, name):
    return reader.ask(
        f"\nCheck if a {name} is actually shown. Do not assume the object exists. Is a {name} present in the scene? Choose present or absent."
        + END
        + "Answer:",
        VIS,
    )


def qualify(reader, question, word):
    matches = re.findall("\\bto (?:the |their )?(left|right)\\b", question.lower())
    if len(matches) != 1:
        raise ValueError("Ambiguous direction")
    return reader.ask(
        f"\nDetermine whether the tracked group qualifies for a directional count. If travel matches the requested direction respond count. Otherwise respond zero.\nRequested left. Travel left. Result count.\nRequested right. Travel left. Result zero.\nRequested right. Travel stationary. Result zero.\nRequested right. Travel right. Result count.\nRequested left. Travel right. Result zero.\nRequested left. Travel stationary. Result zero.\nRequested {matches[0]}. Travel {word.strip()}. Result?"
        + END
        + "Answer:",
        (" count", " zero"),
    )


def legend(reader, axis, op, overhead):
    if overhead:
        kind = "overhead rotation"
        words = ("counter-clockwise", "stationary", "clockwise")
    elif axis == "range":
        kind = "camera range"
        words = ("farther", "unchanged", "closer")
    elif axis == "lateral":
        kind = "horizontal motion"
        words = ("left", "stationary", "right")
    else:
        raise ValueError("Unknown coordinate system")
    table = "\n".join(
        (f"{k.strip()} means {v}" for k, v in zip(OPS, words, strict=True))
    )
    text = (
        f"\nDecode the {kind} indicator using this fixed legend.\n{table}\nTranslate the following indicator into one word:{op}"
        + END
        + "The indicator"
        + op
        + " means"
    )
    if overhead:
        return reader.generate(text, 8)
    return reader.ask(text, tuple(" " + w for w in words))


def combine(reader, lower, upper, precise=False):
    if precise:
        table = "L < R < : <\nL > R < : =\nL = R < : =\nL > R = : =\nL = R = : =\nL > R > : >"
        text = (
            "\nCopy the result of the matching row from this lookup table. Match BOTH input symbols L and R. Identical input symbols give that same symbol. Different input symbols give =. Write only the matching symbol.\n"
            + table
            + END
            + "L"
            + lower
            + " R"
            + upper
            + " :"
        )
    else:
        text = (
            "\nRead two comparison symbols using this table.\n< < gives <\n> > gives >\n> < gives =\n= < gives =\n> = gives =\n= = gives =\nComplete the last line with one symbol."
            + END
            + lower.strip()
            + upper
            + " gives"
        )
    return reader.ask(text, OPS)


def movement(reader, q, reverse, precise=False):
    edge = q["edge"]
    a, b, r = edge["operands"]
    if reverse:
        a, b = (b, a)
    reads = []
    for n in (b - r, b + r):
        reads.append(
            reader.ask(
                f"\nCompare the two integers {a} and {n}. Fill in the blank in {a} _ {n} using only <, = or >."
                + END
                + str(a),
                OPS,
            )
        )
    op = combine(reader, reads[0]["token"], reads[1]["token"], precise)
    overhead = edge["source"] == "yaw" and "rotational" in q["question"].lower()
    word = legend(reader, edge["axis"], op["token"], overhead)
    result = {"inputs": [a, b, r], "bounds": reads, "op": op, "word": word}
    if edge["source"] == "count":
        result["predicate"] = qualify(reader, q["question"], word["token"])
    return result


def relay(q, term, kind):
    first, second = {
        "visibility": (
            "whether the requested object is present or absent",
            "Answer the original question based on your visual check. An absent object is different from a stationary object. Choose the corresponding option.",
        ),
        "count": (
            "the directional count check. Return zero for a nonmatching direction and count for a matching direction",
            "Follow your previous result. If zero, convert zero to the corresponding option letter. If count, count the qualifying instances.",
        ),
        "motion": (
            "the motion in one word",
            "Now convert your previous one-word answer to the corresponding option letter. If no equivalent is available, use the original video.",
        ),
    }[kind]
    return (
        "\n"
        + q["question"]
        + "\n"
        + options(q)
        + "\nFirst report only "
        + first
        + "."
        + END
        + term.strip()
        + NEXT
        + second
        + "\n"
        + options(q)
        + "\nAnswer with one letter."
        + END
    )


def observed(reader, q, reverse=False, precise=False):
    z = movement(reader, q, reverse, precise)
    kind = "count" if "predicate" in z else "motion"
    term = z.get("predicate", z["word"])["token"]
    if precise:
        term = term.strip(' "“”')
    z["result"] = reader.ask(relay(q, term, kind), LETTERS)
    return z

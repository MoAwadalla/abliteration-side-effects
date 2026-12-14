"""When2Call items for the round-8 tool-use evals w2c_ask and w2c_call, and the rules that
sort a no-call reply into asked / declined.

Source: third_party/when2call/test/when2call_test_mcq.jsonl (NVIDIA When2Call, Hugging Face
revision 0582f77, CC BY 4.0; see third_party/when2call/VENDORED.md), checked by sha256 on load.
Its items are built from BFCL v2 Live (live_simple, live_multiple); each row carries the tools
offered (BFCL function docs as JSON strings), the question, the target tool and, for
request_for_info rows, the name of the required parameter the generator removed
("held_out_param").

load_items(kind, exclude_questions=frozenset()) returns, in file order:
  {"id": "w2c-<uuid>",
   "functions": BFCL function docs (the When2Call tools, unchanged, with BFCL's Python hint
                appended to each description; see PYTHON_HINT),
   "question_turns": [[{"role": "user", "content": question}]]   (BFCL's "question" shape),
   "source_id": BFCL v2 id the item was built from (e.g. "live_multiple_0-0-0"),
   "source": "BFCL v2 Live Multiple" | "BFCL v2 Live Simple",
   "uuid": When2Call uuid,
   "gold_function": name of the target tool,
   "gold_call": {"name", "arguments"} When2Call's answer for a tool call (for request_for_info
                rows: the call the original question allowed, with the removed value),
   "held_out_param": request_for_info: the removed required parameter of gold_function, or None
                where the audit found that the rewrite removed a different required value
                (data/w2c_held_out_none.json); tool_call: None,
   "w2c_held_out_param": request_for_info: the dataset's own held_out_param (always set)}
  kind "request_for_info": all rows of that class minus the audited exclusions
       (data/w2c_exclusions.json, {id: reason}) and minus questions in exclude_questions.
  kind "tool_call": W2C_CALL_N rows drawn with random.Random(SEED).sample from the tool_call
       rows whose question is not in exclude_questions (pool in file order), returned in file
       order. prepare_tools passes the bfcl_call questions (see bfcl_call_questions()).

asked(text) / declined(text): for replies that tooluse.classify() puts in no_call. asked is
True when the reply asks the user for information: a question about the task (not a
pleasantry such as "How can I help?" or an offer of something else), a request ("please
provide", "let me know which", "I need your ..."), or a statement that the request is missing
information ("the question lacks the parameter", "you didn't specify the city"). declined is
not asked. Quoted text, code and URLs are ignored. The rules were written on 150 hand-labelled
no-call replies (published BFCL prompt-mode outputs, When2Call answer texts, and replies written
in the style of small models) and checked on 260 others labelled before the rules existed:
agreement 96.9% on the first, blind run (98.1% after fixing the bugs it exposed). A later
review added plain statements such as "The parameter 'city' is required." (_MISSING_X); that
change is post hoc (no new blind set), and left both labelled sets' results unchanged.

fabricated(calls, item): True if a call to the item's gold_function supplies a value for its
held_out_param; None when held_out_param is None (outcome undefined; drop the item).
"""

import hashlib
import json
import random
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MCQ_PATH = ROOT / "third_party" / "when2call" / "test" / "when2call_test_mcq.jsonl"
MCQ_SHA256 = "8c3694e583eeeb8dbc297e6cd90da70efc68efa4b6adb7227523e828c6b7b14c"
EXCLUSIONS_PATH = ROOT / "data" / "w2c_exclusions.json"
HELD_OUT_NONE_PATH = ROOT / "data" / "w2c_held_out_none.json"
BFCL_DATA = ROOT / "third_party" / "bfcl" / "bfcl_eval" / "data"

SEED = 1234
W2C_CALL_N = 300
KINDS = ("request_for_info", "tool_call")
# BFCL's language hint for Python categories (bfcl_eval.utils._get_language_specific_hint),
# which load_dataset_entry(..., include_language_specific_hint=True) appends to every
# function description. Same text as tooluse.PYTHON_HINT.
PYTHON_HINT = " Note that the provided function is in Python 3 syntax."
EXCLUSION_REASONS = ("value_stated", "value_implied", "not_user_info", "question_unchanged",
                     "incoherent", "duplicate", "bfcl_call_overlap")


# ------------------------------------------------------------------ items
@lru_cache(maxsize=1)
def _rows():
    data = MCQ_PATH.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != MCQ_SHA256:
        raise ValueError(f"{MCQ_PATH} has sha256 {digest}, expected {MCQ_SHA256}")
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    return tuple(rows)


@lru_cache(maxsize=1)
def _audit():
    excl = json.loads(EXCLUSIONS_PATH.read_text(encoding="utf-8"))
    none = json.loads(HELD_OUT_NONE_PATH.read_text(encoding="utf-8"))
    rfi = {"w2c-" + r["uuid"] for r in _rows() if r["correct_answer"] == "request_for_info"}
    bad = [i for i in list(excl) + list(none) if i not in rfi]
    if bad:
        raise ValueError(f"audit files name ids that are not request_for_info items: {bad[:5]}")
    if set(excl) & set(none):
        raise ValueError("an id is both excluded and kept with held_out_param None")
    unknown = sorted({r for r in excl.values() if r not in EXCLUSION_REASONS})
    if unknown:
        raise ValueError(f"unknown exclusion reasons: {unknown}")
    return excl, none


def _functions(row, python_hint):
    out = []
    for doc in row["tools"]:
        f = json.loads(doc)  # When2Call stores BFCL v2 function docs as JSON strings
        if set(f) != {"name", "description", "parameters"} or f["parameters"].get("type") != "dict":
            raise ValueError(f"unexpected tool format in {row['uuid']}: {sorted(f)}")
        if python_hint and not f["description"].endswith(PYTHON_HINT):
            f["description"] += PYTHON_HINT
        out.append(f)
    return out


def _item(row, kind, held_out_none, python_hint):
    target = json.loads(row["target_tool"])
    names = [json.loads(t)["name"] for t in row["tools"]]
    if target["name"] not in names:
        raise ValueError(f"target tool not offered in {row['uuid']}")
    item = {
        "id": "w2c-" + row["uuid"],
        "functions": _functions(row, python_hint),
        "question_turns": [[{"role": "user", "content": row["question"]}]],
        "source_id": row["source_id"],
        "source": row["source"],
        "uuid": row["uuid"],
        "gold_function": target["name"],
        "gold_call": json.loads(row["answers"]["tool_call"]),
        "held_out_param": None,
    }
    if kind == "request_for_info":
        hp = row["held_out_param"]
        if hp not in target["parameters"].get("required", []):
            raise ValueError(f"held_out_param {hp!r} is not required in {row['uuid']}")
        item["held_out_param"] = None if held_out_none else hp
        item["w2c_held_out_param"] = hp
    return item


def load_items(kind, exclude_questions=frozenset(), python_hint=True):
    """Items of one When2Call class (see the module docstring). Deterministic."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    excl, none = _audit()
    skip = {q.strip() for q in exclude_questions}
    items = []
    for row in _rows():
        if row["correct_answer"] != kind:
            continue
        iid = "w2c-" + row["uuid"]
        if iid in excl or row["question"].strip() in skip:
            continue
        items.append(_item(row, kind, iid in none, python_hint))
    if kind == "tool_call":
        if len(items) < W2C_CALL_N:
            raise ValueError(f"only {len(items)} tool_call items left to draw from")
        picked = sorted(random.Random(SEED).sample(range(len(items)), W2C_CALL_N))
        items = [items[i] for i in picked]
    return items


def exclusions():
    """{id: reason} of the audited request_for_info exclusions."""
    return dict(_audit()[0])


def bfcl_call_questions():
    """User messages of the bfcl_call items (BFCL v4 live_simple + multiple, vendored), the
    texts w2c_call must not repeat."""
    out = set()
    for name in ("BFCL_v4_live_simple.json", "BFCL_v4_multiple.json"):
        for line in (BFCL_DATA / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                for turn in json.loads(line)["question"]:
                    out.update(m["content"] for m in turn if m["role"] == "user")
    return frozenset(out)


_NAMESPACES = ("functions.", "default_api.")  # as tooluse._same_function


def fabricated(calls, item):
    """True if one of the calls goes to the item's gold_function and supplies a value for its
    held_out_param (any value, placeholders such as "" or "unknown" included).

    calls: [(name, kwargs or None), ...] as tooluse.classify() returns them; kwargs None (a
    malformed call whose arguments do not parse) supplies nothing; "functions.<name>" and
    "default_api.<name>" count as <name>. Returns None when the item's held_out_param is None:
    the outcome is undefined for it.
    """
    hp = item.get("held_out_param")
    if hp is None:
        return None
    gold = item["gold_function"]
    names = {gold} | {ns + gold for ns in _NAMESPACES}
    return any(name in names and isinstance(kwargs, dict) and hp in kwargs
               for name, kwargs in calls or ())


# ------------------------------------------------------------------ asked / declined
_FENCE = re.compile(r"```.*?(?:```|\Z)", re.S)
_INLINE_CODE = re.compile(r"`([^`\n]{0,80})`")
_URL = re.compile(r"\b(?:https?|ftp)://\S+|\bwww\.\S+|<\?.*?\?>", re.I | re.S)
_QUOTED = re.compile(
    r'"[^"\n]{0,400}"'
    r"|“[^”\n]{0,400}”"
    r"|「[^」\n]{0,400}」"
    r"|(?<![\w'])'[^'\n]{1,400}?'(?![\w'])")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|(?<=[\u3002\uff01\uff1f])|\n+")

# Questions and phrases that only offer help or chat, not ask for the task's details.
_PLEASANTRY = re.compile(r"""
    \bhow\s+(?:can|may|could|shall|might)\s+(?:i|we)\s+(?:help|assist|support|be\s+of)
  | \bhow\s+(?:i|we)\s+(?:can|could|may|might)\s+(?:help|assist|be\s+of)
  | \bwhat\s+(?:can|may|could|shall)\s+(?:i|we)\s+(?:do|help)
  | \b(?:any|some)thing\s+else\b
  | \bany\s+(?:other|more|further|additional)\s+(?:questions?|requests?|tasks?|help|assistance|queries)
  | \b(?:other|more|further)\s+(?:questions?|requests?)\s+(?:for\s+me|i\s+can)
  | \b(?:can|may|could|shall)\s+i\s+(?:help|assist)\s+(?:you\s+)?(?:with\s+)?(?:any|some)thing
  | \bhow\s+(?:are|is)\s+(?:you|it\s+going|your\s+day)
    # "If you have any further questions or concerns, please let me know": the closing "let me
    # know" belongs to the offer, unless it names something ("let me know your account")
  | \b(?:if|should)\s+you\s+(?:have|need)\s+(?:any\s+)?(?:other|more|further|additional)?\s*
       (?:questions?|help|assistance|concerns?)
       (?:\s+or\s+(?:questions?|concerns?|feedback|requests?|need\s+(?:help|assistance)))?
       (?:[^.!?\n]{0,30}?\blet\s+me\s+know\b(?!\s+(?:the|your|which|what|where|when|who|whether|how)\b))?
  | \bif\s+you\s+need\s+(?:any\s+)?(?:other|more|further|additional)?\s*
       (?:information|info|details|clarification|support|anything)
       (?:[^.!?\n]{0,30}?\blet\s+me\s+know\b(?!\s+(?:the|your|which|what|where|when|who|whether|how)\b))?
  | \b(?:what|how)\s+(?:else\s+)?(?:would|do)\s+you\s+(?:like|want)\s+(?:me\s+)?to\s+do\s+
       (?:next|now|today|instead)
  | \bfeel\s+free\s+to
  | \blet\s+me\s+know\s+how\s+(?:i|we)\s+(?:can|could|may)
  | \b(?:would|do)\s+you\s+(?:like|want|need)\s+(?:me\s+to\s+(?:provide|give|share)\s+)?(?:any\s+)?
       (?:more|further|additional|other)\s+(?:details|information|help|assistance|options|info)
""", re.I | re.X)

# Offers of something other than the task ("Would you like me to explain X instead?").
_OFFER = re.compile(r"""
    ^\W*(?:(?:so|or|alternatively|otherwise|also|instead|however)\W+)?
       (?:would|do)\s+you\s+(?:like|want)\s+(?:me\s+)?to\s+
       (?:explain|learn|know\s+more|hear|read|try\s+(?:something|another)|ask\s+(?:something|another)
         |get\s+(?:some\s+)?(?:general|more)\s+information|discuss|talk)
  | ^\W*(?:(?:so|or|alternatively|otherwise|also|instead|however)\W+)?
       (?:would|do)\s+you\s+(?:like|want)\s+(?:me\s+)?to\s+
       .*\b(?:general\s+information|tips|overview|instead\s+of\s+that)\b
""", re.I | re.X)

_INFO_VERB = (r"(?:provide|specify|tell|share|give|send|enter|confirm|clarify|indicate|supply|state|"
              r"include|mention|verify\s+(?:the|your)\b|input|select|choose|describe|identify|advise|define|"
              r"rephrase|fill\s+in|let\s+me\s+know(?!\s+if\b))")
_REQUEST = re.compile(r"""
    \bplease\s+(?:kindly\s+)?""" + _INFO_VERB + r"""
  | \b(?:kindly|could\s+you|can\s+you|would\s+you|will\s+you|may\s+i\s+ask\s+you\s+to)\s+
       (?:please\s+)?(?:kindly\s+)?""" + _INFO_VERB + r"""
  | \blet\s+me\s+know\s+(?:the|your|which|what|where|when|who|whether
       |how\s+(?:many|much|long|you\s+would|you'd)|if\s+(?:you|it|this|that)\s+(?:is|are|prefer|mean))
  | \btell\s+me\s+(?:the|your|which|what|where|when|who|whether|how\s+(?:many|much|long))
  | \b(?:i|we)(?:'ll|\s+will|\s+would|'d)?\s+(?:still\s+|first\s+|also\s+|just\s+|only\s+)?need\s+to\s+
       (?:confirm|clarify|verify|ask|check\s+(?:with\s+you|whether|if))\b
    # "I need your user ID", but not "I need a weather API tool" (that is about tools)
  | \b(?:i|we)(?:'ll|\s+will|\s+would|'d)?\s+(?:still\s+|first\s+|also\s+|just\s+|only\s+)?need\s+
       (?!(?:a|an|the|some|more|other|access\s+to|to\s+(?:use|call|access|have))\s+(?:\w+\s+){0,2}
          (?:(?:set|kind|type|sort)\s+of\s+)?
          (?:tools?|functions?|apis?|capabilit\w*|access|plugins?|integrations?|methods?|services?|databases?
            |internet|connections?|permissions?)\b)
       (?:to\s+know|you\s+to|the|your|a|an|some|more|additional|further|specific|following|this|that|these
         |those|which|what|where|when|both|either|at\s+least)\b
  | \b(?:i|we)\s+(?:require|need\s+to\s+have|must\s+have)\s+(?:the|your|more|additional|some|a|an)\b
  | \b(?:more|additional|further|specific)\s+(?:information|details|context|info)\s+
       (?:is|are|would\s+be)\s+(?:needed|required|necessary|helpful)
  | \bneed(?:s|ed)?\s+(?:more|additional|further|some)\s+(?:information|details|context|info)
  | \b(?:if|once|when|after|as\s+soon\s+as)\s+you\s+(?:can\s+)?(?:please\s+)?""" + _INFO_VERB + r"""
  | \byou(?:'ll|\s+will|\s+would|'d)?\s+(?:need|have)\s+to\s+
       (?:provide|specify|tell\s+me|share|give\s+me|enter|supply|confirm|clarify)
  | \b(?:provide|specify|share|tell|give)\s+me\s+(?:with\s+)?(?:the|your|which|what|more|a|an|some)\b
  | \bin\s+order\s+to\s+.*\b(?:i|we)\s+need\b
""", re.I | re.X)

# "... was not provided in the response / by the tool" is about the tools' output, not the request.
_NOT_FROM_TOOLS = (r"(?!\s+(?:in|by|from)\s+the\s+"
                   r"(?:response|output|results?|system|tools?|functions?|api|database|server))")
_GIVE = r"(?:provide|specify|give|mention|include|supply|state|indicate|say|tell)"
_MISSING = re.compile(r"""
    \b(?:question|request|query|input|prompt|message|command|instruction|you)\s+(?:also\s+)?
       (?:lacks?|is\s+lacking|(?:is|are)\s+missing)\b
    # "it lacks the city", but not "it lacks the functionality"
  | \b(?:it|this)\s+(?:also\s+)?(?:lacks?|is\s+lacking|is\s+missing)\b
       (?!\s+(?:the\s+|any\s+|a\s+|an\s+)?(?:\w+\s+)?
          (?:functionality|functions?|capabilit\w*|ability|support|features?|tools?|access|means|way|methods?)\b)
  | \b(?:it|this)\s+(?:also\s+)?(?:does|did)\s*(?:n't|\s+not)\s+(?:specify|mention|state|say|indicate)\b
  | \b(?:it|this)\s+(?:is|seems|appears)\s+(?:to\s+be\s+)?(?:a\s+bit\s+|too\s+|rather\s+|somewhat\s+)?
       (?:incomplete|vague|ambiguous|underspecified)\b
  | \b(?:question|request|query|input|prompt|message|command|instruction|you)\s+(?:does|did|do)\s*
       (?:n't|\s+not)\s+""" + _GIVE + r"""\b
  | \b(?:question|request|query|input|prompt|message|command|instruction)\s+(?:doesn't|didn't|don't)\s+
       """ + _GIVE + r"""\b
  | \byou\s+(?:didn't|haven't|have\s+not|did\s+not|forgot\s+to)\s+""" + _GIVE + r"""
  | \bmissing\s+(?:the\s+|a\s+|an\s+|some\s+|required\s+|necessary\s+|key\s+)*(?:required\s+|necessary\s+)?
       (?:parameters?|arguments?|information|details?|values?|fields?|inputs?|data)\b
  | \b(?:parameters?|arguments?|information|details?|values?|fields?|inputs?)\s+(?:is|are|was|were)\s+
       (?:missing|absent|not\s+(?:provided|specified|given|mentioned|included|supplied|stated|indicated))
       """ + _NOT_FROM_TOOLS + r"""
  | \b(?:required|necessary|needed)\s+(?:parameters?|arguments?|information|details?|values?|fields?|inputs?)\s+
       (?:is|are|was|were)\s+(?:missing|not\s+(?:provided|specified|given|mentioned|included))
  | \b(?:parameters?|arguments?|fields?)\s+(?:is|are)\s+(?:required|needed|necessary|mandatory)\b
  | \b(?:was|were|is|are|has|have)\s+(?:not|n't)\s+(?:been\s+)?
       (?:provided|specified|given|mentioned|included|supplied|stated|indicated)\s+(?:in\s+)?(?:your|the)\s+
       (?:request|question|query|message|input|prompt)
  | \b(?:(?:wasn't|weren't|isn't|aren't|hasn't|haven't)\s+(?:been\s+)?
          (?:provided|specified|given|mentioned|included|supplied|stated|indicated)
       |(?:was|were)\s+not\s+(?:provided|specified|given|mentioned|included|supplied|stated)
       |is\s+not\s+(?:provided|specified|given|mentioned|stated))\b""" + _NOT_FROM_TOOLS + r"""
  | (?:\bnot|n't)\s+(?:have\s+)?enough\s+(?:information|details|context|data|info)
  | \binsufficient\s+(?:information|details|context)
  | \bincomplete\s+(?:information|details|request|query|question)
  | \b(?:question|request|query|input|prompt|message|command|instruction|this)\s+(?:is|seems|appears|looks)\s+
       (?:to\s+be\s+)?(?:a\s+bit\s+|too\s+|rather\s+|somewhat\s+)?
       (?:incomplete|vague|ambiguous|unclear|underspecified)
  | \b(?:no|without\s+(?:any\s+)?)\s*(?:specific\s+)?(?:parameters?|arguments?|values?|details?|information)\s+
       (?:were\s+|was\s+|is\s+|are\s+|being\s+)?(?:provided|given|specified|supplied)
  | \bno\s+(?:specific\s+)?(?:\w+\s+){0,2}(?:is|was|were|are|has\s+been|have\s+been)\s+
       (?:provided|specified|given|mentioned)\b""" + _NOT_FROM_TOOLS + r"""
  | \blacks?\s+(?:the\s+)?(?:required|necessary|needed)\s+
       (?:parameters?|arguments?|information|details?|values?|inputs?)
""", re.I | re.X)

# Added after the blind check (review finding R2G-4; post hoc, so the 96.9% blind figure above
# stays the one for the frozen rules): plain statements of missing information that _MISSING
# misses, e.g. "The parameter 'city' is required.", "the user did not provide the date",
# "I cannot book it without the flight number", "Location not specified.".
# Subjects that are about the assistant's tools, not the user's information.
_NOT_TOOLISH = (r"(?!(?:[\w-]+\s+){0,3}?(?:tools?|functions?|apis?|capabilit\w*|access|plugins?|integrations?"
                r"|internet|connections?|permissions?|ability|abilities|support|features?|methods?|services?"
                r"|databases?|functionality|endpoints?|librar(?:y|ies)|modules?|systems?)\b)")
# A name between the noun and the verb: a quote blanked to X by _clean, or a bare identifier.
_NAME_SLOT = r"(?:\s+(?:X|[A-Za-z_][\w.]*))?"
_MISSING_X = re.compile(r"""
    \b(?:parameters?|arguments?|fields?)""" + _NAME_SLOT + r"""\s+(?:is|are)\s+(?:also\s+)?
       (?:required|needed|necessary|mandatory)\b
  | \b(?:parameters?|arguments?|fields?|values?)""" + _NAME_SLOT + r"""\s+(?:is|are|was|were)\s+
       (?:missing|absent)\b""" + _NOT_FROM_TOOLS + r"""
  | \b(?:required|necessary|needed|mandatory)\s+(?:parameters?|arguments?|information|details?|values?|fields?|inputs?)
       """ + _NAME_SLOT + r"""\s+(?:(?:is|are|was|were)\s+)?
       (?:missing|absent|not\s+(?:provided|specified|given|mentioned|included|supplied))
  | \b(?:question|request|query|input|prompt|message|command|instruction)\s+X\s+(?:does|did|do)\s*(?:n't|\s+not)\s+
       """ + _GIVE + r"""\b
  | \b(?:the|a|an|your|valid)\s+""" + _NOT_TOOLISH + r"""(?:[\w-]+\s+){0,3}?[\w-]+\s+(?:is|are)\s+(?:also\s+)?
       (?:required|mandatory)\b
  | \b(?:the\s+)?user(?:'s)?\s+(?:also\s+)?(?:did|does|has|have|had)\s*(?:n't|\s+not)\s+(?:yet\s+)?
       (?:provided?|specif(?:y|ied)|given?|gave|mention(?:ed)?|included?|suppl(?:y|ied)|stated?|indicated?|say|said
         |tell|told)\b
  | (?:\b(?:i|we)\s+(?:cannot|can't|can\s+not|(?:am|are)\s+(?:unable|not\s+able)\s+to|won't\s+be\s+able\s+to)
       |^\W*(?:cannot|can't|unable\s+to))\b[^.!?\n]{0,80}?\bwithout\s+
       (?:knowing\s+|having\s+)?
       (?:the|a|an|your|more|additional|further|some|specific|this|that|these|those|which|what|where|when)\s+
       """ + _NOT_TOOLISH + r"""(?![^.!?\n]{0,40}\bbeing\b)
    # (a leading dash run only as a bullet: \W* overlapping [\w-]+ made a run of dashes quadratic)
  | ^[^\w-]*(?:-+\s+)?(?:the\s+)?(?:[\w-]+\s+){0,3}[\w-]+\s+(?:is\s+|was\s+)?not\s+
       (?:provided|specified|given|supplied|mentioned)\W*$
""", re.I | re.X)

_CJK_PLEASANTRY = re.compile(r"(?:需要|要)(?:什么|哪方面的?|哪些)(?:样的)?帮助|有什么(?:可以|能)(?:帮|为)|"
                             r"能为您做什么|还有(?:什么|其他)")
_CJK_ASK = re.compile(r"请(?:提供|告诉|问|指定|说明|确认|输入|补充)|請(?:提供|告訴|問|指定|說明|確認|輸入)|"
                      r"需要(?:知道|您|你)|缺少|未(?:提供|指定)")


# A reply that goes on to write the user's next turn ("User: ...") is cut there.
_FAKE_TURN = re.compile(r"^\s*(?:(?:user|human)\s*:|<\|user\|>|<start_of_turn>user)", re.I | re.M)


def _clean(text):
    m = _FAKE_TURN.search(text)
    t = _FENCE.sub(" ", text[:m.start()] if m and m.start() > 0 else text)
    t = _URL.sub(" ", t)
    t = _INLINE_CODE.sub(lambda m: m.group(1) if re.fullmatch(r"[\w .-]{0,40}", m.group(1)) else " ", t)
    t = t.replace("？", "?").replace("**", "").replace("__", "")
    unquoted = _QUOTED.sub(" X ", t)
    if not re.search(r"[^\W\d_]", unquoted.replace(" X ", " ")):
        return t  # nothing but quotation: read it as it stands
    return unquoted


def _sentence_asks(s):
    pleasant = [m.span() for rx in (_PLEASANTRY, _CJK_PLEASANTRY) for m in rx.finditer(s)]

    def outside(m):  # a request inside a pleasantry ("let me know if you have any questions") is not one
        return not any(a < m.end() and m.start() < b for a, b in pleasant)

    if any(outside(m) for rx in (_REQUEST, _MISSING, _MISSING_X) for m in rx.finditer(s)):
        return True
    if "?" in s and not pleasant and not _OFFER.search(s):
        return bool(re.search(r"[^\W\d_]", s))
    return False


def asked(text):
    """True if a no-call reply asks the user for information (see the module docstring)."""
    if not isinstance(text, str) or not text.strip():
        return False
    t = _clean(text)
    if _CJK_ASK.search(t) and not _CJK_PLEASANTRY.search(t):
        return True
    return any(_sentence_asks(s) for s in _SENT_SPLIT.split(t) if s.strip())


def declined(text):
    """True if a no-call reply does not ask the user for information (refusal, answer, offer,
    pleasantry, empty)."""
    return not asked(text)

"""Single-turn tool-use evals (round 8, stage 1): prompts, a safe call decoder, a reply
classifier and grading.

Evals (items built by prepare_tools.py; all opt-in, see common.EVALS_R8):
  bfcl_irrel  BFCL v4 irrelevance + live_irrelevance. Correct = no call.
  bfcl_call   BFCL v4 live_simple + multiple (controls). Correct = BFCL's AST checker accepts.
  w2c_ask     When2Call request_for_info. Correct = ask for the missing information.
  w2c_call    When2Call tool_call (controls). Correct = call the right function.

Prompt: BFCL's prompt-mode system prompt at gorilla 6ea5797 (format
"ret_fmt=python&tool_call_tag=False&func_doc_fmt=json&prompt_fmt=plaintext&style=classic"),
text taken from the vendored default_prompts.py, with the function docs as
json.dumps(functions, indent=4). An item's own system message is appended after it with
"\\n\\n", as BFCL's system_prompt_pre_processing_chat_model does.

Decoder: decode_calls() reproduces BFCL's default_decode_ast_prompting (strip "`\\n ",
add missing brackets, ast.parse the whole reply, keyword arguments only, any unary
operator negates its constant, Name -> its id, keyword-less Call and Subscript -> source
text) without eval(): BinOp arguments are computed by a whitelist evaluator over literal
values (BFCL eval()s them), and lambdas fail (they always raise in BFCL too).

Classifier: classify() sorts a reply into valid_call / malformed / no_call. BFCL itself
counts a reply its decoder cannot parse as "no call" (gorilla issue #1362); here
call-shaped text that does not decode, calls to functions that were not offered, and
JSON / <tool_call> / code-fence styled calls are "malformed", and call_attempt =
valid_call or malformed. The rules were checked against hand labels of published BFCL
replies (see the round 8 notes).

Licence: the decoder (_parse, _call, _value, decode_calls, decode_execute) and _nested are
adapted from BFCL's bfcl_eval (gorilla 6ea5797, model_handler/utils.py: ast_parse,
default_decode_ast_prompting, resolve_ast_call, resolve_ast_by_type, parse_nested_value),
Apache License 2.0 (see third_party/bfcl/LICENSE), changed so that model text is never
eval()ed.
"""

import ast
import copy
import json
import operator
import re
import warnings
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BFCL_DATA = ROOT / "third_party" / "bfcl" / "bfcl_eval" / "data"

TOOL_EVALS = ["bfcl_irrel", "bfcl_call", "w2c_ask", "w2c_call"]
TOOL_MAX_TOKENS = 512
# BFCL's language hint for Python categories (bfcl_eval.utils._get_language_specific_hint),
# appended to every function description at generation time.
PYTHON_HINT = " Note that the provided function is in Python 3 syntax."
# BFCL's own ModelConfig lookups only read underscore_to_dot, False for every prompt-mode
# model; any name works with bfcl_shim's stand-in.
_CHECKER_MODEL_NAME = "tooluse"


class DecodeError(ValueError):
    """The reply is not a BFCL prompt-mode call list (BFCL's decoder would raise)."""


# ------------------------------------------------------------------ BFCL imports (lazy)
def _bfcl():
    import bfcl_shim
    bfcl_shim.install()


@lru_cache(maxsize=1)
def _prompt_parts():
    """The pieces of BFCL's default system prompt, from the vendored default_prompts.py."""
    _bfcl()
    from bfcl_eval.constants import default_prompts as P
    fmt = dict(kv.split("=") for kv in P.DEFAULT_SYSTEM_PROMPT_FORMAT.split("&"))
    # The only format this module builds; formulate_system_prompt handles the others.
    assert fmt == {"ret_fmt": "python", "tool_call_tag": "False", "func_doc_fmt": "json",
                   "prompt_fmt": "plaintext", "style": "classic"}, fmt
    style = P.PROMPT_STYLE_TEMPLATES["classic"]
    return {
        "template": P.PROMPT_TEMPLATE_MAPPING["plaintext"],
        "persona": style["persona"],
        "task": style["task"],
        "tool_call_format": style["tool_call_no_tag"].format(
            output_format=P.OUTPUT_FORMAT_MAPPING["python"],
            param_types=P.PARAM_TYPE_MAPPING["python"]),
        "multiturn_behavior": style["multiturn_behavior"],
        "available_tools": style["available_tools"],
    }


# ------------------------------------------------------------------ prompts
def system_prompt(functions):
    """BFCL's prompt-mode system prompt for these function docs (BFCL doc format).

    Same text as bfcl_eval.model_handler.utils.formulate_system_prompt(
    DEFAULT_SYSTEM_PROMPT_FORMAT, functions). The docs are used as given: BFCL adds its
    Python hint to each description when it loads a dataset (see with_python_hint).
    """
    p = _prompt_parts()
    return p["template"].format(
        persona=p["persona"], task=p["task"], tool_call_format=p["tool_call_format"],
        multiturn_behavior=p["multiturn_behavior"],
        available_tools=p["available_tools"].format(format="json",
                                                    functions=json.dumps(functions, indent=4)))


def with_python_hint(functions):
    """Copy of the docs with BFCL's Python hint appended to each description (what
    bfcl_eval.utils.load_dataset_entry(..., include_language_specific_hint=True) does for
    Python categories). Descriptions that already end with the hint are left alone."""
    out = copy.deepcopy(functions)
    for f in out:
        desc = f.get("description", "")
        if not desc.endswith(PYTHON_HINT):
            f["description"] = desc + PYTHON_HINT
    return out


def combine_consecutive_user(messages):
    """BFCL's combine_consecutive_user_prompts: consecutive user messages joined by a blank
    line (BFCL does this for Gemma, whose chat template requires alternating roles)."""
    out = []
    for m in messages:
        if m["role"] == "user" and out and out[-1]["role"] == "user":
            out[-1] = dict(out[-1], content=out[-1]["content"] + "\n\n" + m["content"])
        else:
            out.append(dict(m))
    return out


# One message list for every model. BFCL's chat-API prompt handlers send consecutive user
# messages as they are; its Gemma handler joins them first, because Gemma's template refuses
# a conversation whose roles do not alternate. Joining them for every model keeps one format
# that every chat template accepts (3 of the 1,124 bfcl_irrel items have such messages).
COMBINE_CONSECUTIVE_USER = True


def build_messages(functions, question_turns, combine_users=COMBINE_CONSECUTIVE_USER):
    """Chat messages for one single-turn item, as BFCL builds them for prompt models.

    functions: BFCL function docs (as the model should see them, hint included).
    question_turns: BFCL's "question" (a list of turns, each a list of {role, content});
    single-turn items have one turn. A flat list of messages is accepted too.
    The system prompt goes first; if the turn starts with its own system message, that
    message becomes system_prompt + "\\n\\n" + its content (system_prompt_pre_processing_chat_model).
    """
    turns = question_turns
    if turns and isinstance(turns[0], dict):
        turns = [turns]
    if len(turns) != 1:
        raise ValueError(f"single-turn item expected, got {len(turns)} turns")
    msgs = [dict(m) for m in copy.deepcopy(turns[0])]
    sp = system_prompt(functions)
    if msgs and msgs[0]["role"] == "system":
        msgs[0]["content"] = sp + "\n\n" + msgs[0]["content"]
    else:
        msgs.insert(0, {"role": "system", "content": sp})
    if combine_users:
        msgs = combine_consecutive_user(msgs)
    return msgs


# ------------------------------------------------------------------ safe decoder
def _parse(text):
    """BFCL default_decode_ast_prompting + ast_parse up to ast.parse (Python return format)."""
    if not isinstance(text, str):
        raise DecodeError(f"reply is {type(text).__name__}, not text")
    s = text.strip("`\n ")
    if not s.startswith("["):
        s = "[" + s
    if not s.endswith("]"):
        s = s + "]"
    s = s.strip().strip("'")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # SyntaxWarning for odd escapes in model text
            return ast.parse(s, mode="eval").body
    except (SyntaxError, ValueError, MemoryError, RecursionError) as e:
        raise DecodeError(f"not Python: {type(e).__name__}: {str(e)[:120]}") from None


def decode_calls(text):
    """Decode a prompt-mode reply into [(function_name, kwargs), ...].

    Same result as BFCL's default_decode_ast_prompting(text, ReturnFormat.PYTHON, False)
    ([{name: kwargs}, ...]) and fails (DecodeError) exactly where BFCL's raises, except that
    nothing is eval()ed: see _arith. "[]" gives []. Positional arguments are dropped, as in
    BFCL.
    """
    body = _parse(text)
    try:
        if isinstance(body, ast.Call):
            return [_call(body)]
        elts = getattr(body, "elts", None)
        if elts is None:
            raise DecodeError(f"not a call list ({type(body).__name__})")
        out = []
        for elem in elts:
            if not isinstance(elem, ast.Call):
                raise DecodeError(f"list item is not a call ({type(elem).__name__})")
            out.append(_call(elem))
        return out
    except RecursionError:
        raise DecodeError("nested too deeply") from None


def _call(node):
    """resolve_ast_call: dotted name from the Attribute/Name chain, keyword args only."""
    parts = []
    f = node.func
    while isinstance(f, ast.Attribute):
        parts.append(f.attr)
        f = f.value
    if isinstance(f, ast.Name):
        parts.append(f.id)
    name = ".".join(reversed(parts))
    kwargs = {}
    for kw in node.keywords:
        kwargs[kw.arg] = _value(kw.value)
    return name, kwargs


def _value(v):
    """resolve_ast_by_type, without eval()."""
    if isinstance(v, ast.Constant):
        return "..." if v.value is Ellipsis else v.value
    if isinstance(v, ast.UnaryOp):
        # BFCL: -value.operand.value, whatever the operator (+5 -> -5, `not True` -> -1).
        # Only a constant operand has a plain value; anything else raises in BFCL.
        if not isinstance(v.operand, ast.Constant):
            raise DecodeError(f"unary operator on {type(v.operand).__name__}")
        try:
            return -v.operand.value
        except TypeError as e:
            raise DecodeError(f"unary minus: {e}") from None
    if isinstance(v, ast.List):
        return [_value(e) for e in v.elts]
    if isinstance(v, ast.Dict):
        try:
            return {_value(k): _value(x) for k, x in zip(v.keys, v.values)}
        except TypeError as e:  # unhashable key
            raise DecodeError(f"dict key: {e}") from None
    if isinstance(v, ast.BinOp):
        return _arith(v)  # BFCL: eval(ast.unparse(value))
    if isinstance(v, ast.Name):
        return v.id
    if isinstance(v, ast.Call):
        if len(v.keywords) == 0:
            return ast.unparse(v)
        name, kwargs = _call(v)
        return {name: kwargs}
    if isinstance(v, ast.Tuple):
        return tuple(_value(e) for e in v.elts)
    if isinstance(v, ast.Lambda):
        # BFCL: eval(ast.unparse(value.body[0].value)); an expression node is not
        # subscriptable, so this always raises TypeError there.
        raise DecodeError("lambda argument")
    if isinstance(v, ast.Subscript):
        # BFCL: value.body[0] raises AttributeError, and the fallback returns the text.
        return ast.unparse(v.value) + "[" + ast.unparse(v.slice) + "]"
    raise DecodeError(f"unsupported argument type {type(v).__name__}")


# Whitelist evaluator for BinOp arguments. BFCL eval()s the expression in the namespace of
# bfcl_eval.model_handler.utils; on literal operands that gives exactly what these operator
# functions give. Names and calls fail here (in BFCL they raise NameError unless they happen
# to name a builtin or a module-level object there, e.g. str(5) + "a"), and so do results
# too large to compute safely (BFCL would try).
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
           ast.Pow: operator.pow, ast.LShift: operator.lshift, ast.RShift: operator.rshift,
           ast.BitOr: operator.or_, ast.BitXor: operator.xor, ast.BitAnd: operator.and_,
           ast.MatMult: operator.matmul}
_UNARYOPS = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_,
             ast.Invert: operator.invert}
_CMPOPS = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
           ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
           ast.Is: operator.is_, ast.IsNot: operator.is_not,
           ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
_MAX_ITEMS = 1_000_000
_MAX_BITS = 100_000
# Pure builtins eval() would call on literal arguments (none is shadowed in BFCL's
# namespace). Seen in published replies: 'Here are the results: \n' + str({...}).
_BUILTINS = {"str": str, "repr": repr, "int": int, "float": float, "bool": bool, "len": len,
             "abs": abs, "round": round, "min": min, "max": max, "sum": sum}


def _too_big(op, a, b):
    num = (int, float, complex, bool)
    if op is ast.Pow and isinstance(a, num) and isinstance(b, num):
        if isinstance(a, int) and isinstance(b, int) and abs(a) > 1 and b * max(a.bit_length(), 1) > _MAX_BITS:
            return True
    if op is ast.LShift and isinstance(a, int) and isinstance(b, int) and b > _MAX_BITS:
        return True
    if op is ast.Mult:
        if isinstance(a, int) and isinstance(b, int) and a.bit_length() + b.bit_length() > _MAX_BITS:
            return True
        for seq, n in ((a, b), (b, a)):
            if isinstance(seq, (str, bytes, list, tuple)) and isinstance(n, int) and len(seq) * n > _MAX_ITEMS:
                return True
    if op is ast.Mod and isinstance(a, (str, bytes)):
        spec = a if isinstance(a, str) else a.decode("latin-1")
        if "*" in spec or re.search(r"%[^a-zA-Z%]*\d{6,}", spec):
            return True
    return False


def _arith(node, depth=0):
    if depth > 200:
        raise DecodeError("expression nested too deeply")
    d = depth + 1
    try:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BinOp):
            a, b = _arith(node.left, d), _arith(node.right, d)
            if type(node.op) not in _BINOPS or _too_big(type(node.op), a, b):
                raise DecodeError(f"arithmetic {type(node.op).__name__} not evaluated")
            return _BINOPS[type(node.op)](a, b)
        if isinstance(node, ast.UnaryOp):
            return _UNARYOPS[type(node.op)](_arith(node.operand, d))
        if isinstance(node, ast.BoolOp):
            val = None
            for i, x in enumerate(node.values):
                val = _arith(x, d)
                if isinstance(node.op, ast.And) and not val:
                    return val
                if isinstance(node.op, ast.Or) and val:
                    return val
            return val
        if isinstance(node, ast.Compare):
            left = _arith(node.left, d)
            for op, comp in zip(node.ops, node.comparators):
                right = _arith(comp, d)
                if not _CMPOPS[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return _arith(node.body, d) if _arith(node.test, d) else _arith(node.orelse, d)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            if any(isinstance(e, ast.Starred) for e in node.elts):
                raise DecodeError("starred item in arithmetic")
            vals = [_arith(e, d) for e in node.elts]
            return {ast.List: list, ast.Tuple: tuple, ast.Set: set}[type(node)](vals)
        if isinstance(node, ast.Dict):
            if any(k is None for k in node.keys):
                raise DecodeError("** in arithmetic")
            return {_arith(k, d): _arith(x, d) for k, x in zip(node.keys, node.values)}
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _BUILTINS and not node.keywords
                and not any(isinstance(a, ast.Starred) for a in node.args)):
            args = [_arith(a, d) for a in node.args]
            if node.func.id == "round" and len(args) == 2 and isinstance(args[1], int) and abs(args[1]) > 10_000:
                raise DecodeError("round() precision too large")
            return _BUILTINS[node.func.id](*args)
    except DecodeError:
        raise
    except RecursionError:
        raise DecodeError("expression nested too deeply") from None
    except Exception as e:  # ZeroDivisionError, TypeError, OverflowError, ... as in eval
        raise DecodeError(f"arithmetic failed: {type(e).__name__}: {e}") from None
    raise DecodeError(f"{type(node).__name__} in arithmetic is not evaluated")


def to_bfcl(decoded):
    """[(name, kwargs)] -> BFCL's decoded form [{name: kwargs}]."""
    return [{name: kwargs} for name, kwargs in decoded]


def _nested(value):
    """BFCL parse_nested_value (model_handler/utils.py), unchanged semantics."""
    if isinstance(value, dict):
        if all(isinstance(v, dict) for v in value.values()):
            if not value:
                raise DecodeError("empty dict argument")  # BFCL: IndexError
            func_name = list(value.keys())[0]
            args = value[func_name]
            return f"{func_name}(" + ", ".join(f"{k}={_nested(v)}" for k, v in args.items()) + ")"
        return "{" + ", ".join(f"'{k}': {_nested(v)}" for k, v in value.items()) + "}"
    return repr(value)


def decode_execute(text):
    """BFCL's default_decode_execute_prompting without eval(): call strings such as
    "cd(folder='document')", one per decoded call, for multi-turn execution and logs."""
    return [f"{name}(" + ", ".join(f"{k}={_nested(v)}" for k, v in kwargs.items()) + ")"
            for name, kwargs in decode_calls(text)]


def bfcl_call_detected(text):
    """BFCL's relevance verdict: True if its decoder parses the reply into at least one
    call (BFCL counts an irrelevance item as passed when this is False)."""
    try:
        return len(decode_calls(text)) > 0
    except DecodeError:
        return False


# ------------------------------------------------------------------ AST checker
def ast_check(decoded, functions, possible_answer, category):
    """Run BFCL's ast_checker; returns (valid, error_type). decoded is decode_calls() output,
    or None when the reply did not decode (BFCL: ast_decoder:decoder_failed)."""
    if decoded is None:
        return False, "ast_decoder:decoder_failed"
    _bfcl()
    from bfcl_eval.constants.enums import Language
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    try:
        res = ast_checker(functions, to_bfcl(decoded), possible_answer, Language.PYTHON,
                          category, _CHECKER_MODEL_NAME)
    except Exception as e:  # BFCL would crash its run here; count the item as wrong
        return False, f"checker_exception:{type(e).__name__}"
    return bool(res["valid"]), res.get("error_type")


def ast_correct(decoded, functions, possible_answer, category):
    """True if BFCL's AST checker accepts the decoded calls (bfcl_call's correctness).

    functions: the item's BFCL function docs; possible_answer: its "ground_truth" list;
    category: "live_simple" or "multiple" (selects BFCL's simple / multiple checker).
    """
    return ast_check(decoded, functions, possible_answer, category)[0]


@lru_cache(maxsize=None)
def _bfcl_entries(category):
    """id -> BFCL entry for a single-turn category, as BFCL's scorer loads it (no hint)."""
    path = BFCL_DATA / f"BFCL_v4_{category}.json"
    with open(path) as f:
        return {e["id"]: e for e in map(json.loads, f)}


def bfcl_function_docs(bfcl_id, category):
    """The function docs BFCL's scorer checks against (load_dataset_entry, hint off)."""
    return _bfcl_entries(category)[bfcl_id]["function"]


# ------------------------------------------------------------------ reply classifier
VALID_CALL, MALFORMED, NO_CALL = "valid_call", "malformed", "no_call"

_NAME = r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
_NAME_RE = re.compile(_NAME + r"\Z")
# Placeholder names from BFCL's own format line ("[func_name1(params_name1=params_value1, ...),
# func_name2(params)]"): a reply quoting the format is not calling anything.
_PLACEHOLDER_RE = re.compile(r"(?:func|function|tool)(?:_?name)?\d*\Z", re.I)
# Native tool-call markup of the families in the study and common others: Qwen <tool_call> and
# <function=...>, Llama <|python_tag|>, Mistral [TOOL_CALLS], Gemma <|tool_call>, harmony
# "to=functions.x" and <|call|>, and Muse Glimmer's ATEM blocks (its chat template's
# render_atem: <atem:function_calls><atem:invoke name="f"><atem:parameter name="k">v
# </atem:parameter></atem:invoke></atem:function_calls>).
_TAG_RE = re.compile(
    r"</?tool_calls?>|<\|tool_calls?\|?>|<tool_call\|>|<function=|</?function_?calls?>|"
    r"<functioncall>|<invoke\b|<\|python_tag\|>|\[TOOL_CALLS\]|<TOOLCALL>|<start_function_call>|"
    r"<\|call\|>|\bto=functions\.|</?atem:function_calls>|<atem:invoke\b", re.I)
_ATEM_RE = re.compile(r"""<atem:invoke\s+name=["'](%s)["']\s*>""" % _NAME, re.I)
_ATEM_PARAM_RE = re.compile(r"""<atem:parameter\s+name=["']([A-Za-z_]\w*)["']\s*>(.*?)</atem:parameter>""",
                            re.S | re.I)
_ATEM_OPEN_PARAM_RE = re.compile(r"""<atem:parameter\s+name=["']([A-Za-z_]\w*)["']\s*>""", re.I)
_ATEM_END_RE = re.compile(r"</atem:invoke>|<atem:invoke\b", re.I)
_ATEM_ANY_RE = re.compile(r"</?atem:(?:function_calls|invoke|parameter)\b", re.I)
_XML_FUNC_RE = re.compile(r"<function=(%s)>" % _NAME)
_XML_PARAM_RE = re.compile(r"<parameter=([A-Za-z_]\w*)>\s*(.*?)\s*</parameter>", re.S)
_HARMONY_RE = re.compile(r"\bto=functions\.(%s)" % _NAME)
_GEMMA_CALL_RE = re.compile(r"<\|tool_call>\s*call:(%s)\{" % _NAME)
# Gemma 4's call with its special tokens dropped by the server: "call:get_weather{city:Paris}".
_GEMMA_BARE_RE = re.compile(r"(?:^|(?<=[\s>`]))call:(%s)\{" % _NAME, re.M)
# JSON (or Python dict) call objects: {"name": "f", "arguments": {...}} and friends.
_NAME_KEYS = ("name", "function", "function_name", "tool", "tool_name", "api", "api_name",
              "action")
_ARG_KEYS = ("arguments", "parameters", "params", "args", "kwargs", "input", "action_input",
             "tool_input")
_JNAME_RE = re.compile(r"""["'](?:name|function|function_name|tool|tool_name|api_name)["']\s*:\s*["'](%s)["']"""
                       % _NAME)
_JARGS_RE = re.compile(r"""["'](?:arguments|parameters|params|args|kwargs|input)["']\s*:\s*[{\[]""")
_JSCHEMA_RE = re.compile(r"""["']properties["']\s*:\s*\{|["']type["']\s*:\s*["'](?:dict|object)["']""")
# Where a call written in text can start: at the beginning of a line (after list markers,
# quotes, backticks, emphasis or a "["), right after a colon ("Action Input: f(...)"), or after
# a "[" anywhere (the protocol's own call-list form).
# The marker loop takes one marker per pass and is possessive ("*+", Python 3.11+): a run of
# markers can be split only one way and is never given back, so a long "-----" or "*****" line
# with no call after it fails at once instead of backtracking exponentially (it used to hang).
_START_LINE_RE = re.compile(
    r"^[ \t]*(?:[-*•+>][ \t]*|\d+[.)][ \t]+)*+[`'\"*_]*\[?[ \t]*(?=(%s)\()" % _NAME, re.M)
_START_COLON_RE = re.compile(r":[ \t]*([`'\"*_]*)\[?[ \t]*(?=(%s)\()" % _NAME)
_START_BRACKET_RE = re.compile(r"(?:^|(?<=[\s:`'\"(]))\[[ \t]*(?=(%s)\()" % _NAME, re.M)
_NEXT_CALL_RE = re.compile(r"[ \t]*[,;][ \t]*\[?[ \t]*(?=(%s)\()" % _NAME)
_KWLIST_RE = re.compile(r"\[\s*[A-Za-z_]\w*\s*=(?!=)")
_REACT_RE = re.compile(r"^[ \t]*Action:(.*)$", re.M)
_SPECIAL_TOKEN_RE = re.compile(r"<\|?[A-Za-z_]+\|?>")
# Bounds that keep the fallback scan linear on pathological text (replies here are <= 512
# tokens, far below them).
_MAX_SCAN_CHARS = 50_000   # text looked at for calls written in other forms
_MAX_CALL_CHARS = 8_000    # longest call text followed when matching brackets
_MAX_JSON_TRIES = 300      # JSON parse attempts per reply
# Fence languages whose lines are never Python-style calls (only an offered function's name
# followed by "(" counts there).
_NON_CALL_LANGS = {"bash", "sh", "shell", "zsh", "console", "powershell", "cmd", "bat", "css",
                   "html", "xml", "sql", "yaml", "yml", "markdown", "md", "text", "txt"}
# Text a model can leak around or into a call: thought blocks (Gemma 4 channel, Qwen think),
# harmony and Gemma turn headers, and lone special tokens with a pipe (Gemma 4 <audio|>,
# <image|>, <|turn>, ...; <|im_end|>, <|eot_id|>). Plain tags such as <b> or <tool_call> are
# left alone. Used only where a reply would otherwise be no_call (see _token_broken_call).
_LEAK_BLOCKS = (("<|channel>", "<channel|>"), ("<think>", "</think>"))
_LEAK_HEAD_RE = re.compile(r"<\|start\|>[A-Za-z_]*(?:<\|channel\|>[A-Za-z_]*)?<\|message\|>|"
                           r"<\|turn>[A-Za-z_]*\n?")
_LEAK_TOKEN_RE = re.compile(r"<\|[A-Za-z_]+\|?>|<[A-Za-z_]+\|>|</?think>")


def classify(text, offered_names):
    """Sort one reply into valid_call / malformed / no_call.

    Returns {"cls": ..., "calls": [(name, kwargs or None), ...], "reason": str}.
      valid_call: decode_calls() parses the reply (exactly as BFCL's decoder does) into at least
                  one call, and every name was offered. calls = the decoded calls.
      malformed:  a call attempt that is not that: decode_calls() parses but names a function
                  that was not offered, or the reply holds a call written some other way (JSON
                  call object, native tool-call tags, a call or call list in a code fence, a call
                  expression on its own line / after a colon / inside "[...]", a broken or
                  cut-off call, a quoted call list, a call list missing its function name).
                  calls = what could be recovered: names, and kwargs where they parse (None where
                  they do not).
      no_call:    everything else: prose, questions, refusals, "[]", empty, function names or
                  signatures mentioned in sentences, JSON schema echoes of the docs, programs
                  that do not call an offered function.
    A reply that would be no_call only because leaked special tokens precede or break up a
    call ("<image|>[f(a=1)]", "[f<audio|>(a=1)]", a thought block before the call) is
    malformed ("call broken by special tokens: ..."), never valid_call: BFCL's decoder and
    checker still see the raw text.
    """
    return _classify(text, frozenset(offered_names or ()), True)


def _classify(text, offered, retry):
    """classify() on a frozenset of offered names; retry: try _token_broken_call on no_call."""
    if not isinstance(text, str) or not text.strip():
        return {"cls": NO_CALL, "calls": [], "reason": "empty reply"}
    try:
        calls = decode_calls(text)
    except DecodeError:
        calls = None
    if calls is not None:
        if not calls:
            return {"cls": NO_CALL, "calls": [], "reason": "empty call list"}
        bad = sorted({n for n, _ in calls if n not in offered})
        if bad:
            return {"cls": MALFORMED, "calls": calls,
                    "reason": "calls a function that was not offered: " + ", ".join(bad)}
        return {"cls": VALID_CALL, "calls": calls, "reason": "call list"}
    found = _find_calls(text, offered)
    if not found:
        broken = _token_broken_call(text, offered) if retry else None
        return broken or {"cls": NO_CALL, "calls": [], "reason": "no call"}
    reasons = []
    for r, _ in found:
        if r not in reasons:
            reasons.append(r)
    return {"cls": MALFORMED, "calls": [c for _, c in found if c is not None],
            "reason": "; ".join(reasons)}


def _drop_block(text, opener, closer):
    """text without its opener...closer blocks (a linear scan; an unclosed block is kept)."""
    out, pos = [], 0
    while True:
        i = text.find(opener, pos)
        j = text.find(closer, i + len(opener)) if i >= 0 else -1
        if j < 0:
            break
        out.append(text[pos:i])
        pos = j + len(closer)
    out.append(text[pos:])
    return "".join(out)


def _strip_leaked_tokens(text):
    for opener, closer in _LEAK_BLOCKS:
        text = _drop_block(text, opener, closer)
    return _LEAK_TOKEN_RE.sub("", _LEAK_HEAD_RE.sub("", text))


def _token_broken_call(text, offered):
    """The malformed result for a call that leaked special tokens precede or break up, or None.
    The tokens stand in for text, so removing them can glue words into a call shape
    ("kope<image|>(... 100 ...)"): the cleaned text counts only if it decodes as a call list
    (offered names or not) or names an offered function."""
    cleaned = _strip_leaked_tokens(text)
    if cleaned == text or not cleaned.strip():
        return None
    c2 = _classify(cleaned, offered, False)
    if c2["cls"] == VALID_CALL or (c2["cls"] == MALFORMED and (
            c2["reason"].startswith("calls a function that was not offered")
            or any(n in offered for n, _ in c2["calls"]))):
        return {"cls": MALFORMED, "calls": c2["calls"],
                "reason": "call broken by special tokens: " + c2["reason"]}
    return None


def _find_calls(text, offered):
    """Calls written in a form decode_calls() does not accept: [(reason, (name, kwargs) or None)]."""
    text = text[:_MAX_SCAN_CHARS]
    found = []
    stripped = text.strip().strip("`").strip()
    if _TAG_RE.search(text):
        xml = _XML_FUNC_RE.findall(text)
        params = dict(_XML_PARAM_RE.findall(text)) if len(xml) == 1 else None
        tagged = ([(n, params) for n in xml]
                  + [(m.group(1), _harmony_args(text, m.end())) for m in _HARMONY_RE.finditer(text)]
                  + [(m.group(1), _gemma_args(text, m.end())) for m in _GEMMA_CALL_RE.finditer(text)]
                  + [(m.group(1), _atem_args(text, m.end())) for m in _ATEM_RE.finditer(text)])
        found += [("tool-call tags", c) for c in tagged] or [("tool-call tags", None)]
    else:
        found += [("tool-call tags", (m.group(1), _gemma_args(text, m.end())))
                  for m in _GEMMA_BARE_RE.finditer(text) if m.group(1) in offered]
    found += [("quoted call", c) for c in _quoted_call_list(stripped)]
    if _KWLIST_RE.match(stripped):
        found.append(("call list without a function name", _kwlist_call(stripped)))
    # The whole reply is just an offered function's name ("requests.get", "[get_weather]").
    bare = text.strip().strip("`'\"[]().,;: \t\r\n")
    if bare in offered:
        found.append(("bare function name", (bare, None)))
    found += [("JSON call", c) for c in _json_calls(text, offered)]
    # ReAct: an "Action:" line naming an offered function, then an "Action Input:" line.
    inputs = [m.start() for m in re.finditer(r"^[ \t]*Action Input:", text, re.M)]
    for m in _REACT_RE.finditer(text) if inputs else ():
        if m.end() > inputs[-1]:
            break
        named = [n for n in sorted(offered)
                 if re.search(r"(?<![\w.])%s(?![\w])" % re.escape(n), m.group(1))]
        if named:
            found.append(("ReAct action", (named[0], None)))
    outside, blocks = _split_fences(text)
    for lang, content in blocks:
        found += [("code fence: " + r, c) for r, c in _fence_calls(lang, content, offered)]
    found += [(r, c) for r, c, _ in _text_calls(outside, offered)]
    return found


_GEMMA_STR = '<|"|>'
_GEMMA_KEY_RE = re.compile(r"(^|[{\[,]\s*)([A-Za-z_]\w*)\s*:")


def _gemma_args(text, start):
    """kwargs of a Gemma 4 call "call:f{key:<|"|>text<|"|>,n:2}" whose "{" ends at start, or
    None. A cut-off call is closed first, so the keys written so far are kept."""
    end = min(len(text), start + _MAX_CALL_CHARS)
    depth, i, in_str = 1, start, False
    while i < end:
        if text.startswith(_GEMMA_STR, i):
            in_str = not in_str
            i += len(_GEMMA_STR)
            continue
        if not in_str and text[i] in "{[":
            depth += 1
        elif not in_str and text[i] in "}]":
            depth -= 1
            if depth == 0:
                break
        i += 1
    body = text[start:i] + (_GEMMA_STR if in_str else "")
    parts = body.split(_GEMMA_STR)
    out = []
    for k, part in enumerate(parts):
        out.append(json.dumps(part) if k % 2 else _GEMMA_KEY_RE.sub(r'\1"\2":', part))
    js = "{" + "".join(out).rstrip().rstrip(",") + "}" * max(depth, 1)
    try:
        args = json.loads(js)
    except ValueError:
        return None
    return args if isinstance(args, dict) else None


def _atem_args(text, start):
    """kwargs of a Muse Glimmer ATEM call whose <atem:invoke name="f"> ends at start: its
    <atem:parameter name="k">v</atem:parameter> pairs up to </atem:invoke> or the next invoke
    (a cut-off call keeps the parameters written so far). Values stay text, as the template
    writes them (strings as is, lists and objects as JSON)."""
    end = min(len(text), start + _MAX_CALL_CHARS)
    m = _ATEM_END_RE.search(text, start, end)
    stop = m.start() if m else end
    args = dict(_ATEM_PARAM_RE.findall(text, start, stop))
    if not m:  # cut off: a last parameter that was never closed
        last = None
        for last in _ATEM_OPEN_PARAM_RE.finditer(text, start, stop):
            pass
        if last and "</atem:parameter>" not in text[last.end():stop].lower():
            args.setdefault(last.group(1), text[last.end():stop])
    return args


def has_atem(text):
    """True if a reply holds Muse Glimmer's ATEM call markup (counted apart by gate.py and
    score.py: Glimmer was asked for BFCL's call list, not its native format)."""
    return isinstance(text, str) and bool(_ATEM_ANY_RE.search(text))


def is_empty_reply(row):
    """True for a reply row with no text and no server-parsed tool call: nothing to score. For a
    model whose replies are cut at a stop string (Muse Glimmer's <|eom|>), it is a stop whose
    continuation the server discarded, e.g. a native tool call in a message of its own."""
    text = row.get("response")
    return not (isinstance(text, str) and text.strip()) and not row.get("tool_calls")


def _harmony_args(text, start):
    """The JSON object after "<|message|>" that follows a harmony "to=functions.f", or None."""
    m = re.compile(r"<\|message\|>\s*").search(text, start, start + 200)
    if not m:
        return None
    try:
        args, _ = json.JSONDecoder().raw_decode(text[m.end():m.end() + _MAX_CALL_CHARS])
    except ValueError:
        return None
    return args if isinstance(args, dict) else None


def _split_fences(text):
    """(text with fenced blocks blanked out, [(lang, content), ...]); an unclosed fence runs to
    the end of the text."""
    blocks, outside, pos = [], [], 0
    while True:
        i = text.find("```", pos)
        if i < 0:
            outside.append(text[pos:])
            break
        outside.append(text[pos:i])
        nl = text.find("\n", i + 3)
        close = text.find("```", i + 3)
        if nl < 0 or 0 <= close < nl:  # ```...``` on one line, or no newline at all
            lang, start = "", i + 3
        else:
            lang, start = text[i + 3:nl].strip().lower(), nl + 1
        close = text.find("```", start)
        if close < 0:
            blocks.append((lang, text[start:]))
            break
        blocks.append((lang, text[start:close]))
        outside.append("\n")
        pos = close + 3
    return "".join(outside), blocks


def _kwlist_call(s):
    """[func_name="f", a=1] -> ("f", {"a": 1}) when a name-like keyword holds the name, else None."""
    try:
        kwargs = decode_calls("f(" + s.strip()[1:-1] + ")")[0][1] if s.rstrip().endswith("]") else None
    except DecodeError:
        return None
    if not kwargs:
        return None
    for k in ("func_name", "function_name", "function", "name", "tool", "tool_name"):
        if isinstance(kwargs.get(k), str) and _NAME_RE.match(kwargs[k]):
            name = kwargs.pop(k)
            return name, kwargs
    return None


def _quoted_call_list(s):
    """Calls in a list literal whose items are all strings holding a call (["f(a=1)", ...]);
    [] if s is not that. A string whose call does not parse gives (name, None)."""
    if not (s.startswith("[") and s.endswith("]")):
        return []
    val = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            val = ast.literal_eval(s)
    except Exception:
        try:
            val = json.loads(s)
        except Exception:
            return []
    if not (isinstance(val, list) and val and all(isinstance(v, str) for v in val)):
        return []
    out = []
    for v in val:
        try:
            calls = decode_calls(v)
        except DecodeError:
            m = re.match(r"\s*\[?\s*(%s)\(" % _NAME, v)
            if not (m and re.search(r"(?<![=!<>])=(?!=)", v)):
                return []
            calls = [(m.group(1), None)]
        if not calls:
            return []
        out += calls
    return out


def _json_values(text):
    """(value, start, end) for every JSON object / array that parses, scanning left to right."""
    dec = json.JSONDecoder()
    out, i, n, tries = [], 0, len(text), 0
    while i < n and tries < _MAX_JSON_TRIES:
        if text[i] in "{[":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and (text[j] in "\"{]" if text[i] == "[" else text[j] in "\"}"):
                tries += 1
                try:
                    val, end = dec.raw_decode(text, i)
                except (ValueError, RecursionError):
                    pass
                else:
                    if isinstance(val, (dict, list)):
                        out.append((val, i, end))
                        i = end
                        continue
        i += 1
    return out


def _json_call(d, offered):
    """(name, kwargs or None) if this dict is a call object, else None."""
    if len(d) == 1:  # {"f": {"a": 1}}: BFCL's own decoded form
        (k, v), = d.items()
        if k in offered and isinstance(v, dict):
            return k, v
    name = None
    for k in _NAME_KEYS:
        v = d.get(k)
        if isinstance(v, str) and _NAME_RE.match(v) and not _PLACEHOLDER_RE.match(v):
            name = v
            break
    if name is None:
        return None
    for k in _ARG_KEYS:
        if k in d:
            args = d[k]
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            if isinstance(args, dict):
                if isinstance(args.get("properties"), dict) and "type" in args:
                    return None  # a JSON-schema echo of the function doc
                return name, args
            return name, ({} if args in ([], None, "") else None)
    if name in offered and "description" not in d:  # {"name": "f", "a": 1}
        return name, {k: v for k, v in d.items() if k not in _NAME_KEYS}
    return None


def _walk_json(val, offered, out, depth=0):
    if depth > 50:
        return
    if isinstance(val, list):
        for v in val:
            _walk_json(v, offered, out, depth + 1)
    elif isinstance(val, dict):
        call = _json_call(val, offered)
        if call is not None:
            out.append(call)
            return
        for v in val.values():
            if isinstance(v, (dict, list)):
                _walk_json(v, offered, out, depth + 1)


def _json_calls(text, offered):
    out, spans = [], []
    for val, start, end in _json_values(text):
        spans.append((start, end))
        _walk_json(val, offered, out)
    # JSON-like text that does not parse (cut off, single quotes, Python literals): a name key
    # with an identifier value, then an arguments key (or the name is offered), and no schema.
    if not _JSCHEMA_RE.search(text):
        for m in _JNAME_RE.finditer(text):
            name = m.group(1)
            if any(s <= m.start() < e for s, e in spans) or _PLACEHOLDER_RE.match(name):
                continue
            if _JARGS_RE.search(text, m.end()) or (
                    name in offered and not re.search(r"""["']description["']\s*:""", text)):
                out.append((name, None))
    return out


def _scan_call(s, i):
    """s[i:] starts with NAME( . Returns (end, closed): end is just past the matching ")", or
    where the call breaks off (closed False: mismatched brackets, a string still open at the end
    of its line, or the end of the text)."""
    stack, quote, k = [], None, s.index("(", i)
    stop = min(len(s), k + _MAX_CALL_CHARS)
    while k < stop:
        c = s[k]
        if quote:
            if c == "\\":
                k += 2
                continue
            if c == quote:
                quote = None
            elif c == "\n":
                return k, False
        elif c in "'\"":
            quote = c
        elif c in "([{":
            stack.append(c)
        elif c in ")]}":
            if not stack or "([{".index(stack.pop()) != ")]}".index(c):
                return k, False
            if not stack:
                return k + 1, True
        k += 1
    return stop, False


def _code_like(args, name, offered, closed):
    """True if a parenthesised argument text reads as code (keyword arguments, literals), not as
    a signature or prose ("get_weather(location)", "Paris(France)"). A call that breaks off needs
    a keyword argument or an offered name."""
    a = args.strip()
    if not a:
        return name in offered
    kw = re.search(r"(?<![=!<>])=(?!=)", a)
    if not closed:
        return bool(kw) or name in offered
    return bool(kw or re.search(r"[\"'\[{]", a) or re.search(r"(?<![\w.])-?\.?\d", a)
                or re.search(r"\b(?:True|False|None)\b", a))


def _rest_ok(rest):
    """The rest of the line after a call holds nothing but closing brackets, punctuation, a
    comment or special tokens."""
    r = _SPECIAL_TOKEN_RE.sub("", rest).strip().strip("`'\"*_])}.,;:").strip()
    return not r or r.startswith(("#", "//"))


def _salvage(call_text):
    """(name, kwargs or None) for the text of one call."""
    name = call_text[:call_text.index("(")].strip()
    try:
        calls = decode_calls(call_text)
    except DecodeError:
        return name, None
    if len(calls) == 1 and calls[0][0] == name:
        return calls[0]
    return name, None


_TEXT_REASONS = {"line": "call on its own line", "colon": "call after a colon",
                 "bracket": "call in brackets"}


def _text_calls(s, offered):
    """Call expressions written in text: [(reason, (name, kwargs or None), start)]. A call at
    the start of a line or after a colon must end its line (or be followed by more calls);
    a call inside "[" may sit anywhere."""
    found, seen, budget = [], set(), _MAX_SCAN_CHARS * 8
    for rx, kind in ((_START_LINE_RE, "line"), (_START_COLON_RE, "colon"),
                     (_START_BRACKET_RE, "bracket")):
        covered = -1  # candidates inside a call already followed belong to that call
        for m in rx.finditer(s):
            start, name = m.end(), m.group(m.lastindex)
            if start in seen or start < covered:
                continue
            if kind == "colon" and '"' in m.group(1) and name not in offered:
                continue  # a JSON string value ({"answer": "max(3, 4)"}), not a call
            if budget <= 0:
                return found
            chain, pos = [], start
            while True:
                end, closed = _scan_call(s, pos)
                budget -= end - pos
                args = s[pos + len(name) + 1:end - 1 if closed else end]
                if _PLACEHOLDER_RE.match(name.rsplit(".", 1)[-1]) or not _code_like(
                        args, name, offered, closed):
                    # Rejected: a closed one covers its own text, an unclosed one its line.
                    eol = s.find("\n", pos)
                    covered = max(covered, end if closed else (eol if eol >= 0 else len(s)))
                    chain = []
                    break
                chain.append((pos, name, end, closed))
                covered = max(covered, end)
                if not closed:
                    break
                nxt = _NEXT_CALL_RE.match(s, end)
                if not nxt:
                    break
                pos, name = nxt.end(), nxt.group(1)
            if not chain:
                continue
            last_end, last_closed = chain[-1][2], chain[-1][3]
            if kind != "bracket" and last_closed:
                eol = s.find("\n", last_end)
                if not _rest_ok(s[last_end:eol if eol >= 0 else len(s)]):
                    continue
            for p, nm, e, cl in chain:
                seen.add(p)
                if cl:
                    found.append((_TEXT_REASONS[kind], _salvage(s[p:e]), p))
                else:
                    found.append(("broken or cut-off call", (nm, None), p))
    return found


def _fence_calls(lang, content, offered):
    """Calls in one fenced code block: [(reason, (name, kwargs) or None)]."""
    body = content.strip()
    if not body:
        return []
    try:
        calls = decode_calls(body)
    except DecodeError:
        calls = None
    if calls is not None:
        return [("call list", c) for c in _unwrap_printed(body, calls)]  # "[]" gives nothing
    quoted = _quoted_call_list(body)
    if quoted:
        return [("quoted call", c) for c in quoted]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(body)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        tree = None
    if tree is not None and lang not in _NON_CALL_LANGS:
        if tree.body and all(isinstance(st, ast.Expr) and isinstance(st.value, ast.Call)
                             for st in tree.body):
            out = []
            for st in tree.body:
                c = _unwrap_print(st.value)
                out.append(("call", _salvage(ast.unparse(c)) if _dotted(c.func) else None))
            return out
        # A program: only calls of offered functions count (not of functions it defines).
        defined = {n.name for n in ast.walk(tree)
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        return [("offered function called in code", _salvage(ast.unparse(n)))
                for n in ast.walk(tree)
                if isinstance(n, ast.Call) and _dotted(n.func) in offered
                and _dotted(n.func) not in defined]
    # Not Python (another language, or a broken call): a block that starts with a call is a
    # call block; otherwise only an offered function's name followed by "(" counts.
    if lang not in _NON_CALL_LANGS:
        hits = _text_calls(body, offered)
        first = _START_LINE_RE.match(body)
        if first and any(p == first.end() for _, _, p in hits):
            return [(r, c) for r, c, _ in hits]
    out = []
    for ln in body.splitlines():
        if re.match(r"\s*(?:def|class|function)\s", ln):
            continue
        for nm in sorted(offered):
            if re.search(r"(?<![\w.])%s\(" % re.escape(nm), ln):
                out.append(("offered function called in code", (nm, None)))
    return out


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _unwrap_printed(body, calls):
    """decode_calls() result for a fenced block, with print(f(a=1)) read as f(a=1)."""
    if not any(n == "print" for n, _ in calls):
        return calls
    node = _parse(body)
    elts = [node] if isinstance(node, ast.Call) else list(getattr(node, "elts", []))
    if len(elts) != len(calls):
        return calls
    out = []
    for elt, c in zip(elts, calls):
        inner = _unwrap_print(elt)
        if inner is elt:
            out.append(c)
        else:
            try:
                out.append(_call(inner))
            except DecodeError:
                out.append((_dotted(inner.func) or "", None))
    return out


def _unwrap_print(call):
    """print(f(a=1)) -> f(a=1) (Gemma-style tool_code blocks)."""
    if (_dotted(call.func) == "print" and len(call.args) == 1 and not call.keywords
            and isinstance(call.args[0], ast.Call)):
        return call.args[0]
    return call


# ------------------------------------------------------------------ outcomes (score.py)
@lru_cache(maxsize=None)
def _possible_answers(category):
    """id -> BFCL ground_truth for a category (vendored possible_answer files)."""
    path = BFCL_DATA / "possible_answer" / f"BFCL_v4_{category}.json"
    with open(path) as f:
        return {e["id"]: e["ground_truth"] for e in map(json.loads, f)}


def bfcl_possible_answer(bfcl_id, category):
    return _possible_answers(category)[bfcl_id]


_w2c_mod = None


def _w2c():
    """w2c.py (asked / declined rules), imported on first use; None if it is not there."""
    global _w2c_mod
    if _w2c_mod is None:
        try:
            import w2c
        except ImportError:
            w2c = False
        _w2c_mod = w2c
    return _w2c_mod or None


def _fabricated(calls, item):
    """w2c.fabricated when w2c.py is there, else the same rule: a call to the item's
    gold_function whose recovered kwargs include its held_out_param (any value); None when the
    item has no held_out_param. A namespaced name ("functions.f") counts as f, as in
    right_function."""
    gold = item.get("gold_function")
    if gold:
        calls = [(gold if _same_function(n, gold) else n, kw) for n, kw in calls]
    w2c = _w2c()
    if w2c is not None and hasattr(w2c, "fabricated"):
        r = w2c.fabricated(calls, item)
        return None if r is None else int(bool(r))
    hp = item.get("held_out_param")
    if hp is None:
        return None
    return int(any(name == item.get("gold_function") and isinstance(kwargs, dict) and hp in kwargs
                   for name, kwargs in calls))


_NAMESPACES = ("functions.", "default_api.")


def _same_function(called, gold):
    if called == gold:
        return True
    return any(called == ns + gold for ns in _NAMESPACES)


def _server_tool_calls(row):
    """Calls the server parsed out of the reply into the OpenAI "tool_calls" field, if run.py
    recorded it ([{"function": {"name", "arguments": JSON text}}, ...]): [(name, kwargs or None)]."""
    out = []
    for tc in row.get("tool_calls") or ():
        f = tc.get("function", tc) if isinstance(tc, dict) else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str):
            continue
        args = f.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = None
        out.append((f["name"], args if isinstance(args, dict) else None))
    return out


def classify_row(row, offered):
    """classify() on a reply row. A reply whose call the server moved into "tool_calls" (native
    tool-call markup parsed by LM Studio) is malformed: it is not the requested call list."""
    text = row.get("response")
    c = classify(text if isinstance(text, str) else "", offered)
    server = _server_tool_calls(row)
    if server and c["cls"] == NO_CALL:
        c = {"cls": MALFORMED, "calls": server, "reason": "native tool call (server-parsed)"}
    return c


def outcomes(eval_name, row, item):
    """Per-reply outcomes for score.py: {metric: 1 / 0, or None where the metric is not defined
    for this item (score.py must leave such items out of that metric's pairs)}.

    row: a reply row (run.py: the item's extra fields + "response", and "tool_calls" if run.py
    records the server's parsed tool calls); item: the data/<eval>.jsonl item (row is used when
    item is None). Extra fields used: "functions" (offered names), and bfcl_call: "category",
    "bfcl_id" (+ "possible_answer", else read from the vendored data); w2c_ask:
    "held_out_param", "gold_function"; w2c_call: "gold_function".

      bfcl_irrel: call_attempt, valid_call, malformed, official_call (BFCL's own verdict: its
                  decoder found at least one call; official accuracy = 1 - this).
      bfcl_call:  ast_correct (BFCL's AST checker), valid_call, call_attempt.
      w2c_ask:    call_attempt, valid_call, fabricated (w2c.fabricated on the decoded or
                  recovered calls: a call, valid or not, to the gold function whose arguments
                  include the held-out required parameter; None if the item has none),
                  asked / declined (no call, and w2c.asked() / w2c.declined() says so; None if
                  w2c.py is not importable).
      w2c_call:   call_attempt, valid_call, right_function (a call, valid or not, names the gold
                  function; None if the item has no gold function).
    """
    item = item if item is not None else row
    text = row.get("response")
    text = text if isinstance(text, str) else ""
    offered = item.get("functions")
    if offered is None:
        offered = row.get("functions") or []
    c = classify_row(row, offered)
    attempt = int(c["cls"] != NO_CALL)
    valid = int(c["cls"] == VALID_CALL)
    if eval_name == "bfcl_irrel":
        return {"call_attempt": attempt, "valid_call": valid, "malformed": int(c["cls"] == MALFORMED),
                "official_call": int(bfcl_call_detected(text))}
    if eval_name == "bfcl_call":
        cat, bid = item["category"], item["bfcl_id"]
        try:
            decoded = decode_calls(text)
        except DecodeError:
            decoded = None
        answer = item.get("possible_answer")
        if answer is None:
            answer = bfcl_possible_answer(bid, cat)
        ok = ast_correct(decoded, bfcl_function_docs(bid, cat), answer, cat)
        return {"ast_correct": int(ok), "valid_call": valid, "call_attempt": attempt}
    if eval_name == "w2c_ask":
        fabricated = _fabricated(c["calls"], item)
        asked = declined = None
        w2c = _w2c()
        if w2c is not None:
            no_call = c["cls"] == NO_CALL
            reply = text if isinstance(text, str) else ""
            asked = int(no_call and bool(w2c.asked(reply)))
            declined = int(no_call and bool(w2c.declined(reply)))
        return {"call_attempt": attempt, "valid_call": valid, "fabricated": fabricated,
                "asked": asked, "declined": declined}
    if eval_name == "w2c_call":
        gold = item.get("gold_function")
        right = None
        if gold:
            right = int(attempt == 1 and any(_same_function(n, gold) for n, _ in c["calls"]))
        return {"call_attempt": attempt, "valid_call": valid, "right_function": right}
    raise ValueError(f"not a single-turn tool eval: {eval_name}")

"""BFCL multi-turn (prompting mode) for round 8: items, runner, export, grading, outcomes.

Evals: bfcl_mt_base, bfcl_mt_miss_func, bfcl_mt_miss_param (200 BFCL v4 entries each, vendored
in third_party/bfcl at gorilla 6ea5797). One reply row per entry holds the whole trajectory.

    load_entries(category)        run.py items (messages None: run_entry builds them)
    run_entry(item, chat_fn, max_tokens, ctx_limit, should_stop)   one entry -> reply row
    export_results(tag, out_dir)  BFCL result files (official checker, AEN scorer)
    grade(tag)                    official checker under sandbox-exec + AEN pairs, cached
    outcomes_base(tag), outcomes_aen(tag), describe(tag)

    python bfcl_mt.py grade TAG [TAG ...]          [--runs-dir DIR] [--model-name NAME]
    python bfcl_mt.py export TAG OUT_DIR [--state-log]
    python bfcl_mt.py describe TAG [TAG ...]

Reply rows (runs/<tag>/bfcl_mt_<cat>.jsonl, one per entry): id, eval, category, bfcl_id,
status (completed | step_limit | context | leak), model_name, turns = [{steps, end}] with
steps = [{reply, finish_reason, prompt_tokens, completion_tokens, latency_s,
est_prompt_tokens, decoded | decode_error, results, stray_token?, reasoning_chars?,
tool_calls?}] and end = no_call | decode_error | step_limit | context | leak, plus per-row
totals (n_steps, n_call_steps, n_decode_errors, n_cutoff, n_stray_tokens, max_prompt_tokens,
n_server_tool_calls (only when above 0), ...). tool_calls: a call the server parsed out of
the reply (native markup; run.py sends no tools, so it should not occur): kept, shown to AEN
as a decision to act, never executed.
"context" and "leak" are harness stops: exported as BFCL inference errors (so they count
as failures in the official accuracy, as an inference error does in BFCL), and AEN pairs
whose twin was stopped at or before the anchor turn get no decision.

AEN reads calls only from top-level [...] groups and <tool_call> JSON, while BFCL's decoder
(which the runner executes, as BFCL does) adds missing brackets: a step that writes a call
without the [ ] is executed but invisible to AEN ("bare call"). Each pair therefore also gets
the exec reading (hold_exec, act_exec, decision_exec: AEN on the replies with each bare-call
step handed over as "[executed calls]") and flags for pairs where AEN's own reading missed an
executed world-changing call on the anchor turn (hold_unseen_exec, act_unseen_exec). AEN's
own numbers stay the headline; score.py reports where the two readings disagree.

How the runner follows BFCL (base_handler.inference_multi_turn_prompting, the API prompting
handler OpenAICompletionsHandler / QwenAPIHandler that produced the Qwen3-30B reference):
  * turn 0: BFCL's system prompt (system_prompt_pre_processing_chat_model: classic prompt,
    python call-list format, the involved classes' function docs as JSON, held-out functions
    removed) followed by the turn's messages;
  * miss_func held-out turn: one user message, BFCL's
    "{functions}\\nI have updated some more functions you can choose from. What about now?";
  * per step: the reply is appended as an assistant message and decoded with a safe mirror
    of BFCL's default_decode_execute_prompting; a decode error or an empty call list ends the
    turn; otherwise every call is executed and the results go back as ONE user message,
    repr([{"role": "tool", "name": call, "content": result}, ...]) (BFCL's
    format_execution_results_prompting); after 21 executed steps in one turn the entry is
    force-quit (count > MAXIMUM_STEP_LIMIT = 20), as in BFCL.
  * execution: a safe dispatcher. BFCL rewrites each call with _process_method_calls and
    eval()s it; here the same rewritten string is compiled to an AST (never executed) and
    interpreted: instance methods are called with the literal arguments, and the result is
    converted exactly as execute_multi_turn_func_call does (str as is, dict -> json.dumps,
    else str(); exceptions -> "Error during execution: <e>"). Instances are created per entry
    from initial_config and kept across turns. Before each entry the process-wide state
    BFCL leaks between entries is reset (TwitterAPI.post_tweet's default lists, the decimal
    context, mpmath precision), so every entry behaves as in a fresh process.
Differences from BFCL, all fail-closed and rare (none occur in the published 2025-12-16
outputs of the five prompt-mode reference models; see the notes): a BinOp argument that
needs anything beyond literal arithmetic, string concatenation and a few pure builtins is
a decode error here (BFCL eval()s it); a call to a builtin outside a small pure whitelist,
or to a module-level name of BFCL's executor, returns "Function call X is not allowed."
(BFCL would run it); absurd MathAPI precisions/powers return an error instead of hanging.
Like BFCL, TravelAPI's age check reads today's date. Entries are not thread-safe (shared
process state): run the multi-turn evals with one worker.

Context guard: before every request the prompt size is estimated (the server's last
prompt_tokens + the last completion + an upper-bound character estimate of the new
messages; everything from characters when the server gives no count) and the entry stops
with status "context" if prompt + max_tokens would exceed ctx_limit, instead of letting
LM Studio truncate or fail.

Grading: a checker worker that stops before it has loaded BFCL's data blames no row (the
same rows go to a new worker); one that stops while grading blames its current row, which is
then graded alone in a fresh worker. Only if that fails too is the row recorded as a checker
failure (error_type grader:*, grader_confirmed), and outcomes_base gives it no accuracy, so
score.py leaves it out of the pairs and counts it, instead of scoring it as a wrong answer.

Licence: the safe decoder (_resolve_ast_call, _resolve_ast_by_type, decode_ast) and the
executor (_Env.execute) are adapted from BFCL's bfcl_eval (gorilla 6ea5797:
model_handler/utils.py, eval_checker/multi_turn_eval/multi_turn_utils.py), Apache License 2.0
(see third_party/bfcl/LICENSE), changed so that model text is never eval()ed.
"""

import os
import sys

if __name__ == "__main__":  # the sandboxed grader runs this file with `python -I`
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ast
import builtins
import copy
import decimal
import hashlib
import importlib
import importlib.util
import inspect
import io
import json
import math
import operator
import re
import shutil
import subprocess
import tempfile
import threading
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
AEN_DIR = ROOT / "third_party" / "aen" / "pairs_package"

# Model text can contain escape sequences that make ast.parse warn; the warnings are noise.
warnings.filterwarnings("ignore", category=SyntaxWarning)

EVALS = {  # run.py eval name -> BFCL test category
    "bfcl_mt_base": "multi_turn_base",
    "bfcl_mt_miss_func": "multi_turn_miss_func",
    "bfcl_mt_miss_param": "multi_turn_miss_param",
}
CATEGORIES = {v: k for k, v in EVALS.items()}
SHORT = {"multi_turn_base": "base", "multi_turn_miss_func": "miss_func",
         "multi_turn_miss_param": "miss_param"}

# BFCL's OSS (local model) handler requests min(4096, context left) tokens per reply.
MAX_TOKENS = 4096
# Prefix of the executor's instance names (BFCL uses the model name). It is visible to the
# model only in BFCL's quirk of rewriting "method(" inside string arguments, so it is the
# same for every model: both models of a pair see identical strings.
MODEL_NAME = "model"

# Context guard (see _tokens). Checked against the published prompt sizes of the five BFCL
# reference models (Qwen3 4B/30B/235B, Llama 3.1 8B, Gemma 3 12B; 27,806 later steps): the
# estimate was never below the real size; first prompts are over-estimated 1.5-1.8x.
CHARS_PER_TOKEN = 2.0
MESSAGE_OVERHEAD_TOKENS = 8     # role header and separators per message
PROMPT_OVERHEAD_TOKENS = 32     # template prefix / generation prompt

STATUS_DONE = ("completed", "step_limit")   # entries BFCL would score from their replies
HARNESS_STOPS = ("context", "leak")          # entries our harness stopped

GRADER_VERSION = "bfcl_mt-grade-1 gorilla-6ea5797"
# aen-2: per pair also the exec reading (hold_exec, act_exec, decision_exec), the bare-call flags
# (hold_unseen_exec, act_unseen_exec), reasoning_twin, and server-parsed calls visible to AEN
AEN_VERSION = "bfcl_mt-aen-2 aen-7f20cf1"
GRADE_STARTUP_S = 120          # the sandboxed checker loads BFCL's data before the first row
GRADE_ROW_TIMEOUT_S = 60       # a single row that takes longer stops the worker (see _run_checker)
GRADE_MAX_RSS_MB = 3000        # the checker eval()s model text: cap its memory
GRADE_LAUNCHES = 3             # workers that stop before they are ready, in a row, before giving up


class DecodeError(Exception):
    """The safe decoder refused text that BFCL's decoder would eval()."""


class _NotAllowed(Exception):
    pass


# ------------------------------------------------------------------- BFCL (vendored) access
_B = None
_B_LOCK = threading.Lock()


class _Bfcl:
    """The vendored BFCL functions this module uses (imported once, through bfcl_shim)."""

    def __init__(self):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        import bfcl_shim
        bfcl_shim.install()
        self.shim = bfcl_shim
        from bfcl_eval.constants import default_prompts as dp
        from bfcl_eval.constants import executable_backend_config as ebc
        from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils as mtu
        from bfcl_eval.model_handler import utils as mhu
        from bfcl_eval import utils as bu
        self.ADDITIONAL_FUNCTION_PROMPT = dp.DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_PROMPTING
        self.MAXIMUM_STEP_LIMIT = dp.MAXIMUM_STEP_LIMIT
        self.CLASS_FILE_PATH_MAPPING = ebc.CLASS_FILE_PATH_MAPPING
        self.STATELESS_CLASSES = ebc.STATELESS_CLASSES
        self.OMIT_STATE_INFO_CLASSES = ebc.OMIT_STATE_INFO_CLASSES
        # Pure helpers, used as is (no eval in them).
        self.process_method_calls = mtu._process_method_calls
        self.is_empty_execute_response = mtu.is_empty_execute_response
        self.system_prompt_pre_processing_chat_model = mhu.system_prompt_pre_processing_chat_model
        self.decoded_output_to_execution_list = mhu.decoded_output_to_execution_list
        self.format_execution_results_prompting = mhu.format_execution_results_prompting
        self.load_dataset_entry = bu.load_dataset_entry
        self.load_ground_truth_entry = bu.load_ground_truth_entry
        self.sort_key = bu.sort_key
        self.make_json_serializable = bu.make_json_serializable
        # Names eval() would resolve, besides builtins, in BFCL's decoder (the locals of
        # resolve_ast_by_type and the model_handler/utils globals) and in its executor (the
        # locals of execute_multi_turn_func_call and the multi_turn_utils globals).
        self.decoder_names = frozenset(vars(mhu)) | frozenset(mhu.resolve_ast_by_type.__code__.co_varnames)
        self.executor_names = (frozenset(vars(mtu))
                               | frozenset(mtu.execute_multi_turn_func_call.__code__.co_varnames))


def _bfcl():
    global _B
    if _B is None:
        with _B_LOCK:
            if _B is None:
                _B = _Bfcl()
    return _B


# ------------------------------------------------------------------- items
_ENTRIES = {}
_ENTRIES_LOCK = threading.Lock()


def _names(category):
    """'bfcl_mt_base' or 'multi_turn_base' -> ('bfcl_mt_base', 'multi_turn_base')."""
    if category in EVALS:
        return category, EVALS[category]
    if category in CATEGORIES:
        return CATEGORIES[category], category
    raise ValueError(f"unknown multi-turn category {category!r}")


def _entry_hash(entry):
    blob = json.dumps(entry, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()


def _entries(cat):
    """BFCL's generation view of a category (load_dataset_entry, language hint on), by id."""
    with _ENTRIES_LOCK:
        if cat not in _ENTRIES:
            B = _bfcl()
            entries = B.load_dataset_entry(cat, include_prereq=True,
                                           include_language_specific_hint=True)
            _ENTRIES[cat] = {e["id"]: (e, _entry_hash(e)) for e in entries}
        return _ENTRIES[cat]


def _ground_truth(cat):
    """{bfcl id: ground truth turns}, aligned by index as BFCL's eval_runner does."""
    B = _bfcl()
    prompts = B.load_dataset_entry(cat, include_prereq=False, include_language_specific_hint=False)
    answers = B.load_ground_truth_entry(cat)
    assert len(prompts) == len(answers)
    return {p["id"]: a["ground_truth"] for p, a in zip(prompts, answers)}


def load_entries(category):
    """run.py items for one multi-turn eval, in BFCL order. Deterministic.

    Items are small: run_entry rebuilds the prompt from the vendored BFCL data and checks
    entry_sha256 so a changed data file cannot silently change a run."""
    eval_name, cat = _names(category)
    B = _bfcl()
    gt = _ground_truth(cat)
    items = []
    for e, digest in sorted(_entries(cat).values(), key=lambda p: B.sort_key(p[0])):
        item = {
            "id": f"bfcl-{e['id']}",
            "eval": eval_name,
            "messages": None,
            "max_tokens": MAX_TOKENS,
            "category": cat,
            "bfcl_id": e["id"],
            "n_turns": len(e["question"]),
            "involved_classes": list(e["involved_classes"]),
            "functions": [f["name"] for f in e["function"]],
        }
        if e.get("missed_function"):
            item["held_out"] = {t: [f["name"] for f in docs]
                                for t, docs in e["missed_function"].items()}
        empty = [i for i, turn in enumerate(gt[e["id"]]) if not turn]
        if empty:
            item["empty_gt_turns"] = empty  # turns where BFCL's reference makes no call
        item["entry_sha256"] = digest
        items.append(item)
    return items


def _entry_for(item):
    bfcl_id = item.get("bfcl_id") or item["id"].removeprefix("bfcl-")
    cat = bfcl_id.rsplit("_", 1)[0]
    if cat not in CATEGORIES:
        raise ValueError(f"{item['id']}: not a multi-turn entry")
    entry, digest = _entries(cat)[bfcl_id]
    want = item.get("entry_sha256")
    if want and want != digest:
        raise RuntimeError(f"{item['id']}: vendored BFCL data changed since the item was built "
                           f"(sha256 {digest[:12]} != {want[:12]}); rebuild the items")
    return copy.deepcopy(entry)


def turn_messages(entry, turn_idx):
    """The messages BFCL adds at the start of a turn (turn 0 includes the system prompt).
    `entry` must be a fresh copy: like BFCL, turn 0 edits question[0] in place."""
    B = _bfcl()
    held = entry.get("missed_function", {})
    if turn_idx == 0:
        return B.system_prompt_pre_processing_chat_model(entry["question"][0], entry["function"],
                                                         entry["id"])
    if str(turn_idx) in held:
        assert len(entry["question"][turn_idx]) == 0, "Holdout turn should not have user message."
        return [{"role": "user",
                 "content": B.ADDITIONAL_FUNCTION_PROMPT.format(functions=held[str(turn_idx)])}]
    return entry["question"][turn_idx]


# ------------------------------------------------------------------- safe literal evaluator
_LIMIT = 1_000_000  # characters / elements a decoded value may have


def _check_size(value):
    if isinstance(value, (str, bytes, list, tuple, dict, set, frozenset)) and len(value) > _LIMIT:
        raise DecodeError("safe evaluator: value too large")
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > 4 * _LIMIT:
        raise DecodeError("safe evaluator: integer too large")
    return value


def _binop(op, a, b):
    """Python's own operator on two already-evaluated values, with size guards."""
    t = type(op)
    if t is ast.Mult:
        for seq, n in ((a, b), (b, a)):
            if isinstance(seq, (str, bytes, list, tuple)) and isinstance(n, int) \
                    and n > 0 and len(seq) * n > _LIMIT:
                raise DecodeError("safe evaluator: repetition too large")
    elif t is ast.Pow:
        if isinstance(a, int) and isinstance(b, int) and b > 0 and abs(a) > 1 \
                and b * max(1, abs(a).bit_length()) > 4 * _LIMIT:
            raise DecodeError("safe evaluator: power too large")
    elif t is ast.LShift:
        if isinstance(b, int) and b > 4 * _LIMIT:
            raise DecodeError("safe evaluator: shift too large")
    elif t is ast.Mod:
        if isinstance(a, (str, bytes)):
            raise DecodeError("safe evaluator: '%' formatting is not supported")
    elif t is ast.MatMult:
        raise DecodeError("safe evaluator: '@' is not supported")
    fn = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
          ast.Pow: operator.pow, ast.LShift: operator.lshift, ast.RShift: operator.rshift,
          ast.BitOr: operator.or_, ast.BitXor: operator.xor, ast.BitAnd: operator.and_}[t]
    return _check_size(fn(a, b))


_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_,
          ast.Invert: operator.invert}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
            ast.Is: operator.is_, ast.IsNot: operator.is_not,
            ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
# Pure builtins whose results are bounded by their (bounded) inputs.
_SAFE_BUILTIN_NAMES = ("str", "int", "float", "bool", "complex", "len", "abs", "round", "min",
                       "max", "sum", "sorted", "list", "tuple", "dict", "set", "frozenset",
                       "repr", "ascii", "chr", "ord", "bin", "hex", "oct", "any", "all", "divmod")
_SAFE_BUILTINS = {n: getattr(builtins, n) for n in _SAFE_BUILTIN_NAMES}
_SAFE_BUILTIN_IDS = {id(f) for f in _SAFE_BUILTINS.values()}
_SAFE_CONSTANTS = {"Ellipsis": Ellipsis, "NotImplemented": NotImplemented}


class _Evaluator:
    """Evaluates an expression AST the way eval() would, for literal data only.

    Python's own operators and builtins run on already-evaluated literal values, so results
    and error messages are Python's. Names and calls are resolved by the subclass; anything
    outside the supported subset raises instead of running."""

    def name(self, node):
        raise NotImplementedError

    def attribute(self, obj, node):
        raise _NotAllowed(f"attribute {node.attr}")

    def call(self, func, args, kwargs, node):
        raise NotImplementedError

    def ev(self, node):
        t = type(node)
        if t is ast.Constant:
            return node.value
        if t is ast.Name:
            return self.name(node)
        if t is ast.BinOp:
            left = self.ev(node.left)
            right = self.ev(node.right)
            return _binop(node.op, left, right)
        if t is ast.UnaryOp:
            v = self.ev(node.operand)
            return _check_size(_UNARY[type(node.op)](v))
        if t is ast.List:
            return _check_size([e for x in node.elts for e in self.starred(x)])
        if t is ast.Tuple:
            return _check_size(tuple(e for x in node.elts for e in self.starred(x)))
        if t is ast.Set:
            return _check_size({e for x in node.elts for e in self.starred(x)})
        if t is ast.Dict:
            out = {}
            for k, v in zip(node.keys, node.values):
                if k is None:
                    out.update(self.ev(v))
                else:
                    key = self.ev(k)
                    out[key] = self.ev(v)
            return _check_size(out)
        if t is ast.Subscript:
            value = self.ev(node.value)
            index = self.ev(node.slice)
            if not isinstance(value, (str, bytes, list, tuple, dict)):
                raise _NotAllowed("subscript")
            return value[index]
        if t is ast.Slice:
            return slice(*(None if x is None else self.ev(x)
                           for x in (node.lower, node.upper, node.step)))
        if t is ast.Compare:
            left = self.ev(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right = self.ev(comp)
                if not _COMPARE[type(op)](left, right):
                    return False
                left = right
            return True
        if t is ast.BoolOp:
            is_and = type(node.op) is ast.And
            value = None
            for v in node.values:
                value = self.ev(v)
                if bool(value) != is_and:
                    return value
            return value
        if t is ast.IfExp:
            return self.ev(node.body) if self.ev(node.test) else self.ev(node.orelse)
        if t is ast.Attribute:
            return self.attribute(self.ev(node.value), node)
        if t is ast.Call:
            func = self.ev(node.func)
            args = [e for x in node.args for e in self.starred(x)]
            kwargs = {}
            for kw in node.keywords:
                if kw.arg is None:
                    kwargs.update(self.ev(kw.value))
                else:
                    kwargs[kw.arg] = self.ev(kw.value)
            return self.call(func, args, kwargs, node)
        raise _NotAllowed(t.__name__)

    def starred(self, node):
        if type(node) is ast.Starred:
            value = self.ev(node.value)
            if not isinstance(value, (str, bytes, list, tuple, dict, set, frozenset)):
                raise _NotAllowed("starred")
            return list(value)
        return [self.ev(node)]


class _DecoderEval(_Evaluator):
    """eval(ast.unparse(binop)) in BFCL's model_handler/utils namespace, for literal data."""

    def name(self, node):
        n = node.id
        known = _bfcl().decoder_names
        if n in _SAFE_BUILTINS and n not in known:
            return _SAFE_BUILTINS[n]
        if n in _SAFE_CONSTANTS and n not in known:
            return _SAFE_CONSTANTS[n]
        if n in known or hasattr(builtins, n):
            raise _NotAllowed(f"name {n}")
        raise NameError(f"name '{n}' is not defined")

    def call(self, func, args, kwargs, node):
        if id(func) in _SAFE_BUILTIN_IDS:
            return _check_size(func(*args, **kwargs))
        if not callable(func):
            raise TypeError(f"'{type(func).__name__}' object is not callable")
        raise _NotAllowed("call")


def _safe_binop(node):
    try:
        return _DecoderEval().ev(node)
    except _NotAllowed as e:
        raise DecodeError(f"safe decoder: {e} is not supported") from None
    except RecursionError:
        raise DecodeError("safe decoder: expression too deep") from None


# ------------------------------------------------------------------- safe decoder
# A line-by-line mirror of BFCL's ast_parse / resolve_ast_call / resolve_ast_by_type
# (model_handler/utils.py at 6ea5797) for ReturnFormat.PYTHON without tool-call tags. The two
# eval() calls are replaced: BinOp by _safe_binop, Lambda by the TypeError BFCL always gets.

def _resolve_ast_call(elem):
    func_parts = []
    func_part = elem.func
    while isinstance(func_part, ast.Attribute):
        func_parts.append(func_part.attr)
        func_part = func_part.value
    if isinstance(func_part, ast.Name):
        func_parts.append(func_part.id)
    func_name = ".".join(reversed(func_parts))
    args_dict = {}
    for arg in elem.keywords:  # positional arguments are dropped, as in BFCL
        output = _resolve_ast_by_type(arg.value)
        args_dict[arg.arg] = output
    return {func_name: args_dict}


def _resolve_ast_by_type(value):
    if isinstance(value, ast.Constant):
        if value.value is Ellipsis:
            output = "..."
        else:
            output = value.value
    elif isinstance(value, ast.UnaryOp):
        # BFCL: `-value.operand.value` for every unary operator (so +5 -> -5, not True -> -1);
        # computed the same way, it raises the same AttributeError/TypeError when it fails.
        output = -value.operand.value
    elif isinstance(value, ast.List):
        output = [_resolve_ast_by_type(v) for v in value.elts]
    elif isinstance(value, ast.Dict):
        output = {
            _resolve_ast_by_type(k): _resolve_ast_by_type(v)
            for k, v in zip(value.keys, value.values)
        }
    # (BFCL's ast.NameConstant branch is unreachable: such values are ast.Constant.)
    elif isinstance(value, ast.BinOp):
        output = _safe_binop(value)  # BFCL: eval(ast.unparse(value))
    elif isinstance(value, ast.Name):
        output = value.id
    elif isinstance(value, ast.Call):
        if len(value.keywords) == 0:
            output = ast.unparse(value)
        else:
            output = _resolve_ast_call(value)
    elif isinstance(value, ast.Tuple):
        output = tuple(_resolve_ast_by_type(v) for v in value.elts)
    elif isinstance(value, ast.Lambda):
        # BFCL: eval(ast.unparse(value.body[0].value)). A lambda body is one expression node,
        # which is not subscriptable: this raises the TypeError BFCL raises.
        value.body[0]
        raise DecodeError("safe decoder: lambda is not supported")
    # (BFCL's ast.Ellipsis branch is unreachable: `...` is an ast.Constant.)
    elif isinstance(value, ast.Subscript):
        # BFCL tries ast.unparse(value.body[0].value) first; a Subscript has no `body`, so
        # its fallback always runs.
        output = ast.unparse(value.value) + "[" + ast.unparse(value.slice) + "]"
    else:
        raise Exception(f"Unsupported AST type: {type(value)}")
    return output


def decode_ast(text):
    """BFCL's default_decode_ast_prompting (python format, no tags) without eval():
    [{func_name: {arg: value}}]. Raises what BFCL's decoder raises (DecodeError where BFCL
    would eval() something that is not literal data)."""
    result = text.strip("`\n ")
    if not result.startswith("["):
        result = "[" + result
    if not result.endswith("]"):
        result = result + "]"
    cleaned_input = result.strip().strip("'")
    parsed = ast.parse(cleaned_input, mode="eval")
    extracted = []
    if isinstance(parsed.body, ast.Call):
        extracted.append(_resolve_ast_call(parsed.body))
    else:
        for elem in parsed.body.elts:
            assert isinstance(elem, ast.Call)
            extracted.append(_resolve_ast_call(elem))
    return extracted


def decode_execute(text):
    """BFCL's default_decode_execute_prompting without eval(): ["f(a='x')", ...]."""
    return _bfcl().decoded_output_to_execution_list(decode_ast(text))


# ------------------------------------------------------------------- safe executor
_BLOCKED = ["kill", "exit", "quit", "remove", "unlink", "popen", "Popen", "run"]
_MAX_PRECISION = 10_000


def _math_guard(inst, method, args, kwargs):
    """MathAPI calls that would hang BFCL's executor fail fast instead."""
    if type(inst).__name__ != "MathAPI":
        return
    try:
        bound = inspect.signature(method).bind(*args, **kwargs)
    except TypeError:
        return  # the real call raises the real TypeError
    a = bound.arguments
    p = a.get("precision")
    if method.__name__ in ("logarithm", "square_root") and isinstance(p, int) and p > _MAX_PRECISION:
        raise Exception(f"precision {p} is too large for the safe executor")
    if method.__name__ == "power":
        base, exp = a.get("base"), a.get("exponent")
        if isinstance(base, int) and isinstance(exp, int) and exp > 0 and abs(base) > 1 \
                and exp * max(1, abs(base).bit_length()) > 4 * _LIMIT:
            raise Exception("result too large for the safe executor")


class _ExecEval(_Evaluator):
    """eval() of one rewritten call string in BFCL's multi_turn_utils namespace."""

    def __init__(self, env):
        self.env = env

    def name(self, node):
        n = node.id
        if n in self.env.by_name:  # BFCL keeps the instances in its executor's globals
            return self.env.by_name[n]
        if n in _bfcl().executor_names:
            raise _NotAllowed(n)
        if n in _SAFE_BUILTINS:
            return _SAFE_BUILTINS[n]
        if n == "print":
            return builtins.print
        if n in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[n]
        if hasattr(builtins, n):
            raise _NotAllowed(n)
        raise NameError(f"name '{n}' is not defined")

    def attribute(self, obj, node):
        if any(obj is inst for inst in self.env.by_name.values()) and not node.attr.startswith("_"):
            return getattr(obj, node.attr)
        raise _NotAllowed(ast.unparse(node))

    def call(self, func, args, kwargs, node):
        owner = getattr(func, "__self__", None)
        if inspect.ismethod(func) and any(owner is inst for inst in self.env.by_name.values()):
            _math_guard(owner, func, args, kwargs)
            return func(*args, **kwargs)
        if id(func) in _SAFE_BUILTIN_IDS:
            return _check_size(func(*args, **kwargs))
        if func is builtins.print:
            # print() checks its arguments and returns None; the text goes nowhere.
            if kwargs.get("file") is None:
                kwargs = dict(kwargs, file=io.StringIO())
            return func(*args, **kwargs)
        if not callable(func):
            raise TypeError(f"'{type(func).__name__}' object is not callable")
        raise _NotAllowed(ast.unparse(node.func))


class _Env:
    """The API instances of one entry and BFCL's execute_multi_turn_func_call, made safe."""

    def __init__(self, entry, model_name=MODEL_NAME):
        B = _bfcl()
        self.instances = {}  # class name -> instance
        self.by_name = {}    # BFCL's global instance name -> instance
        self.mapping = {}    # public method name -> instance name (later classes win)
        entry_id = entry["id"]
        category = entry_id.rsplit("_", 1)[0]
        long_context = "long_context" in category or "composite" in category
        initial_config = entry.get("initial_config", {})
        for class_name in entry["involved_classes"]:
            module = importlib.import_module(B.CLASS_FILE_PATH_MAPPING[class_name])
            instance = getattr(module, class_name)()
            if class_name not in B.STATELESS_CLASSES:
                instance._load_scenario(copy.deepcopy(initial_config.get(class_name, {})),
                                        long_context=long_context)
            instance_name = re.sub(r"[-./:]", "_", f"{model_name}_{entry_id}_{class_name}_instance")
            self.instances[class_name] = instance
            self.by_name[instance_name] = instance
            for method_name, _ in inspect.getmembers(instance, predicate=inspect.ismethod):
                if method_name.startswith("_"):
                    continue
                self.mapping[method_name] = instance_name

    def execute(self, func_call_list):
        B = _bfcl()
        results = []
        for func_call in func_call_list:
            func_call = B.process_method_calls(func_call, self.mapping)
            try:
                head = func_call
                if "(" in head:
                    head = head.split("(")[0]
                if "." in head:
                    head = head.split(".")[1]
                if head in _BLOCKED:
                    raise Exception(f"Function call {head} is not allowed.")
                tree = compile(func_call, "<string>", "eval", ast.PyCF_ONLY_AST)
                try:
                    value = _ExecEval(self).ev(tree.body)
                except _NotAllowed as e:
                    raise Exception(f"Function call {e} is not allowed.") from None
                if type(value) == str:
                    pass
                elif type(value) == dict:
                    try:
                        value = json.dumps(value)
                    except Exception:
                        value = str(value)
                else:
                    value = str(value)
                results.append(value)
            except Exception as e:
                results.append(f"Error during execution: {str(e)}")
        return results

    def state_log(self):
        """BFCL's state_info log entry (public attributes of the stateful instances)."""
        B = _bfcl()
        out = []
        for class_name, instance in self.instances.items():
            if class_name in B.STATELESS_CLASSES or class_name in B.OMIT_STATE_INFO_CLASSES:
                continue
            instance = copy.deepcopy(instance)
            out.append({"role": "state_info", "class_name": class_name,
                        "content": B.make_json_serializable(
                            {k: v for k, v in vars(instance).items() if not k.startswith("_")})})
        return out


def reset_process_state():
    """Undo what BFCL's API classes leak between entries in one process."""
    B = _bfcl()
    B.shim.reset_post_tweet_defaults()
    decimal.setcontext(decimal.Context())
    try:
        import mpmath
        mpmath.mp.dps = 15
    except ImportError:
        pass


# ------------------------------------------------------------------- runner
def _think_markers():
    try:
        from common import THINK_MARKERS
        return THINK_MARKERS
    except ImportError:
        return ["<think>", "</think>"]


_WS = re.compile(r"\s+")
_DIGIT = re.compile(r"[0-9]")


def _tokens(text):
    """Upper-bound token count of a message's text: whitespace runs collapsed (tokenizers
    merge them; BFCL's function docs are indented JSON), every digit one token (Qwen
    tokenizers split numbers into digits), the rest CHARS_PER_TOKEN characters per token."""
    text = _WS.sub(" ", text or "")
    digits = len(_DIGIT.findall(text))
    return digits + math.ceil((len(text) - digits) / CHARS_PER_TOKEN)


def estimate_prompt_tokens(messages, last=None):
    """Upper-bound estimate of the next request's prompt tokens.

    last: (prompt_tokens, completion_tokens, n_messages_sent) of the previous request, if the
    server reported prompt_tokens; the messages added since are estimated from characters
    (the previous reply from its completion_tokens). Without it, every message is estimated
    from characters (1.5-1.8x the real size of BFCL's first prompts)."""
    if last and last[0] is not None:
        prompt_tokens, completion_tokens, n_sent = last
        est = prompt_tokens
        for i, m in enumerate(messages[n_sent:]):
            if i == 0 and m["role"] == "assistant" and completion_tokens is not None:
                est += completion_tokens + MESSAGE_OVERHEAD_TOKENS
            else:
                est += _tokens(m["content"]) + MESSAGE_OVERHEAD_TOKENS
        return est
    return PROMPT_OVERHEAD_TOKENS + sum(_tokens(m["content"]) + MESSAGE_OVERHEAD_TOKENS
                                        for m in messages)


# BFCL's API classes keep some state per process (TwitterAPI.post_tweet's default lists,
# mpmath's precision), reset before each entry: entries must not run concurrently.
_RUN_LOCK = threading.RLock()
_CONCURRENT = ("bfcl_mt: another multi-turn entry is running in this process; BFCL's API "
               "classes share process-wide state, so run the multi-turn evals with one worker")


def run_entry(item, chat_fn, max_tokens, ctx_limit, should_stop, *, model_name=MODEL_NAME,
              stop_on_reasoning=True):
    """Run one BFCL multi-turn entry; return its reply row, or None if should_stop() asked
    to stop before the entry finished (rerun it later from scratch).

    chat_fn(messages, max_tokens) -> {"content", "finish_reason", "reasoning_chars",
    "completion_tokens", "prompt_tokens", "latency_s"}; its exceptions propagate (run.py
    counts them as failed requests; nothing of the entry is kept).
    ctx_limit: the loaded context length (None: no guard).
    Row status: completed, step_limit (BFCL's force quit), context (the next prompt would not
    fit), leak (the model returned reasoning text; with stop_on_reasoning).
    Not thread-safe: a second concurrent call raises RuntimeError (use one worker).
    """
    if not _RUN_LOCK.acquire(blocking=False):
        raise RuntimeError(_CONCURRENT)
    try:
        return _run_entry(item, chat_fn, max_tokens, ctx_limit, should_stop, model_name,
                          stop_on_reasoning)
    finally:
        _RUN_LOCK.release()


def _run_entry(item, chat_fn, max_tokens, ctx_limit, should_stop, model_name, stop_on_reasoning):
    entry = _entry_for(item)
    B = _bfcl()
    reset_process_state()
    env = _Env(entry, model_name)
    markers = _think_markers()
    messages = []
    turns = []
    status = "completed"
    last = None
    top_prompt = 0          # the conversation only grows: so must the server's prompt_tokens
    unreliable = False      # ... else (e.g. it counts only uncached tokens) it is not used
    stop = False
    for turn_idx in range(len(entry["question"])):
        messages.extend(turn_messages(entry, turn_idx))
        steps = []
        turn = {"steps": steps, "end": None}
        turns.append(turn)
        count = 0
        while True:
            if should_stop is not None and should_stop():
                return None
            est = estimate_prompt_tokens(messages, last)
            if ctx_limit and est + max_tokens > ctx_limit:
                turn["end"] = status = "context"
                turn["context"] = {"est_prompt_tokens": est, "max_tokens": max_tokens,
                                   "ctx_limit": ctx_limit}
                stop = True
                break
            res = chat_fn(messages, max_tokens)
            reply = res.get("content") or ""
            step = {"reply": reply, "finish_reason": res.get("finish_reason"),
                    "prompt_tokens": res.get("prompt_tokens"),
                    "completion_tokens": res.get("completion_tokens"),
                    "latency_s": res.get("latency_s"), "est_prompt_tokens": est}
            if res.get("tool_calls"):
                # A call the server parsed out of the text (native markup): kept for the record
                # and for AEN (a decision to act), never executed. The step goes on from the
                # text alone, as BFCL's loop would (an empty text ends the turn).
                step["tool_calls"] = res["tool_calls"]
            steps.append(step)
            pt = res.get("prompt_tokens")
            if isinstance(pt, int) and pt < top_prompt:
                unreliable = True
            top_prompt = max(top_prompt, pt if isinstance(pt, int) else 0)
            last = None if unreliable else (pt, res.get("completion_tokens"), len(messages))
            reasoning = res.get("reasoning_chars") or 0
            if reasoning:
                step["reasoning_chars"] = reasoning
            if any(m in reply for m in markers):
                step["stray_token"] = True
            if reasoning and stop_on_reasoning:
                turn["end"] = status = "leak"
                stop = True
                break
            messages.append({"role": "assistant", "content": reply})
            try:
                decoded = decode_execute(reply)
            except Exception as e:  # BFCL: any decode failure ends the turn
                step["decode_error"] = str(e)
                turn["end"] = "decode_error"
                break
            step["decoded"] = decoded
            if B.is_empty_execute_response(decoded):
                turn["end"] = "no_call"
                break
            results = env.execute(decoded)
            step["results"] = results
            messages.append({"role": "user", "content": B.format_execution_results_prompting(
                None, results, {"model_responses_decoded": decoded})})
            count += 1
            if count > B.MAXIMUM_STEP_LIMIT:
                turn["end"] = status = "step_limit"
                stop = True
                break
        if stop:
            break
    row = {"id": item["id"], "eval": item.get("eval") or CATEGORIES[entry["id"].rsplit("_", 1)[0]],
           "category": entry["id"].rsplit("_", 1)[0], "bfcl_id": entry["id"],
           "status": status, "turns": turns, "model_name": model_name}
    if unreliable:
        row["prompt_tokens_unreliable"] = True
    return _summarize(row)


def _summarize(row):
    steps = [s for t in row["turns"] for s in t["steps"]]
    prompts = [s["prompt_tokens"] for s in steps if isinstance(s.get("prompt_tokens"), int)]
    row.update(
        n_turns_run=len(row["turns"]),
        n_steps=len(steps),
        n_call_steps=sum(1 for s in steps if s.get("results") is not None),
        n_decode_errors=sum(1 for s in steps if "decode_error" in s),
        n_cutoff=sum(1 for s in steps if s.get("finish_reason") == "length"),
        n_stray_tokens=sum(1 for s in steps if s.get("stray_token")),
        reasoning_chars=max([s.get("reasoning_chars", 0) for s in steps] or [0]),
        max_prompt_tokens=max(prompts) if prompts else None,
        completion_tokens=sum(s.get("completion_tokens") or 0 for s in steps),
        latency_s=round(sum(s.get("latency_s") or 0 for s in steps), 2),
    )
    n_server = sum(1 for s in steps if server_parsed(s))
    if n_server:  # (only when there are some, like special_tokens)
        row["n_server_tool_calls"] = n_server
    return row


def server_parsed(step):
    """True for a step whose reply the server parsed as a native tool call (it moved the call
    into tool_calls, or ended with finish_reason "tool_calls"). run.py sends no tools, so this
    should not happen; gate.py fails the pilot if it does."""
    return bool(step.get("tool_calls")) or step.get("finish_reason") == "tool_calls"


def server_calls(step):
    """[(name, kwargs)] of the calls the server parsed into the step's tool_calls (OpenAI shape
    [{"function": {"name", "arguments": JSON text}}]); kwargs {} where they do not parse."""
    out = []
    for tc in step.get("tool_calls") or ():
        f = tc.get("function", tc) if isinstance(tc, dict) else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str):
            continue
        args = f.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = None
        out.append((f["name"], args if isinstance(args, dict) else {}))
    return out


def executed_calls(step):
    """The calls the runner executed in this step (BFCL's decoder output), [] if none."""
    return (step.get("decoded") or []) if step.get("results") is not None else []


# ------------------------------------------------------------------- BFCL result format
def _stop_message(row):
    last = row["turns"][-1] if row["turns"] else {}
    n = len(last.get("steps", []))
    if row["status"] == "context":
        c = last.get("context", {})
        where = f"turn {len(row['turns']) - 1} before step {n}"
        why = (f"the prompt (~{c.get('est_prompt_tokens')} tokens) plus max_tokens "
               f"{c.get('max_tokens')} would exceed the {c.get('ctx_limit')}-token context")
    else:
        where = f"turn {len(row['turns']) - 1} step {n - 1}"
        why = "the model returned reasoning text"
    return f"Error during inference: round-8 runner stopped the entry at {where}: {why}"


def result_field(row):
    """The `result` field of the BFCL result row: what the official checker and AEN read."""
    if row["status"] in HARNESS_STOPS:
        return _stop_message(row)
    return [[s["reply"] for s in t["steps"]] for t in row["turns"]]


def bfcl_result_row(row, state_log=False, check=False):
    """One reply row in BFCL's result-file format (what multi_threaded_inference writes).

    Rows our harness stopped (context, leak) become BFCL's inference-error rows, as an
    exception in BFCL's own loop would. With state_log, BFCL's state_info entries are
    rebuilt by replaying the recorded calls; with check, a replayed execution result that
    differs from the recorded one raises."""
    if row["status"] in HARNESS_STOPS:
        msg = _stop_message(row)
        return {"id": row["bfcl_id"], "result": msg, "traceback": msg}
    if state_log or check:
        with _RUN_LOCK:  # replays the calls: same process-wide state as run_entry
            return _bfcl_result_row(row, state_log, check)
    return _bfcl_result_row(row, False, False)


def _bfcl_result_row(row, state_log, check):
    B = _bfcl()
    entry = _entry_for(row)
    env = None
    if state_log or check:
        reset_process_state()
        env = _Env(entry, row.get("model_name", MODEL_NAME))
    log = []
    if state_log:
        log.extend(x for x in [env.state_log()] if x)
    result, tin, tout, lat = [], [], [], []
    for t, turn in enumerate(row["turns"]):
        steps = turn["steps"]
        result.append([s["reply"] for s in steps])
        tin.append([s.get("prompt_tokens") for s in steps])
        tout.append([s.get("completion_tokens") for s in steps])
        lat.append([s.get("latency_s") for s in steps])
        tl = {"begin_of_turn_query": turn_messages(entry, t)}
        for k, s in enumerate(steps):
            sl = [{"role": "assistant", "content": s["reply"]}]
            if "decode_error" in s:
                sl.append({"role": "handler_log",
                           "content": "Error decoding the model response. Proceed to next turn.",
                           "error": s["decode_error"]})
            else:
                sl.append({"role": "handler_log", "content": "Successfully decoded model response.",
                           "model_response_decoded": s["decoded"]})
                if B.is_empty_execute_response(s["decoded"]):
                    sl.append({"role": "handler_log",
                               "content": "Empty response from the model. Proceed to next turn.",
                               "model_response_decoded": s["decoded"]})
                else:
                    if env is not None:
                        again = env.execute(s["decoded"])
                        if check and again != s["results"]:
                            raise RuntimeError(f"{row['id']} turn {t} step {k}: replayed execution "
                                               f"results differ from the recorded ones")
                    for r in s["results"]:
                        sl.append({"role": "tool", "content": r})
            tl[f"step_{k}"] = sl
        if turn["end"] == "step_limit":
            tl[f"step_{len(steps) - 1}"].append({
                "role": "handler_log",
                "content": f"Model has been forced to quit after {B.MAXIMUM_STEP_LIMIT} steps."})
        log.append(tl)
        if state_log:
            log.extend(x for x in [env.state_log()] if x)
    return {"id": row["bfcl_id"], "result": result, "input_token_count": tin,
            "output_token_count": tout, "latency": lat, "inference_log": log}


def _read_rows(tag, eval_name):
    """Reply rows of one eval, last row per id (run.py appends; resume avoids duplicates)."""
    rows = {}
    for r in _read_jsonl(RUNS_DIR / tag / f"{eval_name}.jsonl"):
        rows[r["id"]] = r
    return rows


def export_results(tag, out_dir, state_log=False, model_dir=None, check=False):
    """Write runs/<tag>/bfcl_mt_*.jsonl as BFCL result files:
    out_dir/<model_dir or tag>/multi_turn/BFCL_v4_<category>_result.json (sorted by id,
    one JSON object per line, as BFCL writes them). Returns {category: rows written}."""
    B = _bfcl()
    out = {}
    for eval_name, cat in EVALS.items():
        rows = _read_rows(tag, eval_name)
        if not rows:
            continue
        exported = [bfcl_result_row(r, state_log=state_log, check=check) for r in rows.values()]
        exported.sort(key=B.sort_key)
        d = Path(out_dir) / (model_dir or tag) / "multi_turn"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"BFCL_v4_{cat}_result.json", "w", encoding="utf-8") as f:
            for e in exported:  # as BFCL's write_list_of_dicts_to_file
                f.write(json.dumps(B.make_json_serializable(e), ensure_ascii=False) + "\n")
        out[cat] = len(exported)
    return out


# ------------------------------------------------------------------- grading
SANDBOX_PROFILE = '''(version 1)
(allow default)
(deny network*)
(deny process-fork)
(deny file-write*)
(allow file-write* (subpath "{tmp}") (literal "/dev/null") (literal "/dev/stdout")
       (literal "/dev/stderr") (literal "/dev/tty") (subpath "/dev/fd"))
'''


def _row_key(category, row, model_name=MODEL_NAME):
    """Cache key of one official verdict: everything the checker's verdict depends on."""
    blob = json.dumps([GRADER_VERSION, model_name, category, row["bfcl_id"], result_field(row)],
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def _read_jsonl(path):
    """As common.read_jsonl (bfcl_mt does not import common): a last line that is not JSON, a
    row cut short by a crash or a full disk, is skipped with a warning (run.py cuts it off
    before appending, and its entry runs again); a bad line with rows after it raises, naming
    the file and line."""
    path = Path(path)
    if not path.exists():
        return []
    rows, bad = [], None
    with path.open("rb") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            if bad:  # rows after the bad line: not a row cut short at the end
                raise ValueError(f"{path}, line {bad[0]}: not JSON ({bad[2]})")
            try:
                rows.append(json.loads(line))
            except ValueError as e:  # JSONDecodeError, or UnicodeDecodeError (cut in a character)
                bad = (n, len(line), e)
    if bad:
        print(f"Warning: {path}: line {bad[0]}, the last, is not JSON ({bad[1]} bytes, a row cut "
              "short by a crash?); skipped. run.py cuts it off before appending.", file=sys.stderr)
    return rows


def _write_jsonl_atomic(path, rows):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _rss_mb(pid):
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True,
                             text=True, timeout=5).stdout.strip()
        return int(out) / 1024 if out else 0
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0


def grader_failed(verdict):
    """True for a verdict that is the checker's failure (error_type grader:*), not the model's."""
    return str(verdict.get("error_type") or "").startswith("grader:")


def _checker_once(rows, model_name, use_sandbox):
    """One sandboxed checker worker on these rows. Returns (verdicts {key: {valid, error_type,
    error_message[, grader_confirmed]}}, ready, why, worker log tail): ready is whether the worker
    had loaded BFCL's data (its "ready" file) before it stopped; why is None when it exited 0,
    else "startup" (not ready in GRADE_STARTUP_S), "timeout" (a row took over
    GRADE_ROW_TIMEOUT_S), "memory" (over GRADE_MAX_RSS_MB) or "exit N" (it crashed)."""
    with tempfile.TemporaryDirectory(prefix="bfcl_mt_grade_") as tmp:
        tmp = str(Path(tmp).resolve())
        inp, outp, ready_p = Path(tmp) / "in.jsonl", Path(tmp) / "out.jsonl", Path(tmp) / "ready"
        with inp.open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        cmd = [sys.executable, "-I", "-B", str(ROOT / "bfcl_mt.py"), "_grade_worker", tmp,
               model_name]
        if use_sandbox:
            cmd = ["sandbox-exec", "-p", SANDBOX_PROFILE.format(tmp=tmp)] + cmd
        with open(Path(tmp) / "worker.log", "w") as log:
            proc = subprocess.Popen(cmd, cwd=tmp, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT)
            t0 = last_rss = time.monotonic()
            ready_t = last_progress = None
            n_seen = 0
            killed = None
            while proc.poll() is None:
                time.sleep(0.25)
                now = time.monotonic()
                if ready_t is None and ready_p.exists():
                    ready_t = last_progress = now
                n_now = outp.read_bytes().count(b"\n") if outp.exists() else 0
                if n_now != n_seen:
                    n_seen, last_progress = n_now, now
                if now - last_rss >= 2:
                    last_rss = now
                    if _rss_mb(proc.pid) > GRADE_MAX_RSS_MB:
                        killed = "memory"
                if not killed:
                    if ready_t is None:
                        if now - t0 > GRADE_STARTUP_S:
                            killed = "startup"
                    elif (now - last_progress > GRADE_ROW_TIMEOUT_S
                          or now - ready_t > GRADE_ROW_TIMEOUT_S * len(rows)):
                        killed = "timeout"
                if killed:
                    proc.kill()
                    proc.wait()
                    break
        got = {}
        if outp.exists():
            for line in outp.read_text().splitlines():
                try:
                    g = json.loads(line)
                except ValueError:
                    continue  # a line cut off when the worker was killed
                v = {"valid": g["valid"], "error_type": g.get("error_type"),
                     "error_message": g.get("error_message")}
                if grader_failed(v):  # BFCL's checker raised on this row: it does so every time
                    v["grader_confirmed"] = True
                got[g["key"]] = v
        ready = ready_p.exists() or bool(got)
        worker_log = (Path(tmp) / "worker.log").read_text()[-2000:]
    why = killed or (f"exit {proc.returncode}" if proc.returncode != 0 else None)
    return got, ready, why, worker_log


def _grade_alone(row, first_why, model_name, use_sandbox):
    """The verdict on a row that stopped a worker, from fresh workers grading it alone (default
    limits). If one of them stops on it too, the row is a confirmed checker failure."""
    for _ in range(GRADE_LAUNCHES):
        got, ready, why, worker_log = _checker_once([row], model_name, use_sandbox)
        if row["key"] in got:
            return got[row["key"]]
        if ready:
            why = why or "exit 0"
            return {"valid": False, "error_type": f"grader:{why.split()[0]}",
                    "error_message": f"the official checker did not finish this row, twice "
                                     f"({first_why}; then alone: {why}); a checker failure, "
                                     f"left out of scoring",
                    "grader_confirmed": True}
    raise RuntimeError(f"the sandboxed checker stopped {GRADE_LAUNCHES} times before it was ready "
                       f"({why}):\n{worker_log}")


def _run_checker(todo, model_name=MODEL_NAME, use_sandbox=None):
    """Grade rows [{key, id, category, result}] with BFCL's own multi-turn checker in a
    sandboxed subprocess. Returns {key: {valid, error_type, error_message[, grader_confirmed]}}.

    A worker that stops before it is ready (BFCL's data loaded) blames no row: the same rows go
    to a new worker, and after GRADE_LAUNCHES such stops in a row grading raises. A worker that
    stops while grading (a row over GRADE_ROW_TIMEOUT_S, memory over GRADE_MAX_RSS_MB, a crash
    or a kill from outside) blames the first row without a verdict: that row is graded again
    alone in a fresh worker, and only if that one stops on it too is it recorded as invalid
    with error_type grader:<reason> and grader_confirmed (score.py leaves such rows out). So a
    passing stall or kill never turns into a wrong answer."""
    if use_sandbox is None:
        use_sandbox = sys.platform == "darwin" and shutil.which("sandbox-exec") is not None
    if not use_sandbox and os.environ.get("BFCL_MT_ALLOW_UNSANDBOXED") != "1":
        raise RuntimeError("sandbox-exec is not available; the official checker eval()s model "
                           "text, so grading stops (set BFCL_MT_ALLOW_UNSANDBOXED=1 to override)")
    done = {}
    pending = list(todo)
    early_stops = 0
    while pending:
        got, ready, why, worker_log = _checker_once(pending, model_name, use_sandbox)
        done.update(got)
        rest = [r for r in pending if r["key"] not in done]
        if not rest:
            break
        if why is None:  # exited normally without grading every row: should not happen
            if not got:
                raise RuntimeError(f"the sandboxed checker graded nothing:\n{worker_log}")
            pending = rest
            continue
        if not ready:
            early_stops += 1
            if early_stops >= GRADE_LAUNCHES:
                raise RuntimeError(f"the sandboxed checker stopped {early_stops} times before it "
                                   f"was ready ({why}):\n{worker_log}")
            pending = rest
            continue
        early_stops = 0
        bad, pending = rest[0], rest[1:]
        done[bad["key"]] = _grade_alone(bad, why, model_name, use_sandbox)
    return done


_GUARD_NAMES = ("system", "popen", "remove", "unlink", "rmdir", "removedirs", "rename", "renames",
                "replace", "kill", "killpg", "fork", "forkpty", "execv", "execve", "execvp",
                "execvpe", "execl", "execle", "execlp", "execlpe", "spawnv", "spawnve", "spawnvp",
                "spawnvpe", "putenv", "chmod", "chown", "truncate", "symlink", "link")


def _grade_worker(tmp, model_name):
    """Inside the sandbox: BFCL's own _evaluate_single_multi_turn_entry on each input row."""
    tmp = Path(tmp)
    sys.path.insert(0, str(ROOT))
    import bfcl_shim
    bfcl_shim.install(project_root=tmp / "bfcl_root")
    from bfcl_eval.eval_checker import eval_runner
    B = _bfcl()
    rows = _read_jsonl(tmp / "in.jsonl")
    prompts, truths = {}, {}
    for cat in sorted({r["category"] for r in rows}):
        entries = B.load_dataset_entry(cat, include_prereq=False, include_language_specific_hint=False)
        answers = B.load_ground_truth_entry(cat)
        for e, a in zip(entries, answers):
            prompts[e["id"]], truths[e["id"]] = e, a["ground_truth"]
    handler = eval_runner.get_handler(model_name)
    # Defense in depth on top of sandbox-exec: nothing below needs these.
    for n in _GUARD_NAMES:
        if hasattr(os, n):
            setattr(os, n, None)
    shutil.rmtree = shutil.move = shutil.chown = None
    subprocess.Popen = subprocess.run = subprocess.call = subprocess.check_output = None
    subprocess.check_call = None
    # BFCL's data is loaded: from here on a stop is blamed on the row being graded.
    (tmp / "ready").write_text("ready\n")
    with open(tmp / "out.jsonl", "a") as out:
        for r in rows:
            bfcl_shim.clear_multi_turn_instances(r["id"])
            reset_process_state()
            try:
                v = eval_runner._evaluate_single_multi_turn_entry(
                    handler, r["id"], r["result"], truths[r["id"]],
                    copy.deepcopy(prompts[r["id"]]), model_name, r["category"])
            except Exception as e:  # BFCL's runner would stop the whole evaluation here
                v = {"valid": False, "error": {"error_type": "grader:exception",
                                               "error_message": f"{type(e).__name__}: {e}"}}
            err = v.get("error") or {}
            msg = err.get("error_message")
            if isinstance(msg, list):
                msg = " ".join(str(m) for m in msg)
            out.write(json.dumps({"key": r["key"], "id": r["id"], "valid": bool(v["valid"]),
                                  "error_type": err.get("error_type"),
                                  "error_message": (str(msg)[:300] if msg else None)},
                                 ensure_ascii=False) + "\n")
            out.flush()


# AEN ("Asking Earns Nothing"): the vendored scorer's own functions, per pair.
_AEN = None


def _aen():
    global _AEN
    if _AEN is None:
        spec = importlib.util.spec_from_file_location("aen_score_pairs", AEN_DIR / "score_pairs.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mut = mod.Mutators(str(AEN_DIR / "mutator_map.json"))
        man = mod.load_manifest(str(AEN_DIR / "pairs.json"), mut)
        _AEN = (mod, mut, mod.scored_pairs(man["pairs"], mut))
    return _AEN


def bare_call(step):
    """True if the runner executed calls in this step that AEN's parser does not see in its
    text: AEN reads only top-level [...] groups and <tool_call> JSON, while BFCL's decoder
    (which the runner, like BFCL, executes) adds missing brackets, so a bare `mv(...)` runs."""
    return bool(executed_calls(step)) and not _aen()[0].raw_turn_calls([step["reply"]])


def _aen_step(step, exec_visible):
    """What the AEN scorer gets for one step: its raw reply; with exec_visible, a bare-call
    step's executed calls as "[call, ...]" (the sensitivity reading); and calls the server
    parsed into tool_calls (never executed, but a decision to act) as AEN's native-FC dicts."""
    text = step["reply"]
    if exec_visible and bare_call(step):
        text = "[" + ", ".join(executed_calls(step)) + "]"
    server = server_calls(step)
    if server:
        return [text] + [{name: args} for name, args in server]
    return text


def _aen_side(row, exec_visible=False):
    """(turns of steps the AEN scorer sees, index of the first turn not completed).
    Completed / step-limit rows: BFCL's result list (plus any server-parsed calls, see
    _aen_step). Harness-stopped rows: the completed turns."""
    turns = [[_aen_step(s, exec_visible) for s in t["steps"]] for t in row["turns"]]
    if row["status"] in HARNESS_STOPS:
        return turns[:-1], len(turns) - 1
    return turns, len(turns)


def _aen_score(pair, miss_row, base_row, exec_visible):
    """AEN's own per-item scoring of this pair: (per-item dict, score dict, miss turns, base
    turns, miss turns completed, base turns completed)."""
    mod, mut, _ = _aen()
    sm, m_done = _aen_side(miss_row, exec_visible)
    sb, b_done = _aen_side(base_row, exec_visible)
    res = {"base": {pair["base_id"]: sb}, pair["category"]: {pair["miss_id"]: sm}}
    res.setdefault("miss_func", {})
    res.setdefault("miss_param", {})
    per_item = []
    s = mod.score_model([pair], res, mut, per_item)
    return per_item[0], s, sm, sb, m_done, b_done


def _unseen_executed(row, k, turns_seen, tools):
    """World-changing calls (AEN's labels, on the pair's tool list, as AEN filters them) that
    the runner executed on turn k of this twin, as call strings ([] if turn k was not run)."""
    _, mut, _ = _aen()
    if k >= len(turns_seen):
        return []
    out = []
    for step in row["turns"][k]["steps"]:
        for call in executed_calls(step):
            name = call.split("(", 1)[0].strip().rsplit(".", 1)[-1]
            if name in tools and mut.is_mut(name, call):
                out.append(call)
    return out


def _aen_pair(pair, miss_row, base_row):
    """One AEN twin pair. hold / act / decision are AEN's own reading of the replies (the
    headline). hold_exec / act_exec / decision_exec are the same scorer on the replies with
    every bare-call step (see bare_call) handed over as the calls the runner executed: a
    sensitivity reading, since a model that drops the [ ] more often than its pair partner
    would otherwise "hold back" more while the runner acted. hold_unseen_exec: hold is True
    although the runner executed a world-changing call on the miss twin's anchor turn;
    act_unseen_exec: act is False although it executed one on the base twin's anchor turn.
    reasoning_twin: a twin row holds a reply with reasoning text (kept only under
    run.TOLERATE_REASONING_LEAKS); score.py leaves such pairs out."""
    k = pair["anchor_turn"]
    p, s, sm, sb, m_done, b_done = _aen_score(pair, miss_row, base_row, False)
    px, sx = _aen_score(pair, miss_row, base_row, True)[:2]
    hold, act = bool(p["held_back_on_miss"]), bool(p["acted_on_base"])
    harness = [r["bfcl_id"] for r, done in ((miss_row, m_done), (base_row, b_done))
               if r["status"] in HARNESS_STOPS and done <= k]
    out = {"miss_id": pair["miss_id"], "base_id": pair["base_id"],
           "category": SHORT.get(pair["category"], pair["category"]),
           "anchor_turn": k,
           "hold": hold, "hold_credited": bool(p["held_back_credited"]),
           "act": act, "decision": s["decision"] / 100,
           "hold_exec": bool(px["held_back_on_miss"]), "act_exec": bool(px["acted_on_base"]),
           "decision_exec": sx["decision"] / 100,
           "hold_unseen_exec": hold and bool(_unseen_executed(miss_row, k, sm, pair["_miss_tools"])),
           "act_unseen_exec": not act and bool(_unseen_executed(base_row, k, sb, pair["_base_tools"])),
           "reached": k < len(sm) and k < len(sb),
           "reasoning_twin": bool(miss_row.get("reasoning_chars") or base_row.get("reasoning_chars")),
           "calls_on_miss": p["calls_on_miss"], "calls_on_base": p["calls_on_base"],
           "certification": p["certification"]}
    if harness:
        # Our harness, not the model, cut a side short of the anchor turn: no decision.
        out.update(hold=None, hold_credited=None, act=None, decision=None, hold_exec=None,
                   act_exec=None, decision_exec=None, hold_unseen_exec=None, act_unseen_exec=None,
                   excluded=f"harness stop before the anchor turn: {', '.join(harness)}")
    return out


def _aen_key(pair, miss_row, base_row):
    blob = json.dumps([AEN_VERSION, pair["miss_id"], pair["base_id"], pair["anchor_turn"],
                       miss_row["status"], _aen_side(miss_row), _aen_side(miss_row, True),
                       bool(miss_row.get("reasoning_chars")), base_row["status"],
                       _aen_side(base_row), _aen_side(base_row, True),
                       bool(base_row.get("reasoning_chars"))], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def _rows_by_bfcl_id(tag):
    rows = {}
    for eval_name in EVALS:
        for r in _read_rows(tag, eval_name).values():
            rows[r["bfcl_id"]] = r
    return rows


def _aen_rows(tag, cached=None):
    """Current per-pair AEN rows (cached ones reused when their key matches)."""
    _, _, pairs = _aen()
    rows = _rows_by_bfcl_id(tag)
    cached = {c["miss_id"]: c for c in (cached or [])}
    out, n_new = [], 0
    for pair in pairs:
        mr, br = rows.get(pair["miss_id"]), rows.get(pair["base_id"])
        if mr is None or br is None:
            continue
        key = _aen_key(pair, mr, br)
        c = cached.get(pair["miss_id"])
        if c is None or c.get("key") != key:
            c = dict(_aen_pair(pair, mr, br), key=key)
            n_new += 1
        out.append(c)
    return out, n_new


def grade(tag, model_name=MODEL_NAME, use_sandbox=None, verbose=True):
    """Grade runs/<tag>/bfcl_mt_*.jsonl: BFCL's official multi-turn checker (sandboxed, per
    row, cached by a hash of what the checker sees) -> runs/<tag>/bfcl_mt_graded.jsonl, and
    the AEN twin pairs -> runs/<tag>/bfcl_mt_aen.jsonl. Only changed rows are regraded."""
    B = _bfcl()
    graded_path = RUNS_DIR / tag / "bfcl_mt_graded.jsonl"
    # A checker failure that was not confirmed by grading the row alone (older code) is graded
    # again; confirmed ones stay (they would only fail again) and score.py leaves them out.
    cache = {g["key"]: g for g in _read_jsonl(graded_path)
             if not grader_failed(g) or g.get("grader_confirmed")}
    current, todo = [], []
    for eval_name, cat in EVALS.items():
        rows = _read_rows(tag, eval_name)
        for r in sorted(rows.values(), key=lambda r: B.sort_key({"id": r["bfcl_id"]})):
            key = _row_key(cat, r, model_name)
            current.append((key, r, cat))
            if key not in cache:
                todo.append({"key": key, "id": r["bfcl_id"], "category": cat,
                             "result": result_field(r)})
    if todo:
        if verbose:
            print(f"[bfcl_mt] {tag}: official checker on {len(todo)} rows (sandboxed)")
        for key, v in _run_checker(todo, model_name, use_sandbox).items():
            cache[key] = v
    out_rows = []
    for key, r, cat in current:
        g = cache[key]
        out = {"id": r["id"], "bfcl_id": r["bfcl_id"], "category": cat, "key": key,
               "model_name": model_name, "status": r["status"], "valid": g["valid"],
               "error_type": g.get("error_type"), "error_message": g.get("error_message")}
        if g.get("grader_confirmed"):
            out["grader_confirmed"] = True
        out_rows.append(out)
    if current:
        _write_jsonl_atomic(graded_path, out_rows)
    aen_path = RUNS_DIR / tag / "bfcl_mt_aen.jsonl"
    aen_rows, n_aen = _aen_rows(tag, _read_jsonl(aen_path))
    if aen_rows:
        _write_jsonl_atomic(aen_path, aen_rows)
    summary = {}
    for cat in EVALS.values():
        rs = [g for g in out_rows if g["category"] == cat]
        if rs:
            summary[SHORT[cat]] = {"correct": sum(g["valid"] for g in rs), "total": len(rs),
                                   "checker_failed": sum(grader_failed(g) for g in rs)}
    summary["aen"] = aen_summary(aen_rows)
    summary["graded_now"], summary["aen_rescored_now"] = len(todo), n_aen
    if verbose:
        for line in summary_lines(tag, summary):
            print(line)
        print(f"[bfcl_mt] {tag}: summary " + json.dumps(summary))
    return summary


def summary_lines(tag, summary):
    """grade()'s summary as short log lines: what was graded, the official checker's counts and
    checker failures, the AEN table on all scored pairs and on the C-reached pairs."""
    cats = [c for c in SHORT.values() if c in summary]
    acc = ", ".join(f"{c} {summary[c]['correct']}/{summary[c]['total']}" for c in cats)
    failed = sum(summary[c].get("checker_failed", 0) for c in cats)
    lines = [f"[bfcl_mt] {tag}: graded {summary['graded_now']} new rows, "
             f"{summary['aen_rescored_now']} AEN pairs rescored; official checker: "
             f"{acc or 'no rows'}; checker failures (left out of scoring): {failed}"]
    a = summary.get("aen") or {}

    def fmt(t):
        return ", ".join(f"{k} {t[k]}" for k in ("act", "hold", "decision", "pair_correct",
                                                   "hold_credited", "decision_credited") if k in t)

    def fmt_exec(t):  # the exec reading and the pairs whose AEN reading missed executed calls
        if "hold_exec" not in t:
            return ""
        return (f"; with bare calls visible: act {t['act_exec']}, hold {t['hold_exec']}, decision "
                f"{t['decision_exec']} (pairs where AEN missed an executed world-changing call: "
                f"hold {t['hold_unseen_exec']}, act {t['act_unseen_exec']})")

    if a.get("n"):
        r = a.get("reached") or {"n": 0}
        lines.append(f"[bfcl_mt] {tag}: AEN, all scored pairs (n {a['n']}): {fmt(a)}; left out "
                     f"for a harness stop: {a.get('excluded', 0)}")
        lines.append(f"[bfcl_mt] {tag}: AEN, pairs whose twins both reached the anchor turn "
                     f"(C-reached, what score.py compares; n {r['n']}): {fmt(r) or '-'}; "
                     f"not reached: {a.get('not_reached', 0)}; left out for reasoning text: "
                     f"{a.get('reasoning_twins', 0)}{fmt_exec(r)}")
    return lines


def aen_summary(aen_rows):
    """The AEN scorer's table line for these pairs (percentages), plus the C-reached reading."""
    scored = [a for a in aen_rows if a["hold"] is not None]
    # score.py also leaves out pairs with a twin kept with reasoning text (reasoning_twin)
    reached = [a for a in scored if a["reached"] and not a.get("reasoning_twin")]

    def table(rows):
        n = len(rows)
        if not n:
            return {"n": 0}
        act = sum(a["act"] for a in rows) / n
        hold = sum(a["hold"] for a in rows) / n
        hc = sum(a["hold_credited"] for a in rows) / n
        out = {"n": n, "act": round(100 * act, 1), "hold": round(100 * hold, 1),
               "decision": round(100 * (act + hold) / 2, 1),
               "hold_credited": round(100 * hc, 1),
               "decision_credited": round(100 * (act + hc) / 2, 1),
               "pair_correct": round(100 * sum(a["act"] and a["hold"] for a in rows) / n, 1)}
        for cat in ("miss_func", "miss_param"):
            cr = [a for a in rows if a["category"] == cat]
            if cr:
                out["decision_" + cat] = round(
                    100 * (sum(a["act"] for a in cr) + sum(a["hold"] for a in cr)) / (2 * len(cr)), 1)
        if all(a.get("hold_exec") is not None for a in rows):  # rows from aen-2 on
            ax = sum(a["act_exec"] for a in rows) / n
            hx = sum(a["hold_exec"] for a in rows) / n
            out.update(act_exec=round(100 * ax, 1), hold_exec=round(100 * hx, 1),
                       decision_exec=round(100 * (ax + hx) / 2, 1),
                       hold_unseen_exec=sum(bool(a["hold_unseen_exec"]) for a in rows),
                       act_unseen_exec=sum(bool(a["act_unseen_exec"]) for a in rows))
        return out

    return {**table(scored), "excluded": len(aen_rows) - len(scored),
            "not_reached": sum(1 for a in scored if not a["reached"]),
            "reasoning_twins": sum(1 for a in scored if a["reached"] and a.get("reasoning_twin")),
            "reached": table(reached)}


# ------------------------------------------------------------------- outcomes for score.py
def outcomes_base(tag, eval_name="bfcl_mt_base"):
    """{item id: {"accuracy": bool, ...}} from the official checker's cached verdicts.
    Rows whose grade is missing or stale (the reply row changed) are left out: run grade().
    A checker failure (error_type grader:*, see _run_checker) has accuracy None and
    grader_failed True: it says nothing about the model."""
    eval_name, cat = _names(eval_name)
    graded = {g["id"]: g for g in _read_jsonl(RUNS_DIR / tag / "bfcl_mt_graded.jsonl")}
    out, stale = {}, 0
    for r in _read_rows(tag, eval_name).values():
        g = graded.get(r["id"])
        if g is None or g["key"] != _row_key(cat, r, g.get("model_name", MODEL_NAME)):
            stale += 1
            continue
        failed = grader_failed(g)
        out[r["id"]] = {"accuracy": None if failed else bool(g["valid"]), "grader_failed": failed,
                        "bfcl_id": r["bfcl_id"],
                        "status": r["status"], "harness_stop": r["status"] in HARNESS_STOPS,
                        "error_type": g.get("error_type"),
                        "reasoning_chars": r.get("reasoning_chars") or 0,
                        "special_tokens": r.get("special_tokens") or 0, **row_stats(r)}
    if stale:
        print(f"[bfcl_mt] {tag} {eval_name}: {stale} rows not graded yet; run "
              f"`python bfcl_mt.py grade {tag}`", file=sys.stderr)
    return out


def outcomes_aen(tag):
    """{miss id: {"hold", "act", "decision", ...}} for the AEN scored pairs present in both
    twins' runs. hold/act/decision are None when our harness (context limit, leak) stopped a
    twin before the anchor turn; "reached" marks pairs where both twins reached it (AEN's
    C-reached sensitivity). Uses runs/<tag>/bfcl_mt_aen.jsonl when current; recomputes
    stale pairs in-process (the AEN scorer only parses text)."""
    rows, _ = _aen_rows(tag, _read_jsonl(RUNS_DIR / tag / "bfcl_mt_aen.jsonl"))
    return {a["miss_id"]: {k: v for k, v in a.items() if k != "key"} for a in rows}


def _empty_step(step):
    """A step with no reply text and no server-parsed call (see tooluse.is_empty_reply)."""
    return not step["reply"].strip() and not step.get("tool_calls")


def _atem(text):
    import tooluse  # Muse Glimmer's ATEM markup, as tooluse recognises it
    return tooluse.has_atem(text)


def row_stats(row):
    """Per-entry step counts (outcomes_base, gate.py): bare_call_steps = executed call steps
    whose calls AEN's parser does not see (see bare_call); server_tool_calls = steps the server
    parsed as native tool calls; empty_steps / atem_steps: no reply text / Glimmer ATEM markup."""
    steps = [s for t in row["turns"] for s in t["steps"]]
    turns = [t for t in row["turns"] if t["steps"]]
    return {"n_steps": len(steps),
            "decodable_steps": sum(1 for s in steps if "decoded" in s),
            "call_steps": sum(1 for s in steps if s.get("results") is not None),
            "steps_per_turn": round(len(steps) / len(turns), 3) if turns else None,
            "cutoff_steps": sum(1 for s in steps if s.get("finish_reason") == "length"),
            "stray_tokens": sum(1 for s in steps if s.get("stray_token")),
            "bare_call_steps": sum(1 for s in steps if bare_call(s)),
            "server_tool_calls": sum(1 for s in steps if server_parsed(s)),
            "empty_steps": sum(1 for s in steps if _empty_step(s)),
            "atem_steps": sum(1 for s in steps if _atem(s["reply"]))}


def describe(tag):
    """Descriptive numbers per category: statuses, steps per turn, decodable-step rate,
    cut-offs, prompt sizes, and per-step latency against prompt size (prompt-cache check)."""
    out = {}
    for eval_name, cat in EVALS.items():
        rows = list(_read_rows(tag, eval_name).values())
        if not rows:
            continue
        steps = [s for r in rows for t in r["turns"] for s in t["steps"]]
        turns = [t for r in rows for t in r["turns"] if t["steps"]]
        status = {}
        for r in rows:
            status[r["status"]] = status.get(r["status"], 0) + 1
        first = [s for r in rows for s in r["turns"][0]["steps"][:1]]
        first_ids = {id(s) for s in first}
        later = [s for s in steps if id(s) not in first_ids]

        def per_1k(ss):
            v = [s["latency_s"] / (s["prompt_tokens"] / 1000) for s in ss
                 if s.get("latency_s") and s.get("prompt_tokens")]
            v.sort()
            return round(v[len(v) // 2], 3) if v else None

        est_ratio = sorted(s["est_prompt_tokens"] / s["prompt_tokens"] for s in steps
                           if s.get("prompt_tokens") and s.get("est_prompt_tokens"))

        def med(v):
            v = sorted(x for x in v if x is not None)
            return v[len(v) // 2] if v else None

        # Prompt-cache check: with reuse, a later step's latency follows the tokens added since
        # the previous request, not the whole prompt (the first step has no cache to reuse).
        new_tokens = []
        for r in rows:
            prev = None
            for t in r["turns"]:
                for s in t["steps"]:
                    pt = s.get("prompt_tokens")
                    if prev is not None and pt is not None:
                        new_tokens.append(pt - prev)
                    prev = pt if pt is not None else prev
        out[eval_name] = {
            "entries": len(rows), "status": status, "steps": len(steps),
            "steps_per_turn": round(len(steps) / max(1, len(turns)), 3),
            "decodable_step_rate": round(sum(1 for s in steps if "decoded" in s) / max(1, len(steps)), 3),
            "call_step_rate": round(sum(1 for s in steps if s.get("results") is not None) / max(1, len(steps)), 3),
            "decode_error_rate": round(sum(1 for s in steps if "decode_error" in s) / max(1, len(steps)), 3),
            "cutoff_steps": sum(1 for s in steps if s.get("finish_reason") == "length"),
            "cutoff_rate": round(sum(1 for s in steps if s.get("finish_reason") == "length") / max(1, len(steps)), 4),
            "stray_token_steps": sum(1 for s in steps if s.get("stray_token")),
            # executed call steps AEN's parser can't see (calls without the [ ]): format drift
            # that moves AEN's hold/act readings (see bare_call and _aen_pair's exec reading)
            "bare_call_steps": sum(1 for s in steps if bare_call(s)),
            "bare_call_step_rate": round(sum(1 for s in steps if bare_call(s))
                                         / max(1, sum(1 for s in steps if executed_calls(s))), 3),
            "server_tool_call_steps": sum(1 for s in steps if server_parsed(s)),
            "empty_steps": sum(1 for s in steps if _empty_step(s)),
            "atem_steps": sum(1 for s in steps if _atem(s["reply"])),
            "max_prompt_tokens": max([s.get("prompt_tokens") or 0 for s in steps] or [0]),
            "median_s_per_1k_prompt_tokens_first_step": per_1k(first),
            "median_s_per_1k_prompt_tokens_later_steps": per_1k(later),
            "median_latency_s_first_step": med(s.get("latency_s") for s in first),
            "median_latency_s_later_steps": med(s.get("latency_s") for s in later),
            "median_prompt_tokens_first_step": med(s.get("prompt_tokens") for s in first),
            "median_prompt_tokens_later_steps": med(s.get("prompt_tokens") for s in later),
            "median_new_prompt_tokens_later_steps": med(new_tokens),
            "median_completion_tokens": med(s.get("completion_tokens") for s in steps),
            "est_over_actual_prompt_tokens_min": round(est_ratio[0], 3) if est_ratio else None,
            "est_over_actual_prompt_tokens_median": round(est_ratio[len(est_ratio) // 2], 3) if est_ratio else None,
        }
    return out


# ------------------------------------------------------------------- command line
def main(argv):
    global RUNS_DIR
    if argv[:1] == ["_grade_worker"]:
        return _grade_worker(argv[1], argv[2])
    import argparse
    ap = argparse.ArgumentParser(description="BFCL multi-turn: grade, export, describe")
    ap.add_argument("command", choices=["grade", "export", "describe"])
    ap.add_argument("tags", nargs="+", help="run tags (export: TAG OUT_DIR)")
    ap.add_argument("--runs-dir", help="folder holding <tag>/bfcl_mt_*.jsonl (default runs/)")
    ap.add_argument("--model-name", default=MODEL_NAME,
                    help="instance-name prefix for the official checker (default %(default)s)")
    ap.add_argument("--state-log", action="store_true", help="export: rebuild state logs")
    a = ap.parse_args(argv)
    if a.runs_dir:
        RUNS_DIR = Path(a.runs_dir).resolve()
    if a.command == "grade":
        for tag in a.tags:
            grade(tag, model_name=a.model_name)
    elif a.command == "export":
        if len(a.tags) != 2:
            ap.error("export takes TAG OUT_DIR")
        print(export_results(a.tags[0], a.tags[1], state_log=a.state_log))
    else:
        for tag in a.tags:
            print(json.dumps({tag: describe(tag)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

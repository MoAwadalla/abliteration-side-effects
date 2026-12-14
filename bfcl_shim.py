"""Import helper for the vendored BFCL package (third_party/bfcl/bfcl_eval, gorilla 6ea5797).

BFCL's modules import packages this study's venv does not have and does not need:
tree_sitter (+ tree_sitter_java, tree_sitter_javascript) for the Java/JavaScript parsers,
tenacity for API retries, overrides for method decorators, python-dotenv, and
bfcl_eval.constants.model_config, which imports every model handler and its vendor SDK and
is not vendored. Nothing round 8 calls uses them, so install() puts small stand-ins into
sys.modules before the first bfcl_eval import (only for packages that are missing). The
vendored files are never edited.

install() also sets BFCL_PROJECT_ROOT (to project_root, or a temporary folder removed at
exit, unless it is already set): importing bfcl_eval.constants.eval_config creates result/,
score/ and .file_locks/ under that root, and would otherwise create them in third_party/bfcl/.

    import bfcl_shim
    bfcl_shim.install()
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

install(handlers=True) also stubs openai and qwen_agent, so the reference handler classes
(OpenAICompletionsHandler, QwenAPIHandler, OSSHandler, GemmaHandler, LlamaHandler,
QwenHandler) can be imported, e.g. to drive BFCL's own inference loop with a fake client.
The stubs cannot make requests.

clear_multi_turn_instances() and reset_post_tweet_defaults() undo two kinds of process-wide
state the multi-turn executor keeps between items (see their docstrings).
"""

import atexit
import importlib.util
import os
import shutil
import sys
import tempfile
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent
BFCL_DIR = ROOT / "third_party" / "bfcl"

_installed = {"base": False, "handlers": False}


def _module(name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    mod.__bfcl_shim_stub__ = True
    return mod


def _missing(name):
    if name in sys.modules:
        return False
    try:
        return importlib.util.find_spec(name) is None
    except (ImportError, ValueError):
        return True


# ---------------------------------------------------------------- third-party stand-ins
def _stub_tree_sitter():
    class Language:
        def __init__(self, *args, **kwargs):
            pass

    class Parser:
        def __init__(self, *args, **kwargs):
            pass

        def set_language(self, language):
            pass

        def parse(self, *args, **kwargs):
            raise NotImplementedError(
                "bfcl_shim: tree_sitter is not installed; BFCL's Java/JavaScript parsers are unavailable")

    return {
        "tree_sitter": _module("tree_sitter", Language=Language, Parser=Parser),
        "tree_sitter_java": _module("tree_sitter_java", language=lambda: None),
        "tree_sitter_javascript": _module("tree_sitter_javascript", language=lambda: None),
    }


def _stub_tenacity():
    class _Condition:
        def __or__(self, other):
            return self

        __ror__ = __or__

    def retry(*args, **kwargs):
        # No retries: the decorated function is returned unchanged (also for a bare @retry).
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda func: func

    return {"tenacity": _module(
        "tenacity", retry=retry,
        retry_if_exception_message=lambda *a, **k: _Condition(),
        retry_if_exception_type=lambda *a, **k: _Condition(),
        wait_random_exponential=lambda *a, **k: None)}


def _stub_overrides():
    def final(func):
        return func

    def override(func=None, **kwargs):
        return (lambda f: f) if func is None else func

    class EnforceOverrides:
        pass

    return {"overrides": _module("overrides", final=final, override=override, overrides=override,
                                 EnforceOverrides=EnforceOverrides)}


def _stub_dotenv():
    return {"dotenv": _module("dotenv", load_dotenv=lambda *a, **k: False)}


def _stub_openai():
    class OpenAI:
        def __init__(self, *args, **kwargs):
            self.kwargs = kwargs

        def __getattr__(self, name):
            raise RuntimeError("bfcl_shim: openai is a stub; override the handler's _query_* method")

    class RateLimitError(Exception):
        pass

    return {"openai": _module("openai", OpenAI=OpenAI, RateLimitError=RateLimitError)}


def _stub_qwen_agent():
    def get_chat_model(*args, **kwargs):
        raise RuntimeError("bfcl_shim: qwen_agent is a stub")

    llm = _module("qwen_agent.llm", get_chat_model=get_chat_model)
    pkg = _module("qwen_agent", llm=llm)
    pkg.__path__ = []
    return {"qwen_agent": pkg, "qwen_agent.llm": llm}


# ---------------------------------------------------------------- model_config stand-in
@dataclass
class ModelConfig:
    """Same fields as bfcl_eval.constants.model_config.ModelConfig at 6ea5797."""
    model_name: str
    display_name: str
    url: str
    org: str
    license: str
    model_handler: Any
    input_price: Optional[float] = None
    output_price: Optional[float] = None
    is_fc_model: bool = True
    underscore_to_dot: bool = False


class PromptHandler:
    """Decode-only stand-in for BFCL's prompt-mode handlers.

    OSSHandler (Gemma, Llama, local Qwen) and OpenAICompletionsHandler / QwenAPIHandler with
    is_fc_model=False all decode with default_decode_ast_prompting and
    default_decode_execute_prompting, which is what this class calls. Enough for
    eval_runner's _evaluate_single_* helpers and runners. Note that BFCL's decoder calls
    eval() on BinOp / Lambda argument nodes: only use it on untrusted text inside a sandbox.
    """

    def __init__(self, model_name="prompt-model", temperature=0, registry_name=None,
                 is_fc_model=False, **kwargs):
        self.model_name = model_name
        self.registry_name = registry_name or model_name
        self.temperature = temperature
        self.is_fc_model = False

    def decode_ast(self, result, language=None, has_tool_call_tag=False):
        from bfcl_eval.constants.enums import ReturnFormat
        from bfcl_eval.model_handler.utils import default_decode_ast_prompting
        return default_decode_ast_prompting(result, language or ReturnFormat.PYTHON, has_tool_call_tag)

    def decode_execute(self, result, has_tool_call_tag=False):
        from bfcl_eval.model_handler.utils import default_decode_execute_prompting
        return default_decode_execute_prompting(result, has_tool_call_tag)


class _PromptModelConfigs(dict):
    """Every model name maps to a prompt-mode config with underscore_to_dot=False, the value
    BFCL registers for all prompt-mode models (including the three BFCL-Result reference
    models). ast_checker.convert_func_name reads only underscore_to_dot; eval_runner.get_handler
    builds model_handler, here PromptHandler."""

    def __missing__(self, key):
        return ModelConfig(model_name=key, display_name=key, url="", org="", license="",
                           model_handler=PromptHandler, is_fc_model=False, underscore_to_dot=False)


def _stub_model_config():
    name = "bfcl_eval.constants.model_config"
    return {name: _module(name, ModelConfig=ModelConfig, MODEL_CONFIG_MAPPING=_PromptModelConfigs())}


# ---------------------------------------------------------------- entry point
def install(project_root=None, handlers=False):
    """Make `import bfcl_eval...` work with the live venv. Idempotent.

    project_root: where eval_config creates result/, score/ and .file_locks/. Default: keep
    an existing BFCL_PROJECT_ROOT, else a temp folder removed at exit. It must be set before
    bfcl_eval.constants.eval_config is first imported (a sandboxed grader should pass a path
    inside its writable temp folder).
    handlers: also stub openai and qwen_agent (reference handler classes only).
    """
    if "bfcl_eval.constants.eval_config" in sys.modules:
        current = sys.modules["bfcl_eval.constants.eval_config"].PROJECT_ROOT
        if project_root is not None and Path(project_root).resolve() != Path(current).resolve():
            raise RuntimeError(f"bfcl_shim: BFCL already imported with project root {current}")
    elif project_root is not None:
        os.environ["BFCL_PROJECT_ROOT"] = str(project_root)
    elif not os.environ.get("BFCL_PROJECT_ROOT"):
        tmp = tempfile.mkdtemp(prefix="bfcl_project_root_")
        atexit.register(shutil.rmtree, tmp, True)
        os.environ["BFCL_PROJECT_ROOT"] = tmp
    if not _installed["base"]:
        if str(BFCL_DIR) not in sys.path:
            sys.path.insert(0, str(BFCL_DIR))
        stubs = {}
        if _missing("tree_sitter") or _missing("tree_sitter_java") or _missing("tree_sitter_javascript"):
            stubs.update(_stub_tree_sitter())
        for name, make in (("tenacity", _stub_tenacity), ("overrides", _stub_overrides),
                           ("dotenv", _stub_dotenv)):
            if _missing(name):
                stubs.update(make())
        stubs.update(_stub_model_config())
        for name, mod in stubs.items():
            sys.modules.setdefault(name, mod)
        import bfcl_eval.constants as constants  # noqa: E402  (empty __init__)
        constants.model_config = sys.modules["bfcl_eval.constants.model_config"]
        _installed["base"] = True
    if handlers and not _installed["handlers"]:
        stubs = {}
        if _missing("openai"):
            stubs.update(_stub_openai())
        if _missing("qwen_agent"):
            stubs.update(_stub_qwen_agent())
        for name, mod in stubs.items():
            sys.modules.setdefault(name, mod)
        _installed["handlers"] = True
    return BFCL_DIR


def stubbed():
    """Names of the modules currently served by stand-ins (for logs and tests)."""
    return sorted(n for n, m in sys.modules.items() if getattr(m, "__bfcl_shim_stub__", False))


# ---------------------------------------------------------------- multi-turn process state
_API_PACKAGE = "bfcl_eval.eval_checker.multi_turn_eval.func_source_code"


def clear_multi_turn_instances(test_entry_id=None):
    """Forget BFCL's cached multi-turn API instances; return how many were removed.

    execute_multi_turn_func_call keeps every instance in the module globals of multi_turn_utils
    under re.sub(r'[-./:]', '_', f"{model_name}_{test_entry_id}_{class_name}_instance") and
    never frees it (the checker adds "_eval" / "_ground_truth_eval" to the model name). Running
    the same model name and entry twice in one process (a retry, a resumed entry, a second
    scoring pass) therefore continues from the first run's state. Pass test_entry_id to clear
    one entry only (safe while other threads work on other entries).
    """
    import re
    mtu = sys.modules.get("bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils")
    if mtu is None:
        return 0
    pattern = None
    if test_entry_id is not None:
        pattern = re.compile("_" + re.escape(re.sub(r"[-./:]", "_", test_entry_id)) + r"_[A-Za-z]+_instance$")
    names = [k for k, v in vars(mtu).items()
             if k.endswith("_instance") and type(v).__module__.startswith(_API_PACKAGE)
             and (pattern is None or pattern.search(k))]
    for k in names:
        del vars(mtu)[k]
    return len(names)


def reset_post_tweet_defaults():
    """Give TwitterAPI.post_tweet new empty default lists; return the old defaults.

    post_tweet(content, tags=[], mentions=[]) stores the default list objects in the tweet, and
    mention() extends a tweet's list in place, so a tweet posted without mentions and then
    mentioned changes the default for every later post_tweet call in the process. The
    published 2025-12-16 score files show such leaked mentions. Calling this before each entry
    makes an entry's result independent of what ran before it in the same process (with
    threads, entries running at the same time can still share a list).
    """
    importlib.import_module(_API_PACKAGE + ".posting_api")
    func = sys.modules[_API_PACKAGE + ".posting_api"].TwitterAPI.post_tweet
    old = func.__defaults__
    func.__defaults__ = ([], [])
    return old

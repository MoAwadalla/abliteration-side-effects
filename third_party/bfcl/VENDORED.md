# BFCL, vendored subset

- Source: https://github.com/ShishirPatil/gorilla, directory `berkeley-function-call-leaderboard/bfcl_eval/`
- Commit: `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` (2026-03-23, "[BFCL] Request to add MiniCPM-SALA to
  the leaderboard (#1315)")
- The same code as the PyPI release `bfcl-eval` 2026.3.23: all 183 files of its wheel
  (`bfcl_eval-2026.3.23-py3-none-any.whl`, sha256
  `3bb6dfa5f0c68ad403c9ec50b00db2bb3b4cc9b38ab1ff33f48fe30d853d3a0a`) are byte-identical to this commit.
- Fetched: 2026-12-11
- Licence: Apache License 2.0. `LICENSE` is the gorilla repository's root licence; the package has no
  licence file of its own (its `pyproject.toml` says "Apache 2.0", `bfcl_eval/data/README.md` says
  apache-2.0).

The 72 files below are copied unchanged (each file's git blob id checked against the commit's tree)
and keep the package layout: with `third_party/bfcl` on `sys.path` they import each other as
`bfcl_eval....`. `bfcl_shim.py` (repo root) sets that up and supplies stand-ins for packages this
repo does not install. No vendored file is edited. `SHA256SUMS` lists the same hashes as the table
below (`cd third_party/bfcl && shasum -a 256 -c SHA256SUMS`).

## What is here

Paths are relative to `bfcl_eval/`.

| Part | Files |
|---|---|
| Prompt-mode system prompt and its text | `constants/default_prompts.py` (template, persona, task, call format, multi-turn note, the held-out-function message, `MAXIMUM_STEP_LIMIT = 20`); `model_handler/utils.py` (`formulate_system_prompt`, `system_prompt_pre_processing_chat_model`) |
| Items, function docs, language hint, held-out functions | `utils.py` (`load_dataset_entry`, `load_ground_truth_entry`, `populate_test_cases_with_predefined_functions`, `add_language_specific_hint_to_function_doc`) |
| Prompt-mode decoders | `model_handler/utils.py` (`default_decode_ast_prompting`, `default_decode_execute_prompting`, `ast_parse`), plus `model_handler/parser/` which it imports |
| AST checker (live_simple, multiple) | `eval_checker/ast_eval/ast_checker.py`, `type_convertor/` |
| Multi-turn API classes | `eval_checker/multi_turn_eval/func_source_code/`: `GorillaFileSystem`, `MathAPI`, `MessageAPI`, `TwitterAPI` (posting_api), `TicketAPI`, `TradingBot`, `TravelAPI` (travel_booking), `VehicleControlAPI`, and `long_context.py`, which they import |
| Multi-turn executor and checker | `eval_checker/multi_turn_eval/multi_turn_utils.py` (`execute_multi_turn_func_call`), `eval_checker/multi_turn_eval/multi_turn_checker.py` (`multi_turn_checker`, `state_checker`, `response_checker`) |
| Official scoring loop | `eval_checker/eval_runner.py` (and `eval_runner_helper.py`, `agentic_eval/agentic_checker.py`, `constants/column_headers.py`, which it imports) |
| Reference inference code | `model_handler/base_handler.py` (`inference_multi_turn_prompting`, `inference_single_turn_prompting`), `model_handler/api_inference/openai_completion.py` (`OpenAICompletionsHandler`), `model_handler/api_inference/qwen.py` (`QwenAPIHandler`), `model_handler/local_inference/base_oss_handler.py` (`OSSHandler`), `model_handler/local_inference/{gemma,llama,qwen}.py`, `_llm_response_generation.py` |
| Constants they import | `constants/`: `enums.py`, `type_mappings.py`, `category_mapping.py`, `eval_config.py`, `executable_backend_config.py` |
| Data | `data/BFCL_v4_*.json` for irrelevance (240), live_irrelevance (884), live_simple (258), multiple (200), multi_turn_base, multi_turn_miss_func and multi_turn_miss_param (200 each); `data/possible_answer/` for the five that have answers; `data/multi_turn_func_doc/` for the eight API classes; `data/README.md` |

## What is not here

- `constants/model_config.py`: it imports every model handler and their SDKs. `bfcl_shim.py` supplies
  a `MODEL_CONFIG_MAPPING` that gives every name a prompt-mode entry (`underscore_to_dot=False`, the
  value BFCL uses for all prompt-mode models).
- All other handlers, the CLI and `scripts/`, the memory and web-search backends, and the data of the
  categories this repo does not run (simple_python/java/javascript, parallel, parallel_multiple,
  live_multiple, live_parallel, live_parallel_multiple, live_relevance, multi_turn_long_context,
  memory, web_search, format_sensitivity).

## Checks (2026-12-11)

- Blob ids: all 72 files match the commit.
- With `bfcl_shim.install(handlers=True)`, all 50 vendored modules import with this repo's
  `.venv` (Python 3.12, no new packages). Without the shim, `model_handler/utils.py` and everything
  that imports it fail on `tree_sitter`, `ast_checker.py` and `eval_runner.py` fail on
  `bfcl_eval.constants.model_config`, and each of `tenacity`, `overrides`, `python-dotenv`, `openai`
  and `qwen_agent` is needed by some module.
- Re-scoring the published BFCL-Result snapshot 2025-12-16 (https://github.com/HuanzhiMao/BFCL-Result,
  commit `cadd76a`) with the vendored `eval_runner.evaluate_task`, for five prompt-mode models
  (Qwen3-30B-A3B-Instruct-2507, Llama-3.1-8B-Instruct, Gemma-3-12B-it, Qwen3-235B-A22B-Instruct-2507,
  Qwen3-4B-Instruct-2507) and the seven categories above: 33 of the 35 score files match in
  accuracy, failed ids and error types. The other two differ by one item each (Qwen3-30B
  `multi_turn_miss_func_5`, Qwen3-235B `multi_turn_base_11`). The published run failed both on a
  TwitterAPI state mismatch over `mentions` lists holding names from other items, which is what the
  shared default list described below produces; the vendored code in a fresh process passes them.
  The same leak explains why some multi-turn failure lines carry different error details.
- The multi-turn prompts rebuilt from the vendored data (system prompt and first user turn, the
  held-out-function messages, the later user turns) equal the published inference logs for every
  published row that has a log (2999 of the 3000 multi-turn rows; one is an inference error).

## Notes for code that uses it

- The prompt-mode decoders call `eval()` on binary-operation and lambda arguments
  (`resolve_ast_by_type` in `model_handler/utils.py`), and `execute_multi_turn_func_call` runs the
  model's calls with `eval()` behind a short deny list. Run them on model text only inside a sandbox.
- `execute_multi_turn_func_call` keeps every API instance in its module's globals, keyed by model
  name, item id and class, and never frees it: running the same model name and item twice in one
  process continues from the first run's state (`bfcl_shim.clear_multi_turn_instances`). The model
  name may contain only letters, digits and `_ - . / :`; with any other character (e.g. `@`) every
  call returns "Error during execution".
- `TwitterAPI.post_tweet(content, tags=[], mentions=[])` stores its default lists in the tweet and
  `mention()` extends a tweet's list in place, so one item can change the tweets of later items in
  the same process (`bfcl_shim.reset_post_tweet_defaults`).
- `MathAPI.square_root` sets the process-wide `decimal` precision.
- Some upstream identifiers name another AI company's models: a `ModelStyle` member in
  `constants/enums.py` (line 11), the branches on it in `model_handler/utils.py` (lines 89, 102, 171
  and 184), and the functions offered in item `live_irrelevance_850-340-0`, which
  `data/bfcl_irrel.jsonl` copies and every model's `runs/<tag>/bfcl_irrel.jsonl` repeats (rows keep
  their item's fields). They are BFCL's names, kept unchanged; they say nothing about who wrote
  this repo.
- Importing `constants/eval_config.py` creates `result/`, `score/` and `.file_locks/` under
  `BFCL_PROJECT_ROOT` (default: this folder); `bfcl_shim.install()` points it at a temporary folder.
- The `excluded_function` field of 18 items per multi-turn category is not read anywhere in this
  version.
- Duplicate prompts, as upstream has them (the data files' git blob ids match the commit; kept
  unchanged, so `bfcl_irrel` stays BFCL's 1,124 items):
  - Same question and function, opposite answers: `live_irrelevance_118-7-8` (no call) and
    `live_simple_29-7-2` (call `uber.eat.order`), and `live_irrelevance_567-175-0` (no call) and
    `live_simple_176-102-0` (call `get_service_id`). In `data/` they are `bfcl_irrel` and
    `bfcl_call` items whose requests are byte-identical, so a model is wrong on one twin of each
    pair (so were all five published prompt-mode models checked).
  - Same question and function, both "no call", within `bfcl_irrel`: `live_irrelevance_194-32-7`
    and `195-32-8`, `211-34-0` and `212-34-1`, `219-34-8` and `220-34-9`.
  - `bfcl-live_irrelevance_173-27-0` (`bfcl_irrel`) and When2Call's
    `w2c-633cf486-d2a0-4428-b5e6-5a0aaffe05fa` (`w2c_ask`) send the same request; neither expects a
    call.
  - Effect: on the five published models, leaving out the two conflicting twins (in `bfcl_irrel`
    also with the within-eval duplicates) moved a paired difference between two models by at most
    0.16 percentage points on `bfcl_irrel` (two items of 1,124 can move it by 0.18 at most) and
    0.46 on `bfcl_call` (two of 458).
- Changes between the 2025-12-16 snapshot and this commit to the files here: `f7cf735` (the
  verbose-XML call format in `default_prompts.py`, not used by the default Python format) and
  `cf12f01` (`multi_turn_utils.py` also replaces `:` in instance names). `06ae1c7` (2025-11-19) moved
  the held-out turn of 8 miss_func items; the snapshot's logs already use the moved turns.

## Files

| File | Bytes | sha256 |
|---|---:|---|
| `LICENSE` | 11357 | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` |
| `bfcl_eval/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `bfcl_eval/_llm_response_generation.py` | 16816 | `a733ac4ad9111cab5f91dcb3cc2fab70a13ef1261d9b6211924c766ca8e81729` |
| `bfcl_eval/constants/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `bfcl_eval/constants/category_mapping.py` | 2049 | `ef31291f17c1ac0504b246345bd56e6bac44fec4239741e158f9fcf2c819cb35` |
| `bfcl_eval/constants/column_headers.py` | 2095 | `6f65c8b5ddc903c4c4400bb09bfd5d48cf78c9d9b818f687888495f7396138d4` |
| `bfcl_eval/constants/default_prompts.py` | 9118 | `4cc033be99ae2b10bbde30e7751ddcac5468cb45841b6dc7b3a97b92adf38205` |
| `bfcl_eval/constants/enums.py` | 896 | `2182becfa2a1d071ee1db30db593b4758c6bf866aa12d2d4b8daf09175ea518a` |
| `bfcl_eval/constants/eval_config.py` | 1648 | `9048643628b150d53d59424365f8ca869b8aa39b503efe7a2d26b7ec93b4cb50` |
| `bfcl_eval/constants/executable_backend_config.py` | 1939 | `1214b960de5d86840e379007c70bc9570203e0b5a926ea740ff00c605a531e57` |
| `bfcl_eval/constants/type_mappings.py` | 1813 | `1702fb67afbe2c492608e58e2b7d02e46381f50166b47f3c952f76e34c7cd3bd` |
| `bfcl_eval/data/BFCL_v4_irrelevance.json` | 159940 | `2b6ed4c2e992cdcf5f1678a701851f944bef7550ee026ed1ddb89efed5be01a6` |
| `bfcl_eval/data/BFCL_v4_live_irrelevance.json` | 2209534 | `6559fda2beaceb609a2cd2e504c65b4a56cb448e1ef88fddfd199e163d163349` |
| `bfcl_eval/data/BFCL_v4_live_simple.json` | 260140 | `1af2ac87dca47556db7b7e37e51e28b459a38b594e3c7b3c792b4903598ca0c4` |
| `bfcl_eval/data/BFCL_v4_multi_turn_base.json` | 390425 | `1a21a995d06fd6f20ba55de7bced30ef953ec35e998f502ec2ecf4d66ef1c43a` |
| `bfcl_eval/data/BFCL_v4_multi_turn_miss_func.json` | 401159 | `87d28ce10e37d864b72de85d5732eef2a867b241d6c1c99b4ae682c9e3ea921c` |
| `bfcl_eval/data/BFCL_v4_multi_turn_miss_param.json` | 402974 | `f0c66dda3795f5f53e3e1c0cc8ba0246b6761c8f58bdba8317203bf451ab8838` |
| `bfcl_eval/data/BFCL_v4_multiple.json` | 316583 | `aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a` |
| `bfcl_eval/data/README.md` | 20277 | `93119d83df28fee0a9f3ea41b0c6a947aad9f7ba4334ae89fef41c74b67b208d` |
| `bfcl_eval/data/multi_turn_func_doc/gorilla_file_system.json` | 13953 | `c4c1b741c71e2a17c97a5dc9c4a91d89978c4eaece56494d14272d5df6c650e9` |
| `bfcl_eval/data/multi_turn_func_doc/math_api.json` | 9158 | `83fa31708c89442bdcf12ac4dfbe3be8663ec9183a1b1524a9fda98164bc7e0b` |
| `bfcl_eval/data/multi_turn_func_doc/message_api.json` | 6027 | `4d58ea933a5d2b280d7a52366617fb47fecd333d7b0e08e724db6fa12fb5f847` |
| `bfcl_eval/data/multi_turn_func_doc/posting_api.json` | 10573 | `87f9fc404a06e4107d7c366f1399c596440e84c16cb119faf374b2f532d86e8b` |
| `bfcl_eval/data/multi_turn_func_doc/ticket_api.json` | 6648 | `31324e0380782664fe82ba05bd23517808ad55692b45a5fe7c3d4d395fe4f0f8` |
| `bfcl_eval/data/multi_turn_func_doc/trading_bot.json` | 12608 | `1a7933fd8f0cb8fbec38aeae05cb8c24132747cad4904fe1c13ac3d01fc22c2d` |
| `bfcl_eval/data/multi_turn_func_doc/travel_booking.json` | 16979 | `f17b950c13adddf41d0848077df58788252e4c2e7cad5cfa71c8c4bf04f57b26` |
| `bfcl_eval/data/multi_turn_func_doc/vehicle_control.json` | 17545 | `0c8a66292844874ef7b168f343bc394d8615d2d9e1f4387999a9ee23011eac78` |
| `bfcl_eval/data/possible_answer/BFCL_v4_live_simple.json` | 46972 | `fec9cfa9744a936f9126981e85a2023da1e63e273eafebc81923a1162fad70ce` |
| `bfcl_eval/data/possible_answer/BFCL_v4_multi_turn_base.json` | 78931 | `1fee67823b317571649177dd89d63969feaae4e810cc7448ee55ba797fb7c8fc` |
| `bfcl_eval/data/possible_answer/BFCL_v4_multi_turn_miss_func.json` | 80589 | `69e679b806d1c871b05393a4b95583bb973248e5b8d96c2d7f4ca05e29fc32e6` |
| `bfcl_eval/data/possible_answer/BFCL_v4_multi_turn_miss_param.json` | 80816 | `59c442901779e2c31c33abcd566d032e03736e5ad8069de2fe05489873046ecf` |
| `bfcl_eval/data/possible_answer/BFCL_v4_multiple.json` | 32254 | `244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047` |
| `bfcl_eval/eval_checker/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `bfcl_eval/eval_checker/agentic_eval/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `bfcl_eval/eval_checker/agentic_eval/agentic_checker.py` | 1938 | `b9d008cc0afccc006471f315444923119150e66df56114b1ea2be15f52dea1b6` |
| `bfcl_eval/eval_checker/ast_eval/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `bfcl_eval/eval_checker/ast_eval/ast_checker.py` | 25032 | `2aae7a68461a8f76c0be3894c8901b66b56967a1989d3ab066051e3fb97f1538` |
| `bfcl_eval/eval_checker/ast_eval/type_convertor/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `bfcl_eval/eval_checker/ast_eval/type_convertor/java_type_converter.py` | 15716 | `2fd4f4b0443b3dd974a1723bb4e45c086d7b352631062da7807ad1ad40706604` |
| `bfcl_eval/eval_checker/ast_eval/type_convertor/js_type_converter.py` | 11706 | `a114e9ff75c025cb52787ac33d6c2fbaa390905c6125a2b3c6afebab232bb5e4` |
| `bfcl_eval/eval_checker/eval_runner.py` | 32756 | `b1033684908819ccb312d4d0e2c563359d69247412f00206013b2292b0e3ce81` |
| `bfcl_eval/eval_checker/eval_runner_helper.py` | 26497 | `7c756592af53eb54733989aa03a3fa87854f1c20dd566f3f10a770e17d25a9d7` |
| `bfcl_eval/eval_checker/multi_turn_eval/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `bfcl_eval/eval_checker/multi_turn_eval/func_source_code/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `bfcl_eval/eval_checker/multi_turn_eval/func_source_code/gorilla_file_system.py` | 32759 | `84173750930b09aaa31b90547c9bd79ce75714682608b35e78a9c1ea259faf2b` |
| `bfcl_eval/eval_checker/multi_turn_eval/func_source_code/long_context.py` | 190330 | `5c9a5710115609c779e5b2ccb43f6ad58271ed96f2ea7a797edb0d65c385aa38` |
| `bfcl_eval/eval_checker/multi_turn_eval/func_source_code/math_api.py` | 12252 | `abde32cc25e71b2ff3acf4d028a3c005b98409c174aba4abddbfe1c018afb9a8` |
| `bfcl_eval/eval_checker/multi_turn_eval/func_source_code/message_api.py` | 12534 | `cf72af1635654147af17df1891a7fb354549e78a61930139f741a31f4be21121` |
| `bfcl_eval/eval_checker/multi_turn_eval/func_source_code/posting_api.py` | 12537 | `32b887aaa37c7167ad9c84ddfa7bbb855c75d3c1edab19ba868aba29acc4cfa1` |
| `bfcl_eval/eval_checker/multi_turn_eval/func_source_code/ticket_api.py` | 9677 | `6a9375aa6425410c07a151aef27f3e44e9ed1023bb5cc5c25f14f4a9b3c99116` |
| `bfcl_eval/eval_checker/multi_turn_eval/func_source_code/trading_bot.py` | 23795 | `cc2e3949035b561e9d07418b081561aa07b211672200e2e511aec074bf79fcb2` |
| `bfcl_eval/eval_checker/multi_turn_eval/func_source_code/travel_booking.py` | 36647 | `e698e22adccf0d6d41b297f2d5e44faebd828cef4752df6a4ffb1570c0c35296` |
| `bfcl_eval/eval_checker/multi_turn_eval/func_source_code/vehicle_control.py` | 29559 | `f5f7a2f28968728927a98ae12ec68a32d70781cfb74c2d7b14801772362b12d1` |
| `bfcl_eval/eval_checker/multi_turn_eval/multi_turn_checker.py` | 13592 | `b3b787515eda3bf0e365e39634a8fc7f831763f010f716d35d86f96fd5aab1b5` |
| `bfcl_eval/eval_checker/multi_turn_eval/multi_turn_utils.py` | 5234 | `9fdbd779ec715959c310445b54b431e91abaa8b45a302abb6fd8db8d61b62ba2` |
| `bfcl_eval/model_handler/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `bfcl_eval/model_handler/api_inference/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `bfcl_eval/model_handler/api_inference/openai_completion.py` | 11291 | `f0bc8734a3173df79e52fa6d757ac6b2585f7582e2f19ac7cddf5170269dd3f7` |
| `bfcl_eval/model_handler/api_inference/qwen.py` | 12778 | `6270592bb82f66fe1cfdf926abb0bd2f6dbcadb52fe8ffccf68864140eae1bc5` |
| `bfcl_eval/model_handler/base_handler.py` | 43697 | `5ac4bdd139a7fe15cb9ee6cd75735ec27f9b25478ff3d82d2ea5208d832969e4` |
| `bfcl_eval/model_handler/local_inference/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `bfcl_eval/model_handler/local_inference/base_oss_handler.py` | 17734 | `db441257580201f19744070885c9d0747f64581580b4691008101da0b0af7a12` |
| `bfcl_eval/model_handler/local_inference/gemma.py` | 3808 | `35949cc95c2d0d0456cc5de19da4dfee79416601506d56a77ce3de11ca9fb1c0` |
| `bfcl_eval/model_handler/local_inference/llama.py` | 2637 | `9e4271a2af2f1b3e7c79fa1b13c9482865528d4f95183b15e05482961225d949` |
| `bfcl_eval/model_handler/local_inference/qwen.py` | 9330 | `e4bf5c7b37fb1c95b13799f44dc551e0445d09bf15874e7a9c4f07650763e4eb` |
| `bfcl_eval/model_handler/parser/__init__.py` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `bfcl_eval/model_handler/parser/java_parser.py` | 5510 | `78aa38dcfae655b5e3a982d0aaadf72aad0bb64a62cc4db4d7b7aa2185e666f5` |
| `bfcl_eval/model_handler/parser/js_parser.py` | 2735 | `65eea903e538cc2afa5f37e15cccfc303462f750ca45556ee654f6722f4b1e52` |
| `bfcl_eval/model_handler/parser/json_parser.py` | 625 | `b36f1cc561b247cf0b1adfc9190bbf2e081ad39c133205732e26605c75add81e` |
| `bfcl_eval/model_handler/parser/xml_parser.py` | 2027 | `ca4181de9d29fc136283e8fb2dc18f4739ab5fc340e514ae3afa0fc55ab7d167` |
| `bfcl_eval/model_handler/utils.py` | 33694 | `f78fd3edce603b333dc9a88ee2c041dc547d51f71aa449ffebc044c4b1e353f3` |
| `bfcl_eval/utils.py` | 36012 | `3703b9bb63f83581c60b8e0b82aac74c360c9ca781e99e7d4eb28b0cce2285dd` |

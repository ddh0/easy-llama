# easy-llama: notes by agents, for agents

`easy_llama` is a ctypes wrapper over the llama.cpp C API (`libllama`). it tracks a specific llama.cpp commit; the job below keeps it in sync. this file describes the workflow we use, it does not override the user or the harness.

these are environment-independent instructions. a gitignored `PROJECT.md` in the repo root, if present, holds private per-environment information (local paths, toolchain locations, release state, environment-specific gotchas); check for it and prefer its concrete values where they apply.


## updating the bindings to a new llama.cpp commit

1. get the target commit from the local llama.cpp checkout: `git -C /path/to/repo/llama.cpp log -1 --format='%H %ci'` (ask the user for the real path to the source, or fetch from github: `ggml-org/llama.cpp`)
2. diff the public header against the currently targeted one to review any API surface changes: `git -C /path/to/repo/llama.cpp diff <old-commit> <new-commit> -- include/llama.h`
3. in `easy_llama/libllama.py`, update both module attributes near the top:
   - `_TARGET_LLAMACPP_COMMIT`: the full commit OID
   - `_TARGET_LLAMACPP_TIME`: the commit's git timestamp (same format as `git log` shows)
4. for each API delta, update the `libllama` bindings to agree logically:
   - struct field changes in `llama_model_params`, `llama_context_params`, `llama_model_quantize_params`, `llama_batch`, etc. (remove dropped fields, add new ones in the exact order from the C header)
   - new enums as `IntEnum`, new functions as thin ctypes wrappers matching the existing style (set `argtypes`/`restype` on every call, docstring copied/adapted from the C comment)
   - note upstream deprecations in the docstring but keep wrapping symbols that are still exported. if a currently bound symbol is now removed or deprecated, alert the user clearly.
5. in `easy_llama/llama.py` (higher-level API), handle removed or renamed params the established way: prefer a new-enum parameter plus a deprecated boolean/legacy shim (see `_resolve_load_mode` and `_resolve_flash_attn_type`), and warn-and-ignore for params with no replacement (see `rpc_servers`, `defrag_thold`)

## verifying struct layouts

do not eyeball ctypes field order; a size collision can hide a reordering which leads to a nasty crash for end-users. compile a small C program against `<llama.cpp>/include` and `<llama.cpp>/ggml/include` (note: the headers declare bare `struct X` tags with no typedefs, so use `struct` in sizeof/offsetof) that prints `sizeof` for each mirrored struct and `offsetof` for each field, then compare against the python struct definitions. all sizes and offsets must match exactly.

also confirm every newly wrapped symbol actually exists in the built shared library, e.g. `nm -gU <path>/libllama.dylib | grep llama_<name>` on macOS (note: macOS `nm` prefixes C symbols with `_`; on Linux use `nm -D` or `objdump -T`).

## testing after an update

example minimal smoke test:

substitute a GGUF model path from the user's local setup (see PROJECT.md if present).

```python
import easy_llama as ez
llama = ez.Llama(path_model='<path-to-model>.gguf', n_ctx=1024, n_gpu_layers=-1, verbose=False)
toks = llama.tokenize(b'The quick brown fox', add_special=True, parse_special=False)
out = llama.generate(toks, n_predict=12, stop_tokens=[], sampler_preset=ez.sampling.SamplerPreset(temp=0.8, seed=42))
print(llama.detokenize(out, special=False))
```

then exercise the edge paths that a bare generate misses:

- context overflow: `generate`/`stream` with `n_predict=-1` and a small `n_ctx` must stop gracefully at the boundary (no `RuntimeError` from `llama_decode`), ending with `pos <= n_ctx`
- cache truncation: generate from a long prompt, then generate from a prefix of it; on recurrent/hybrid models this must not fail with "inconsistent sequence positions"
- inference lock: holding `llama._lock` must make a concurrent `generate` raise `InferenceLockException` rather than interleave
- oversized input: input longer than `n_ctx` must raise `ExceededContextLengthException`
- `Thread` round trip: `add_message` + `send` + `summarize` still work, and `summarize` restores `thread.messages` even when generation fails

note: some models (BERT-family, GEMMA_EMBEDDING2, LFM2/LFM3, DREAM) legitimately get null memory from `llama_model::create_memory`, so `_LlamaCtx` init can raise `LlamaNullException` for those; that is upstream behavior, not a binding bug. therefore, use a "normal" causal LM for smoke tests.

# sampling.py
# https://github.com/ddh0/easy-llama/
# MIT License -- Copyright (c) 2024 Dylan Halladay

"""This file provides functionality for defining the sampler parameters used to control
text generation."""

import os
import sys
import inspect

from .utils    import _not_null, log
from .libllama import _internals
from typing    import Optional

from . import libllama as lib

class Llama: # can't import the real Llama - would be circular
    """Type hint denoting a `llama.Llama` instance"""

def _get_random_seed() -> int:
    # unsigned 32-bit integer
    return int.from_bytes(bytes=os.urandom(4), byteorder=sys.byteorder, signed=False)

def _resolve_seed(seed: Optional[int]) -> int:
    """Resolve a user-supplied seed to an actual unsigned 32-bit seed.

    Any value <= 0 (including None) means "pick a random one". The resolved value is
    shared by every stochastic sampler in a chain so that a chain is reproducible from a
    single seed and the seed is visible in `repr()` / `to_dict()`."""
    if seed is None or seed <= 0:
        return _get_random_seed()
    return int(seed)

class _ParamDefaults:
    """Default sampler parameter values

    NOTE: these intentionally diverge from llama.cpp's `common_params_sampling` defaults in
          a few places (top_k 64 vs 40, temp 1.0 vs 0.8, dry_allowed_length 4 vs 2,
          min_keep 1 vs 0, and an extra "\\r" in the DRY sequence breakers). easy-llama owns
          these defaults; they are not meant to track llama-cli's."""

    seed: int = -1 # <= 0 == random

    top_k:              int   = 64
    top_p:              float = 0.95
    min_p:              float = 0.05
    xtc_probability:    float = 0.0
    xtc_threshold:      float = 0.1
    typical_p:          float = 1.0
    temp:               float = 1.0
    dynatemp_delta:     float = 0.0
    dynatemp_exponent:  float = 1.0
    penalty_last_n:     int   = 64
    penalty_repeat:     float = 1.0
    penalty_freq:       float = 0.0
    penalty_present:    float = 0.0
    dry_multiplier:     float = 0.0
    dry_base:           float = 1.75
    dry_allowed_length: int   = 4
    dry_penalty_last_n: int   = -1 # -1 == scan the whole context (resolved before the call)
    mirostat:           int   = 0
    mirostat_m:         int   = 100 # window size for the mirostat v1 s_hat estimate
    top_n_sigma:        float = -1.0
    mirostat_tau:       float = 5.0
    mirostat_eta:       float = 0.1
    adaptive_p_target:  float = -1.0 # -1 == disabled; valid range 0.0 - 1.0
    adaptive_p_decay:   float = 0.90 # valid range 0.0 - 0.99

    dry_sequence_breakers: list[str] = ["\n", "\r", ":", "\"", "*"]

    grammar_root:              str        = 'root'
    grammar_lazy:              bool        = False
    grammar_trigger_patterns:  list[str]  = None
    grammar_trigger_tokens:    list[int]   = None

    logit_bias: Optional[dict[int, float]] = None

    # merge the model's tokenizer.ggml.suppress_tokens into the logit-bias sampler at
    # -INFINITY, matching what llama.cpp's common_sampler_init() does
    respect_suppress_tokens: bool = True

class SamplerParams:
    """A SamplerParams object is used by a Llama model to define sampling behaviour.

    However, SamplerParams objects also require some information about the Llama model itself,
    such as n_vocab, n_ctx, etc.
    Therefore Llama models and SamplerParams are tightly coupled.

    A SamplerPreset (which is a separate class) can be used to define sampling parameters
    without having to specify a Llama object. In turn, the Llama class can use these presets to
    create the actual SamplerParams object it needs for sampling."""

    # NOTE: the default sampler chain for llama-cli (as of llama.cpp@e95426f) is:
    #
    #       grammar -> logit-bias(+suppress) -> penalties -> dry -> top-n-sigma -> top-k ->
    #       typical -> top-p -> min-p -> xtc -> temp-ext -> [adaptive-p | dist | greedy]
    #
    #       -----------------------------------------------------------------------------------
    #
    #       the sampler chain for easy-llama is constructed as follows:
    #
    #       -----------------------------------------------------------------------------------
    #
    #       grammar -> logit-bias -> penalties -> xtc -> dry ...
    #
    #       -- IF TEMP <= 0.0:
    #
    #       ... -> greedy
    #
    #       -- ELIF MIROSTAT v1:
    #
    #       ... -> temp(-ext) -> mirostat-v1
    #
    #       -- ELIF MIROSTAT v2:
    #
    #       ... -> temp(-ext) -> mirostat-v2
    #
    #       -- ELIF ADAPTIVE-P TARGET >= 0:
    #
    #       ... -> min-p -> temp(-ext) -> adaptive-p
    #
    #       -- ELIF TOP-N-SIGMA > 0:
    #
    #       ... -> top-n-sigma -> temp(-ext) -> dist
    #
    #       -- ELSE:
    #
    #         ... -> top-k -> typical-p -> top-p -> min-p -> temp(-ext) -> dist
    #
    #       ----------------------------------------------------------------------------------
    #
    #       - "temp(-ext)" denotes "temp" if dynatemp_delta == 0.0, otherwise "temp-ext"
    #
    #       - adaptive-p selects a token rather than only modifying the distribution, so it
    #         is terminal, like mirostat and dist. upstream recommends min-p as the only
    #         truncation sampler preceding it, which is why this branch does not apply
    #         top-k / top-p / typical-p.
    #
    #       - grammar is added first so that every sampler downstream, and in particular the
    #         terminal selector, sees the masked distribution.
    #

    def __init__(
        #
        # ref: llama.cpp/common/common.h: struct common_params_sampling { ... }
        #
        self,
        llama: Llama, # some samplers require info about n_vocab, n_ctx, etc.

        seed:               Optional[int]   = None, # random: <= 0
        top_k:              Optional[int]   = None, # neutral: <= 0
        top_p:              Optional[float] = None, # neutral: 1.0
        min_p:              Optional[float] = None, # neutral: 0.0
        xtc_probability:    Optional[float] = None, # neutral: 0.0
        xtc_threshold:      Optional[float] = None, # disable: > 0.5
        typical_p:          Optional[float] = None, # neutral: 1.0
        temp:               Optional[float] = None, # neutral: 1.0, greedy: <= 0.0
        dynatemp_delta:     Optional[float] = None, # neutral: <= 0.0, controls how entropy maps to dynamic temperature
        dynatemp_exponent:  Optional[float] = None, # controls how entropy maps to dynamic temperature
        penalty_last_n:     Optional[int]   = None, # disable: 0, n_ctx: -1, last n tokens to penalize
        penalty_repeat:     Optional[float] = None, # neutral: 1.0, should be between 1.0 and ~1.1; values < 1.0 will INCREASE repetition
        penalty_freq:       Optional[float] = None, # neutral: 0.0
        penalty_present:    Optional[float] = None, # neutral: 0.0
        dry_multiplier:     Optional[float] = None, # disable: 0.0, DRY repetition penalty for tokens extending repetition:
        dry_base:           Optional[float] = None, # disable: < 1.0, multiplier * base ^ (length of sequence before token - allowed length)
        dry_allowed_length: Optional[int]   = None, # tokens extending repetitions beyond this receive penalty
        dry_penalty_last_n: Optional[int]   = None, # disable: 0, n_ctx: -1, how many tokens to scan for repetitions
        mirostat:           Optional[int]   = None, # disable: 0, use v1: 1, use v2: 2
        mirostat_m:         Optional[int]   = None, # mirostat v1 only: tokens considered when estimating s_hat
        top_n_sigma:        Optional[float] = None, # disable: -1.0
        mirostat_tau:       Optional[float] = None, # target entropy for mirostat
        mirostat_eta:       Optional[float] = None, # learning rate for mirostat
        adaptive_p_target:  Optional[float] = None, # disable: < 0.0, select tokens near this probability
        adaptive_p_decay:   Optional[float] = None, # EMA decay for adaptive-p, valid range 0.0 - 0.99

        dry_sequence_breakers: Optional[list[str]] = None, # sequence breakers for DRY

        grammar_str:              Optional[str]       = None, # GBNF grammar; None/'' == no grammar
        grammar_root:             Optional[str]       = None, # start symbol (default: 'root')
        grammar_lazy:             Optional[bool]      = None, # use the lazy grammar sampler
        grammar_trigger_patterns: Optional[list[str]] = None, # regex triggers for the lazy sampler
        grammar_trigger_tokens:   Optional[list[int]] = None, # token triggers for the lazy sampler

        logit_bias: Optional[dict[int, float]] = None, # dictionary of one or more {tok_id: bias}

        respect_suppress_tokens: Optional[bool] = None # merge the model's suppress tokens into
                                                       # the logit bias at -INFINITY
    ):
        self.smpl = None

        #
        # Store parameter values as attributes
        #

        # NOTE: Changing these attributes after initialization will not change the sampling. If
        #       you need to change the sampling, construct a new sampler.

        self.llama = llama

        self.seed = seed if seed is not None else _ParamDefaults.seed

        self.top_k              = top_k if top_k is not None else _ParamDefaults.top_k
        self.top_p              = top_p if top_p is not None else _ParamDefaults.top_p
        self.min_p              = min_p if min_p is not None else _ParamDefaults.min_p
        self.xtc_probability    = xtc_probability if xtc_probability is not None else (
            _ParamDefaults.xtc_probability
        )
        self.xtc_threshold      = xtc_threshold if xtc_threshold is not None else (
            _ParamDefaults.xtc_threshold
        )
        self.typical_p          = typical_p if typical_p is not None else (
            _ParamDefaults.typical_p
        )
        self.temp               = temp if temp is not None else _ParamDefaults.temp
        self.dynatemp_delta     = dynatemp_delta if dynatemp_delta is not None else (
            _ParamDefaults.dynatemp_delta
        )
        self.dynatemp_exponent  = dynatemp_exponent if dynatemp_exponent is not None else (
            _ParamDefaults.dynatemp_exponent
        )
        self.penalty_last_n     = penalty_last_n if penalty_last_n is not None else (
            _ParamDefaults.penalty_last_n
        )
        self.penalty_repeat     = penalty_repeat if penalty_repeat is not None else (
            _ParamDefaults.penalty_repeat
        )
        self.penalty_freq       = penalty_freq if penalty_freq is not None else (
            _ParamDefaults.penalty_freq
        )
        self.penalty_present    = penalty_present if penalty_present is not None else (
            _ParamDefaults.penalty_present
        )
        self.dry_multiplier     = dry_multiplier if dry_multiplier is not None else (
            _ParamDefaults.dry_multiplier
        )
        self.dry_base           = dry_base if dry_base is not None else _ParamDefaults.dry_base
        self.dry_allowed_length = dry_allowed_length if dry_allowed_length is not None else (
            _ParamDefaults.dry_allowed_length
        )
        self.dry_penalty_last_n = dry_penalty_last_n if dry_penalty_last_n is not None else (
            _ParamDefaults.dry_penalty_last_n
        )
        self.mirostat           = mirostat if mirostat is not None else _ParamDefaults.mirostat
        self.mirostat_m         = mirostat_m if mirostat_m is not None else _ParamDefaults.mirostat_m
        self.top_n_sigma        = top_n_sigma if top_n_sigma is not None else (
            _ParamDefaults.top_n_sigma
        )
        self.mirostat_tau       = mirostat_tau if mirostat_tau is not None else (
            _ParamDefaults.mirostat_tau
        )
        self.mirostat_eta       = mirostat_eta if mirostat_eta is not None else (
            _ParamDefaults.mirostat_eta
        )
        self.adaptive_p_target  = adaptive_p_target if adaptive_p_target is not None else (
            _ParamDefaults.adaptive_p_target
        )
        self.adaptive_p_decay   = adaptive_p_decay if adaptive_p_decay is not None else (
            _ParamDefaults.adaptive_p_decay
        )

        self.dry_sequence_breakers = (
            dry_sequence_breakers if dry_sequence_breakers is not None else
            _ParamDefaults.dry_sequence_breakers
        )

        self.grammar_str     = grammar_str if grammar_str is not None else ''
        self.grammar_root    = grammar_root if grammar_root is not None else (
            _ParamDefaults.grammar_root
        )
        self.grammar_lazy    = grammar_lazy if grammar_lazy is not None else (
            _ParamDefaults.grammar_lazy
        )
        self.grammar_trigger_patterns = (
            grammar_trigger_patterns if grammar_trigger_patterns is not None else
            (_ParamDefaults.grammar_trigger_patterns or [])
        )
        self.grammar_trigger_tokens = (
            grammar_trigger_tokens if grammar_trigger_tokens is not None else
            (_ParamDefaults.grammar_trigger_tokens or [])
        )

        self.logit_bias = logit_bias if logit_bias is not None else _ParamDefaults.logit_bias

        self.respect_suppress_tokens = (
            respect_suppress_tokens if respect_suppress_tokens is not None else
            _ParamDefaults.respect_suppress_tokens
        )

        self._chain_str = ''

        #
        # Parameter sanity checks and sentinel resolution
        #

        # resolve the seed once so the whole chain is reproducible from a single value
        self.seed = _resolve_seed(self.seed)

        # libllama clamps dry_penalty_last_n to >= 0 and treats 0 as "disabled"
        # (src/llama-sampler.cpp: llama_sampler_init_dry), so the -1 sentinel meaning
        # "scan the whole context" has to be resolved by the caller. it used to be
        # resolvable against the n_ctx_train argument, which no longer exists.
        self.penalty_last_n     = self.penalty_last_n     if self.penalty_last_n     >= 0 else (
            self.llama.n_ctx()
        )
        self.dry_penalty_last_n = self.dry_penalty_last_n if self.dry_penalty_last_n >= 0 else (
            self.llama.n_ctx()
        )

        # libllama also requires dry_base >= 1.0 for DRY to be active at all
        if self.dry_multiplier > 0.0 and self.dry_base < 1.0:
            log(
                f'DRY requires dry_base >= 1.0 (got {self.dry_base:.2f}); libllama will '
                f'disable DRY regardless of dry_multiplier', 2
            )

        # adaptive-p is a terminal selector; it cannot coexist with mirostat
        if self.mirostat in (1, 2) and self.adaptive_p_target >= 0.0:
            log(
                f'adaptive_p_target {self.adaptive_p_target:.3f} ignored: mirostat v'
                f'{self.mirostat} already selects the token', 2
            )
        if self.adaptive_p_target >= 0.0 and not (0.0 <= self.adaptive_p_decay <= 0.99):
            log(
                f'adaptive_p_decay {self.adaptive_p_decay:.2f} is outside the valid range '
                f'0.0 - 0.99; clamping', 2
            )
            self.adaptive_p_decay = min(max(self.adaptive_p_decay, 0.0), 0.99)

        #
        # Build the sampler chain
        #
        # ref: llama.cpp/common/sampling.cpp: common_sampler_init(...)
        #

        sparams = lib.llama_sampler_chain_default_params()
        _not_null(sparams, 'sparams', 'SamplerParams.__init__')

        smpl = lib.llama_sampler_chain_init(sparams)
        _not_null(smpl, 'smpl', 'SamplerParams.__init__')

        # assign immediately: if anything below raises, __del__ -> free() still owns the
        # partially-built chain and can release it
        self.smpl = smpl

        #
        # grammar (constraint; must precede the terminal selector)
        #

        if self.grammar_str:
            _not_null(self.llama._vocab, 'llama._vocab', 'SamplerParams.__init__')
            if self.grammar_lazy:
                n_patterns = len(self.grammar_trigger_patterns)
                n_tokens   = len(self.grammar_trigger_tokens)
                arr_tokens = (
                    (lib.llama_token * n_tokens)(*self.grammar_trigger_tokens)
                    if n_tokens > 0 else None
                )
                grmr = lib.llama_sampler_init_grammar_lazy_patterns(
                    vocab=self.llama._vocab,
                    grammar_str=self.grammar_str,
                    grammar_root=self.grammar_root,
                    trigger_patterns=self.grammar_trigger_patterns,
                    num_trigger_patterns=n_patterns,
                    trigger_tokens=arr_tokens,
                    num_trigger_tokens=n_tokens
                )
                self._chain_str += (
                    f'grammar-lazy:{self.grammar_root} '
                    f'({n_patterns} patterns, {n_tokens} tokens) -> '
                )
            else:
                grmr = lib.llama_sampler_init_grammar(
                    vocab=self.llama._vocab,
                    grammar_str=self.grammar_str,
                    grammar_root=self.grammar_root
                )
                self._chain_str += f'grammar:{self.grammar_root} -> '

            if not grmr:
                raise ValueError(
                    'SamplerParams: failed to parse the GBNF grammar '
                    f'(root symbol: {self.grammar_root!r})'
                )
            lib.llama_sampler_chain_add(smpl, grmr)

        #
        # logit bias (plus the model's own suppress tokens, at -INFINITY)
        #

        merged_logit_bias = dict(self.logit_bias) if self.logit_bias else {}
        n_user_biases = len(merged_logit_bias)

        if self.respect_suppress_tokens:
            for tok in self.llama.suppress_tokens():
                if tok not in merged_logit_bias:
                    merged_logit_bias[tok] = float('-inf')

        self._merged_logit_bias = merged_logit_bias

        if len(merged_logit_bias) > 0:
            if n_user_biases > 0:
                self._chain_str += (
                    f'{n_user_biases} logit bias' + ('es' if n_user_biases != 1 else '')
                )
                if len(merged_logit_bias) > n_user_biases:
                    self._chain_str += f' + {len(merged_logit_bias) - n_user_biases} suppressed'
                self._chain_str += ' -> '
            else:
                self._chain_str += f'{len(merged_logit_bias)} suppressed -> '
            logit_bias_arr = _internals.get_logit_bias_array(merged_logit_bias)
            lib.llama_sampler_chain_add(smpl, lib.llama_sampler_init_logit_bias(
                n_vocab=self.llama._n_vocab,
                n_logit_bias=len(merged_logit_bias),
                logit_bias=logit_bias_arr
            ))

        #
        # penalties
        #

        if self.penalty_last_n != 0 and any(
            [self.penalty_repeat != 1.0, self.penalty_present != 0.0, self.penalty_freq != 0.0]
        ):
            self._chain_str += f'penalty last:{self.penalty_last_n}'
            self._chain_str += f' rept:{self.penalty_repeat:.3f}' if self.penalty_repeat != 1.0 else ''
            self._chain_str += f' pres:{self.penalty_present:.3f}' if self.penalty_present != 0.0 else ''
            self._chain_str += f' freq:{self.penalty_freq:.3f}' if self.penalty_freq != 0.0 else ''
            self._chain_str += f' -> '
            lib.llama_sampler_chain_add(smpl, lib.llama_sampler_init_penalties(
                n_vocab=self.llama._n_vocab,
                penalty_last_n=self.penalty_last_n,
                penalty_repeat=self.penalty_repeat,
                penalty_freq=self.penalty_freq,
                penalty_present=self.penalty_present
            ))

        #
        # XTC
        #

        if self.xtc_probability > 0.0:
            self._chain_str += f'XTC p:{self.xtc_probability:.2f} t:{self.xtc_threshold:.2f} -> '
            lib.llama_sampler_chain_add(
                smpl, lib.llama_sampler_init_xtc(
                    p=self.xtc_probability,
                    t=self.xtc_threshold,
                    min_keep=1,
                    seed=self.seed
                )
            )

        #
        # DRY
        #

        if self.dry_multiplier > 0.0:
            self._chain_str += f'DRY x{self.dry_multiplier:.2f} base:{self.dry_base:.2f} '
            self._chain_str += f'len:{self.dry_allowed_length} -> '
            # dry == D.R.Y. ("Don't Repeat Yourself")
            # ref: https://github.com/oobabooga/text-generation-webui/pull/5677
            _not_null(self.llama._vocab, 'llama._vocab', 'SamplerParams.__init__')
            _internals.check_dry_seq_breakers(self.dry_sequence_breakers)
            if len(self.dry_sequence_breakers) > 0:
                arr = _internals.get_char_p_array(self.dry_sequence_breakers)
                n_breakers = len(self.dry_sequence_breakers)
            else:
                arr, n_breakers = None, 0
            lib.llama_sampler_chain_add(smpl, lib.llama_sampler_init_dry(
                vocab=self.llama._vocab,
                dry_multiplier=self.dry_multiplier,
                dry_base=self.dry_base,
                dry_allowed_length=self.dry_allowed_length,
                dry_penalty_last_n=self.dry_penalty_last_n,
                seq_breakers=arr,
                num_breakers=n_breakers
            ))

        #
        # terminal selector (and whatever truncation precedes it)
        #

        if self.temp <= 0.0:
            self._chain_str += 'greedy'
            lib.llama_sampler_chain_add(smpl, lib.llama_sampler_init_greedy())

        elif self.mirostat == 1:
            if self.dynatemp_delta > 0.0:
                # dynamic temperature AKA entropy sampling
                self._chain_str += f'temp {self.temp:.2f} +/- {self.dynatemp_delta:.2f} -> '
                lib.llama_sampler_chain_add(
                    smpl, lib.llama_sampler_init_temp_ext(
                        t=self.temp,
                        delta=self.dynatemp_delta,
                        exponent=self.dynatemp_exponent
                    )
                )
            else:
                self._chain_str += f'temp {self.temp:.2f} -> '
                lib.llama_sampler_chain_add(
                    smpl, lib.llama_sampler_init_temp(t=self.temp)
                )

            self._chain_str += f'mirostat v1 tau:{self.mirostat_tau:.2f} eta:{self.mirostat_eta:.2f}'
            self._chain_str += f' m:{self.mirostat_m}'
            lib.llama_sampler_chain_add(
                smpl, lib.llama_sampler_init_mirostat(
                    n_vocab=self.llama._n_vocab,
                    seed=self.seed,
                    tau=self.mirostat_tau,
                    eta=self.mirostat_eta,
                    m=self.mirostat_m
                )
            )

        elif self.mirostat == 2:
            if self.dynatemp_delta > 0.0:
                self._chain_str += f'temp-ext {self.temp:.2f} +/- {self.dynatemp_delta:.2f} -> '
                lib.llama_sampler_chain_add(
                    smpl, lib.llama_sampler_init_temp_ext(
                        t=self.temp,
                        delta=self.dynatemp_delta,
                        exponent=self.dynatemp_exponent
                    )
                )
            else:
                self._chain_str += f'temp {self.temp:.2f} -> '
                lib.llama_sampler_chain_add(
                    smpl, lib.llama_sampler_init_temp(t=self.temp)
                )

            self._chain_str += f'mirostat v2 tau:{self.mirostat_tau:.2f} eta:{self.mirostat_eta:.2f}'
            lib.llama_sampler_chain_add(
                smpl, lib.llama_sampler_init_mirostat_v2(
                    seed=self.seed,
                    tau=self.mirostat_tau,
                    eta=self.mirostat_eta
                )
            )

        elif self.adaptive_p_target >= 0.0:
            # adaptive-p is terminal. upstream recommends min-p as the only truncation
            # sampler in front of it, so top-k / top-p / typical-p are deliberately skipped.
            if self.top_n_sigma > 0.0:
                log(
                    f'top_n_sigma {self.top_n_sigma:.2f} ignored: adaptive-p is the terminal '
                    f'sampler for this chain', 2
                )
            if self.min_p > 0.0:
                self._chain_str += f'min-p {self.min_p:.3f} -> '
                lib.llama_sampler_chain_add(
                    smpl, lib.llama_sampler_init_min_p(p=self.min_p, min_keep=1)
                )
            if self.dynatemp_delta > 0.0:
                self._chain_str += f'temp-ext {self.temp:.2f} +/- {self.dynatemp_delta:.2f} -> '
                lib.llama_sampler_chain_add(
                    smpl, lib.llama_sampler_init_temp_ext(
                        t=self.temp,
                        delta=self.dynatemp_delta,
                        exponent=self.dynatemp_exponent
                    )
                )
            else:
                self._chain_str += f'temp {self.temp:.2f} -> '
                lib.llama_sampler_chain_add(smpl, lib.llama_sampler_init_temp(t=self.temp))

            self._chain_str += (
                f'adaptive-p target:{self.adaptive_p_target:.3f} '
                f'decay:{self.adaptive_p_decay:.2f}'
            )
            lib.llama_sampler_chain_add(
                smpl, lib.llama_sampler_init_adaptive_p(
                    target=self.adaptive_p_target,
                    decay=self.adaptive_p_decay,
                    seed=self.seed
                )
            )

        elif self.top_n_sigma > 0.0:
            self._chain_str += f'top-n-sigma {self.top_n_sigma:.2f} ->  '
            lib.llama_sampler_chain_add(smpl, lib.llama_sampler_init_top_n_sigma(n=self.top_n_sigma)) 

            if self.dynatemp_delta > 0.0:
                self._chain_str += f'temp {self.temp:.2f} +/- {self.dynatemp_delta:.2f} -> '
                lib.llama_sampler_chain_add(
                    smpl, lib.llama_sampler_init_temp_ext(
                        t=self.temp,
                        delta=self.dynatemp_delta,
                        exponent=self.dynatemp_exponent
                    )
                )
            else:
                self._chain_str += f'temp {self.temp:.2f} -> '
                lib.llama_sampler_chain_add(smpl, lib.llama_sampler_init_temp(t=self.temp))

            self._chain_str += 'dist'
            lib.llama_sampler_chain_add(
                smpl, lib.llama_sampler_init_dist(seed=self.seed)
            )

        else:
            if self.mirostat != 0:
                log(f'unknown mirostat version {self.mirostat}; ignored.', 2)
            if self.top_k > 0:
                self._chain_str += f'top-k {self.top_k} -> '
                lib.llama_sampler_chain_add(smpl, lib.llama_sampler_init_top_k(k=self.top_k))
            if self.typical_p != 1.0:
                self._chain_str += f'typical-p {self.typical_p:.2f} -> '
                lib.llama_sampler_chain_add(
                    smpl, lib.llama_sampler_init_typical(p=self.typical_p, min_keep=1)
                )
            if self.top_p < 1.0:
                self._chain_str += f'top-p {self.top_p:.2f} -> '
                lib.llama_sampler_chain_add(
                    smpl, lib.llama_sampler_init_top_p(p=self.top_p, min_keep=1)
                )
            if self.min_p > 0.0:
                self._chain_str += f'min-p {self.min_p:.3f} -> '
                lib.llama_sampler_chain_add(
                    smpl, lib.llama_sampler_init_min_p(p=self.min_p, min_keep=1)
                )
            if self.dynatemp_delta > 0.0:
                self._chain_str += f'temp {self.temp:.2f} +/- {self.dynatemp_delta:.2f} -> '
                lib.llama_sampler_chain_add(
                    smpl, lib.llama_sampler_init_temp_ext(
                        t=self.temp,
                        delta=self.dynatemp_delta,
                        exponent=self.dynatemp_exponent
                    )
                )
            else:
                self._chain_str += f'temp {self.temp:.2f} -> '
                lib.llama_sampler_chain_add(smpl, lib.llama_sampler_init_temp(t=self.temp))

            self._chain_str += 'dist'
            lib.llama_sampler_chain_add(
                smpl, lib.llama_sampler_init_dist(seed=self.seed)
            )

    def __del__(self):
        self.free()

    def __repr__(self) -> str:
        return (
            f"SamplerParams("
            f"llama=<Llama instance>, "
            f"seed={self.seed}, "
            f"top_k={self.top_k}, "
            f"top_p={self.top_p}, "
            f"min_p={self.min_p}, "
            f"xtc_probability={self.xtc_probability}, "
            f"xtc_threshold={self.xtc_threshold}, "
            f"typical_p={self.typical_p}, "
            f"temp={self.temp}, "
            f"dynatemp_delta={self.dynatemp_delta}, "
            f"dynatemp_exponent={self.dynatemp_exponent}, "
            f"penalty_last_n={self.penalty_last_n}, "
            f"penalty_repeat={self.penalty_repeat}, "
            f"penalty_freq={self.penalty_freq}, "
            f"penalty_present={self.penalty_present}, "
            f"dry_multiplier={self.dry_multiplier}, "
            f"dry_base={self.dry_base}, "
            f"dry_allowed_length={self.dry_allowed_length}, "
            f"dry_penalty_last_n={self.dry_penalty_last_n}, "
            f"mirostat={self.mirostat}, "
            f"mirostat_m={self.mirostat_m}, "
            f"top_n_sigma={self.top_n_sigma}, "
            f"mirostat_tau={self.mirostat_tau}, "
            f"mirostat_eta={self.mirostat_eta}, "
            f"adaptive_p_target={self.adaptive_p_target}, "
            f"adaptive_p_decay={self.adaptive_p_decay}, "
            f"dry_sequence_breakers={self.dry_sequence_breakers!r}, "
            f"grammar_str={self.grammar_str!r}, "
            f"grammar_root={self.grammar_root!r}, "
            f"grammar_lazy={self.grammar_lazy}, "
            f"grammar_trigger_patterns={self.grammar_trigger_patterns!r}, "
            f"grammar_trigger_tokens={self.grammar_trigger_tokens!r}, "
            f"logit_bias={self.logit_bias!r}, "
            f"respect_suppress_tokens={self.respect_suppress_tokens}"
            f")"
        )

    def print_chain(self) -> None:
        """Print the active sampler chain."""
        log(f'sampler chain: {self._chain_str}')

    def chain_name(self) -> str:
        """Get the name reported by libllama for the head of this sampler chain."""
        _not_null(self.smpl, 'self.smpl', 'SamplerParams.chain_name')
        return lib.llama_sampler_name(self.smpl)

    def chain_n(self) -> int:
        """Get the number of samplers in this chain."""
        _not_null(self.smpl, 'self.smpl', 'SamplerParams.chain_n')
        return lib.llama_sampler_chain_n(self.smpl)

    def get_seed(self) -> int:
        """Get the seed actually in use by this chain, as reported by libllama
        (`LLAMA_DEFAULT_SEED` if the chain has no seeded sampler)."""
        _not_null(self.smpl, 'self.smpl', 'SamplerParams.get_seed')
        return lib.llama_sampler_get_seed(self.smpl)

    def free(self) -> None:
        if self.smpl is not None:
            lib.llama_sampler_free(self.smpl)
            self.smpl = None

    def reset(self) -> None:
        _not_null(self.smpl, 'self.smpl', 'SamplerParams.reset')
        lib.llama_sampler_reset(self.smpl)

    def to_dict(self) -> dict:
        """Return the sampler parameters as a dictionary.

        NOTE: `penalty_last_n` and `dry_penalty_last_n` are reported as *resolved* values
        (a -1 passed to the constructor is replaced with the model's n_ctx during
        construction), and `seed` is reported as the resolved seed. The result of this
        function therefore round-trips to an identical sampler via `from_dict`."""
        return {
            # not including "llama"
            "seed"                    : self.seed,
            "top_k"                   : self.top_k,
            "top_p"                   : self.top_p,
            "min_p"                   : self.min_p,
            "xtc_probability"         : self.xtc_probability,
            "xtc_threshold"           : self.xtc_threshold,
            "typical_p"               : self.typical_p,
            "temp"                    : self.temp,
            "dynatemp_delta"          : self.dynatemp_delta,
            "dynatemp_exponent"       : self.dynatemp_exponent,
            "penalty_last_n"          : self.penalty_last_n,
            "penalty_repeat"          : self.penalty_repeat,
            "penalty_freq"            : self.penalty_freq,
            "penalty_present"         : self.penalty_present,
            "dry_multiplier"          : self.dry_multiplier,
            "dry_base"                : self.dry_base,
            "dry_allowed_length"      : self.dry_allowed_length,
            "dry_penalty_last_n"      : self.dry_penalty_last_n,
            "mirostat"                : self.mirostat,
            "mirostat_m"              : self.mirostat_m,
            "top_n_sigma"             : self.top_n_sigma,
            "mirostat_tau"            : self.mirostat_tau,
            "mirostat_eta"            : self.mirostat_eta,
            "adaptive_p_target"       : self.adaptive_p_target,
            "adaptive_p_decay"        : self.adaptive_p_decay,
            "dry_sequence_breakers"   : self.dry_sequence_breakers,
            "grammar_str"             : self.grammar_str,
            "grammar_root"            : self.grammar_root,
            "grammar_lazy"            : self.grammar_lazy,
            "grammar_trigger_patterns": self.grammar_trigger_patterns,
            "grammar_trigger_tokens"  : self.grammar_trigger_tokens,
            "logit_bias"              : self.logit_bias,
            "respect_suppress_tokens" : self.respect_suppress_tokens
        }

    @classmethod
    def from_dict(cls, llama: Llama, params_dict: dict):
        """Creates a SamplerParams instance from a dictionary.

        Args:
            llama: The Llama object associated with these parameters.
            params_dict: A dictionary containing the sampler parameters.

        Returns:
            A new SamplerParams instance.
        """
        # unknown keys (including a stray 'llama' key) are dropped rather than forwarded to
        # the constructor, which would raise TypeError
        valid = set(inspect.signature(cls.__init__).parameters) - {'self', 'llama'}
        filtered_params = {k: v for k, v in params_dict.items() if k in valid}
        dropped = set(params_dict.keys()) - valid
        if dropped:
            log(
                f'SamplerParams.from_dict: ignoring unknown parameter(s) '
                f'{sorted(dropped)}', 2
            )
        return cls(llama=llama, **filtered_params)

class CustomSamplerChain:
    """Allows for the creation of arbitrary custom sampler chains.

    Unlike `SamplerParams`, which constructs a sampler chain based on a fixed set of logic,
    this class allows the user to add samplers one by one in any order.

    Each `add_*` method adds a new sampler to the chain and returns `self`, allowing for
    method chaining. This object can then be used in place of a `SamplerParams` object.

    NOTE: `greedy`, `dist`, `mirostat` and `adaptive-p` all *select* a token rather than only
    modifying the distribution, so exactly one of them should be last in the chain."""

    def __init__(self, llama: Llama):
        """Initializes an empty custom sampler chain.

        Args:
            llama: The Llama instance this sampler chain will be associated with."""
        self.llama = llama
        self.smpl = None
        self._chain_str = ''

        sparams = lib.llama_sampler_chain_default_params()
        _not_null(sparams, 'sparams', 'CustomSamplerChain.__init__')

        smpl = lib.llama_sampler_chain_init(sparams)
        _not_null(smpl, 'smpl', 'CustomSamplerChain.__init__')

        self.smpl = smpl

    def __del__(self):
        self.free()

    def free(self) -> None:
        if self.smpl is not None:
            lib.llama_sampler_free(self.smpl)
            self.smpl = None

    def reset(self) -> None:
        """Resets the state of the samplers in the chain."""
        _not_null(self.smpl, 'self.smpl', 'CustomSamplerChain.reset')
        lib.llama_sampler_reset(self.smpl)

    def print_chain(self) -> None:
        """Print the active sampler chain as it has been constructed."""
        log(f'sampler chain: {self._chain_str}')

    def chain_name(self) -> str:
        """Get the name reported by libllama for the head of this sampler chain."""
        _not_null(self.smpl, 'self.smpl', 'CustomSamplerChain.chain_name')
        return lib.llama_sampler_name(self.smpl)

    def chain_n(self) -> int:
        """Get the number of samplers currently in this chain."""
        _not_null(self.smpl, 'self.smpl', 'CustomSamplerChain.chain_n')
        return lib.llama_sampler_chain_n(self.smpl)

    def get_seed(self) -> int:
        """Get the seed of the last seeded sampler in this chain, as reported by libllama
        (`LLAMA_DEFAULT_SEED` if none)."""
        _not_null(self.smpl, 'self.smpl', 'CustomSamplerChain.get_seed')
        return lib.llama_sampler_get_seed(self.smpl)

    def _add_to_chain_str(self, s: str):
        if self._chain_str:
            self._chain_str += ' -> '
        self._chain_str += s

    #
    # The methods below correspond to the different types of samplers
    # that can be added to the chain.
    #

    def add_logit_bias(self, logit_bias: Optional[dict[int, float]]) -> 'CustomSamplerChain':
        """Adds a logit bias sampler."""
        if logit_bias is not None and len(logit_bias) > 0:
            if len(logit_bias) == 1:
                self._add_to_chain_str(f'one logit bias')
            else:
                self._add_to_chain_str(f'{len(logit_bias)} logit biases')
            logit_bias_arr = _internals.get_logit_bias_array(logit_bias)
            lib.llama_sampler_chain_add(self.smpl, lib.llama_sampler_init_logit_bias(
                n_vocab=self.llama._n_vocab,
                n_logit_bias=len(logit_bias),
                logit_bias=logit_bias_arr
            ))
        return self

    def add_suppress_tokens(
        self,
        tokens: Optional[list[int]] = None,
        bias: float = float('-inf')
    ) -> 'CustomSamplerChain':
        """Adds a logit bias sampler holding the model's suppress tokens at -INFINITY.

        Args:
            tokens: The tokens to suppress. Defaults to the model's own
                `tokenizer.ggml.suppress_tokens` list.
            bias: The bias to apply (default: -INFINITY, i.e. hard suppression)."""
        _tokens = tokens if tokens is not None else self.llama.suppress_tokens()
        if len(_tokens) == 0:
            return self
        self._add_to_chain_str(f'{len(_tokens)} suppressed')
        logit_bias_arr = _internals.get_logit_bias_array({t: bias for t in _tokens})
        lib.llama_sampler_chain_add(self.smpl, lib.llama_sampler_init_logit_bias(
            n_vocab=self.llama._n_vocab,
            n_logit_bias=len(_tokens),
            logit_bias=logit_bias_arr
        ))
        return self

    def add_penalties(
        self,
        penalty_last_n: Optional[int] = None,
        penalty_repeat: Optional[float] = None,
        penalty_freq: Optional[float] = None,
        penalty_present: Optional[float] = None
    ) -> 'CustomSamplerChain':
        """Adds a penalties sampler."""
        _penalty_last_n = penalty_last_n if penalty_last_n is not None else (
            _ParamDefaults.penalty_last_n
        )
        _penalty_repeat = penalty_repeat if penalty_repeat is not None else (
            _ParamDefaults.penalty_repeat
        )
        _penalty_freq = penalty_freq if penalty_freq is not None else (
            _ParamDefaults.penalty_freq
        )
        _penalty_present = penalty_present if penalty_present is not None else (
            _ParamDefaults.penalty_present
        )

        final_last_n = _penalty_last_n if _penalty_last_n >= 0 else self.llama.n_ctx()

        if final_last_n != 0 and any(
            [_penalty_repeat != 1.0, _penalty_present != 0.0, _penalty_freq != 0.0]
        ):
            chain_str = f'penalty last:{final_last_n}'
            if _penalty_repeat != 1.0: chain_str += f' rept:{_penalty_repeat:.3f}'
            if _penalty_present != 0.0: chain_str += f' pres:{_penalty_present:.3f}'
            if _penalty_freq != 0.0: chain_str += f' freq:{_penalty_freq:.3f}'
            self._add_to_chain_str(chain_str)

            lib.llama_sampler_chain_add(self.smpl, lib.llama_sampler_init_penalties(
                n_vocab=self.llama._n_vocab,
                penalty_last_n=final_last_n,
                penalty_repeat=_penalty_repeat,
                penalty_freq=_penalty_freq,
                penalty_present=_penalty_present
            ))
        return self

    def add_xtc(
        self,
        p: Optional[float] = None,
        t: Optional[float] = None,
        seed: Optional[int] = None
    ) -> 'CustomSamplerChain':
        """Adds an XTC sampler."""
        _p = p if p is not None else _ParamDefaults.xtc_probability
        _t = t if t is not None else _ParamDefaults.xtc_threshold
        _seed = _resolve_seed(seed)

        if _p > 0.0:
            self._add_to_chain_str(f'XTC p:{_p:.2f} t:{_t:.2f}')
            lib.llama_sampler_chain_add(
                self.smpl, lib.llama_sampler_init_xtc(
                    p=_p,
                    t=_t,
                    min_keep=1,
                    seed=_seed
                )
            )
        return self

    def add_dry(
        self,
        multiplier: Optional[float] = None,
        base: Optional[float] = None,
        allowed_length: Optional[int] = None,
        penalty_last_n: Optional[int] = None,
        sequence_breakers: Optional[list[str]] = None
    ) -> 'CustomSamplerChain':
        """Adds a DRY sampler.

        NOTE: libllama requires `multiplier != 0` AND `base >= 1.0` AND a non-zero
        `penalty_last_n`; otherwise it silently installs an empty sampler. A negative
        `penalty_last_n` is resolved to the model's n_ctx here, since libllama clamps it
        to 0, which would disable DRY."""
        _multiplier = multiplier if multiplier is not None else _ParamDefaults.dry_multiplier
        _base = base if base is not None else _ParamDefaults.dry_base
        _allowed_length = allowed_length if allowed_length is not None else (
            _ParamDefaults.dry_allowed_length
        )
        _penalty_last_n = penalty_last_n if penalty_last_n is not None else (
            _ParamDefaults.dry_penalty_last_n
        )
        _seq_breakers = sequence_breakers if sequence_breakers is not None else (
            _ParamDefaults.dry_sequence_breakers
        )

        if _multiplier > 0.0:
            if _base < 1.0:
                log(
                    f'DRY requires base >= 1.0 (got {_base:.2f}); libllama will disable DRY',
                    2
                )
            if _penalty_last_n < 0:
                _penalty_last_n = self.llama.n_ctx()

            self._add_to_chain_str(
                f'DRY x{_multiplier:.2f} base:{_base:.2f} len:{_allowed_length}'
            )
            _not_null(self.llama._vocab, 'llama._vocab', 'CustomSamplerChain.add_dry')
            _internals.check_dry_seq_breakers(_seq_breakers)
            if len(_seq_breakers) > 0:
                arr = _internals.get_char_p_array(_seq_breakers)
                n_breakers = len(_seq_breakers)
            else:
                arr, n_breakers = None, 0
            lib.llama_sampler_chain_add(self.smpl, lib.llama_sampler_init_dry(
                vocab=self.llama._vocab,
                dry_multiplier=_multiplier,
                dry_base=_base,
                dry_allowed_length=_allowed_length,
                dry_penalty_last_n=_penalty_last_n,
                seq_breakers=arr,
                num_breakers=n_breakers
            ))
        return self

    def add_grammar(
        self,
        grammar_str: str,
        grammar_root: str = 'root'
    ) -> 'CustomSamplerChain':
        """Adds a GBNF grammar sampler.

        Raises ValueError if the grammar fails to parse.

        NOTE: the grammar sampler constrains the distribution, so it should be added before
        the terminal selector (greedy / dist / mirostat / adaptive-p)."""
        _not_null(self.llama._vocab, 'llama._vocab', 'CustomSamplerChain.add_grammar')
        grmr = lib.llama_sampler_init_grammar(
            vocab=self.llama._vocab,
            grammar_str=grammar_str,
            grammar_root=grammar_root
        )
        if not grmr:
            raise ValueError(
                f'CustomSamplerChain.add_grammar: failed to parse the GBNF grammar '
                f'(root symbol: {grammar_root!r})'
            )
        self._add_to_chain_str(f'grammar:{grammar_root}')
        lib.llama_sampler_chain_add(self.smpl, grmr)
        return self

    def add_grammar_lazy(
        self,
        grammar_str: str,
        grammar_root: str = 'root',
        trigger_patterns: Optional[list[str]] = None,
        trigger_tokens: Optional[list[int]] = None
    ) -> 'CustomSamplerChain':
        """Adds a lazy GBNF grammar sampler, which only engages once one of its triggers
        matches.

        Args:
            trigger_patterns: Regexes matched from the start of the generated text; the
                grammar is fed content starting from the first match group.
            trigger_tokens: Token IDs that engage the grammar, starting from the trigger
                token itself.

        Raises ValueError if the grammar fails to parse."""
        _not_null(self.llama._vocab, 'llama._vocab', 'CustomSamplerChain.add_grammar_lazy')
        _patterns = trigger_patterns if trigger_patterns is not None else []
        _tokens   = trigger_tokens   if trigger_tokens   is not None else []
        arr_tokens = (
            (lib.llama_token * len(_tokens))(*_tokens) if len(_tokens) > 0 else None
        )
        grmr = lib.llama_sampler_init_grammar_lazy_patterns(
            vocab=self.llama._vocab,
            grammar_str=grammar_str,
            grammar_root=grammar_root,
            trigger_patterns=_patterns,
            num_trigger_patterns=len(_patterns),
            trigger_tokens=arr_tokens,
            num_trigger_tokens=len(_tokens)
        )
        if not grmr:
            raise ValueError(
                f'CustomSamplerChain.add_grammar_lazy: failed to parse the GBNF grammar '
                f'(root symbol: {grammar_root!r})'
            )
        self._add_to_chain_str(
            f'grammar-lazy:{grammar_root} ({len(_patterns)} patterns, {len(_tokens)} tokens)'
        )
        lib.llama_sampler_chain_add(self.smpl, grmr)
        return self

    def add_greedy(self) -> 'CustomSamplerChain':
        """Adds a greedy sampler (always picks the most likely token)."""
        self._add_to_chain_str('greedy')
        lib.llama_sampler_chain_add(self.smpl, lib.llama_sampler_init_greedy())
        return self

    def add_top_k(self, k: Optional[int] = None) -> 'CustomSamplerChain':
        """Adds a top-k sampler."""
        _k = k if k is not None else _ParamDefaults.top_k
        if _k > 0:
            self._add_to_chain_str(f'top-k {_k}')
            lib.llama_sampler_chain_add(self.smpl, lib.llama_sampler_init_top_k(k=_k))
        return self

    def add_typical_p(self, p: Optional[float] = None) -> 'CustomSamplerChain':
        """Adds a typical-p sampler."""
        _p = p if p is not None else _ParamDefaults.typical_p
        if _p < 1.0:
            self._add_to_chain_str(f'typical-p {_p:.2f}')
            lib.llama_sampler_chain_add(
                self.smpl, lib.llama_sampler_init_typical(p=_p, min_keep=1)
            )
        return self

    def add_top_p(self, p: Optional[float] = None) -> 'CustomSamplerChain':
        """Adds a top-p sampler."""
        _p = p if p is not None else _ParamDefaults.top_p
        if _p < 1.0:
            self._add_to_chain_str(f'top-p {_p:.2f}')
            lib.llama_sampler_chain_add(
                self.smpl, lib.llama_sampler_init_top_p(p=_p, min_keep=1)
            )
        return self

    def add_min_p(self, p: Optional[float] = None) -> 'CustomSamplerChain':
        """Adds a min-p sampler."""
        _p = p if p is not None else _ParamDefaults.min_p
        if _p > 0.0:
            self._add_to_chain_str(f'min-p {_p:.3f}')
            lib.llama_sampler_chain_add(
                self.smpl, lib.llama_sampler_init_min_p(p=_p, min_keep=1)
            )
        return self

    def add_top_n_sigma(self, n: Optional[float] = None) -> 'CustomSamplerChain':
        """Adds a top-n-sigma sampler."""
        _n = n if n is not None else _ParamDefaults.top_n_sigma
        if _n > 0.0:
            self._add_to_chain_str(f'top-n-sigma {_n:.2f}')
            lib.llama_sampler_chain_add(self.smpl, lib.llama_sampler_init_top_n_sigma(n=_n))
        return self

    def add_temp(self, t: Optional[float] = None) -> 'CustomSamplerChain':
        """Adds a temperature sampler."""
        _t = t if t is not None else _ParamDefaults.temp
        self._add_to_chain_str(f'temp {_t:.2f}')
        lib.llama_sampler_chain_add(self.smpl, lib.llama_sampler_init_temp(t=_t))
        return self

    def add_temp_ext(
        self,
        t: Optional[float] = None,
        delta: Optional[float] = None,
        exponent: Optional[float] = None
    ) -> 'CustomSamplerChain':
        """Adds a dynamic temperature (entropy) sampler."""
        _t = t if t is not None else _ParamDefaults.temp
        _delta = delta if delta is not None else _ParamDefaults.dynatemp_delta
        _exponent = exponent if exponent is not None else _ParamDefaults.dynatemp_exponent

        self._add_to_chain_str(f'temp {_t:.2f} +/- {abs(_delta):.2f}')
        lib.llama_sampler_chain_add(
            self.smpl, lib.llama_sampler_init_temp_ext(
                t=_t,
                delta=abs(_delta),
                exponent=_exponent
            )
        )
        return self

    def add_mirostat_v1(
        self,
        tau: Optional[float] = None,
        eta: Optional[float] = None,
        m: Optional[int] = None,
        seed: Optional[int] = None
    ) -> 'CustomSamplerChain':
        """Adds a mirostat v1 sampler (terminal: it selects the token)."""
        _tau  = tau  if tau  is not None else _ParamDefaults.mirostat_tau
        _eta  = eta  if eta  is not None else _ParamDefaults.mirostat_eta
        _m    = m    if m    is not None else _ParamDefaults.mirostat_m
        _seed = _resolve_seed(seed)

        self._add_to_chain_str(f'mirostat v1 tau:{_tau:.2f} eta:{_eta:.2f} m:{_m}')
        lib.llama_sampler_chain_add(
            self.smpl, lib.llama_sampler_init_mirostat(
                n_vocab=self.llama._n_vocab,
                seed=_seed,
                tau=_tau,
                eta=_eta,
                m=_m
            )
        )
        return self

    def add_mirostat_v2(
        self,
        tau: Optional[float] = None,
        eta: Optional[float] = None,
        seed: Optional[int] = None
    ) -> 'CustomSamplerChain':
        """Adds a mirostat v2 sampler (terminal: it selects the token)."""
        _tau  = tau  if tau  is not None else _ParamDefaults.mirostat_tau
        _eta  = eta  if eta  is not None else _ParamDefaults.mirostat_eta
        _seed = _resolve_seed(seed)

        self._add_to_chain_str(f'mirostat v2 tau:{_tau:.2f} eta:{_eta:.2f}')
        lib.llama_sampler_chain_add(
            self.smpl, lib.llama_sampler_init_mirostat_v2(
                seed=_seed,
                tau=_tau,
                eta=_eta
            )
        )
        return self

    def add_adaptive_p(
        self,
        target: Optional[float] = None,
        decay: Optional[float] = None,
        seed: Optional[int] = None
    ) -> 'CustomSamplerChain':
        """Adds an adaptive-p sampler (terminal: it selects the token).

        adaptive-p selects tokens near `target` probability, tracking the achieved
        probability with an exponential moving average of decay `decay` (history is
        roughly 1/(1-decay) tokens). Upstream recommends min-p as the only truncation
        sampler preceding it, so this should be the last sampler in the chain.

        ref: https://github.com/ggml-org/llama.cpp/pull/17927"""
        _target = target if target is not None else _ParamDefaults.adaptive_p_target
        _decay  = decay  if decay  is not None else _ParamDefaults.adaptive_p_decay
        _seed   = _resolve_seed(seed)

        if not (0.0 <= _decay <= 0.99):
            log(
                f'CustomSamplerChain.add_adaptive_p: decay {_decay:.2f} is outside the valid '
                f'range 0.0 - 0.99; clamping', 2
            )
            _decay = min(max(_decay, 0.0), 0.99)

        self._add_to_chain_str(f'adaptive-p target:{_target:.3f} decay:{_decay:.2f}')
        lib.llama_sampler_chain_add(
            self.smpl, lib.llama_sampler_init_adaptive_p(
                target=_target,
                decay=_decay,
                seed=_seed
            )
        )
        return self

    def add_infill(self) -> 'CustomSamplerChain':
        """Adds an infill (fill-in-the-middle) sampler.

        Meant to be used after top-k and top-p sampling, and before the terminal selector."""
        _not_null(self.llama._vocab, 'llama._vocab', 'CustomSamplerChain.add_infill')
        self._add_to_chain_str('infill')
        lib.llama_sampler_chain_add(
            self.smpl, lib.llama_sampler_init_infill(vocab=self.llama._vocab)
        )
        return self

    def add_dist(self, seed: Optional[int] = None) -> 'CustomSamplerChain':
        """Adds a distribution sampler, which performs the random sampling from the modified
        logit distribution. This should usually be the last sampler in the chain."""
        _seed = _resolve_seed(seed)
        self._add_to_chain_str('dist')
        lib.llama_sampler_chain_add(
            self.smpl, lib.llama_sampler_init_dist(seed=_seed)
        )
        return self

class SamplerPreset:
    """A named, model-independent set of sampler parameter values.

    A `SamplerPreset` carries no reference to a `Llama` instance, so presets can be defined
    at module scope and reused across models. Call `to_params(llama)` (or let
    `Llama.generate(..., sampler_preset=...)` do it) to materialize the `SamplerParams`
    that libllama actually needs.

    Every parameter defaults to None, which means "use the value from `_ParamDefaults`".
    Use `replace()` to derive a new preset from an existing one:

        >>> MY_PRESET = DEFAULT_PRESET.replace(name='creative', temp=1.2, top_k=160)"""

    def __init__(
        self,
        name: str = 'custom',

        seed:               Optional[int]   = None,
        top_k:              Optional[int]   = None,
        top_p:              Optional[float] = None,
        min_p:              Optional[float] = None,
        xtc_probability:    Optional[float] = None,
        xtc_threshold:      Optional[float] = None,
        typical_p:          Optional[float] = None,
        temp:               Optional[float] = None,
        dynatemp_delta:     Optional[float] = None,
        dynatemp_exponent:  Optional[float] = None,
        penalty_last_n:     Optional[int]   = None,
        penalty_repeat:     Optional[float] = None,
        penalty_freq:       Optional[float] = None,
        penalty_present:    Optional[float] = None,
        dry_multiplier:     Optional[float] = None,
        dry_base:           Optional[float] = None,
        dry_allowed_length: Optional[int]   = None,
        dry_penalty_last_n: Optional[int]   = None,
        mirostat:           Optional[int]   = None,
        mirostat_m:         Optional[int]   = None,
        top_n_sigma:        Optional[float] = None,
        mirostat_tau:       Optional[float] = None,
        mirostat_eta:       Optional[float] = None,
        adaptive_p_target:  Optional[float] = None,
        adaptive_p_decay:   Optional[float] = None,

        dry_sequence_breakers: Optional[list[str]] = None,

        grammar_str:              Optional[str]       = None,
        grammar_root:             Optional[str]       = None,
        grammar_lazy:             Optional[bool]      = None,
        grammar_trigger_patterns: Optional[list[str]] = None,
        grammar_trigger_tokens:   Optional[list[int]] = None,

        logit_bias: Optional[dict[int, float]] = None,

        respect_suppress_tokens: Optional[bool] = None
    ):
        self.name = name

        self.seed               = seed
        self.top_k              = top_k
        self.top_p              = top_p
        self.min_p              = min_p
        self.xtc_probability    = xtc_probability
        self.xtc_threshold      = xtc_threshold
        self.typical_p          = typical_p
        self.temp               = temp
        self.dynatemp_delta     = dynatemp_delta
        self.dynatemp_exponent  = dynatemp_exponent
        self.penalty_last_n     = penalty_last_n
        self.penalty_repeat     = penalty_repeat
        self.penalty_freq       = penalty_freq
        self.penalty_present    = penalty_present
        self.dry_multiplier     = dry_multiplier
        self.dry_base           = dry_base
        self.dry_allowed_length = dry_allowed_length
        self.dry_penalty_last_n = dry_penalty_last_n
        self.mirostat           = mirostat
        self.mirostat_m         = mirostat_m
        self.top_n_sigma        = top_n_sigma
        self.mirostat_tau       = mirostat_tau
        self.mirostat_eta       = mirostat_eta
        self.adaptive_p_target  = adaptive_p_target
        self.adaptive_p_decay   = adaptive_p_decay

        self.dry_sequence_breakers = dry_sequence_breakers

        self.grammar_str              = grammar_str
        self.grammar_root             = grammar_root
        self.grammar_lazy             = grammar_lazy
        self.grammar_trigger_patterns = grammar_trigger_patterns
        self.grammar_trigger_tokens   = grammar_trigger_tokens

        self.logit_bias = logit_bias

        self.respect_suppress_tokens = respect_suppress_tokens

    # names of every parameter that maps 1:1 onto a SamplerParams constructor argument
    _PARAMS = (
        'seed', 'top_k', 'top_p', 'min_p', 'xtc_probability', 'xtc_threshold', 'typical_p',
        'temp', 'dynatemp_delta', 'dynatemp_exponent', 'penalty_last_n', 'penalty_repeat',
        'penalty_freq', 'penalty_present', 'dry_multiplier', 'dry_base', 'dry_allowed_length',
        'dry_penalty_last_n', 'mirostat', 'mirostat_m', 'top_n_sigma', 'mirostat_tau',
        'mirostat_eta', 'adaptive_p_target', 'adaptive_p_decay', 'dry_sequence_breakers',
        'grammar_str', 'grammar_root', 'grammar_lazy', 'grammar_trigger_patterns',
        'grammar_trigger_tokens', 'logit_bias', 'respect_suppress_tokens'
    )

    def __repr__(self) -> str:
        args = ', '.join(f'{k}={getattr(self, k)!r}' for k in self._PARAMS)
        return f"SamplerPreset(name={self.name!r}, {args})"

    def to_params(self, llama: Llama) -> SamplerParams:
        """Materialize a `SamplerParams` for the given model from this preset."""
        return SamplerParams(
            llama = llama,
            **{k: getattr(self, k) for k in self._PARAMS}
        )

    def replace(self, **kwargs) -> 'SamplerPreset':
        """Return a copy of this preset with the given fields overridden.

        Only `name` and the names in `SamplerPreset._PARAMS` are accepted."""
        bad = set(kwargs.keys()) - set(self._PARAMS) - {'name'}
        if bad:
            raise ValueError(
                f'SamplerPreset.replace: unknown parameter(s) {sorted(bad)}'
            )
        values = {k: getattr(self, k) for k in self._PARAMS}
        values.update(kwargs)
        return SamplerPreset(name=kwargs.get('name', self.name), **values)

    def resolved(self) -> dict:
        """Return the effective parameter values, with every None replaced by the value
        from `_ParamDefaults`. Unlike `SamplerParams.to_dict()`, this needs no model."""
        return {
            k: (
                getattr(_ParamDefaults, k) if getattr(self, k) is None else getattr(self, k)
            )
            for k in self._PARAMS
        }

    def to_dict(self) -> dict:
        """Return this preset as a dictionary (unresolved; None means "use the default")."""
        out = {'name': self.name}
        out.update({k: getattr(self, k) for k in self._PARAMS})
        return out

    @classmethod
    def from_dict(cls, preset_dict: dict) -> 'SamplerPreset':
        """Create a `SamplerPreset` from a dictionary produced by `to_dict()`.

        Unknown keys are ignored rather than forwarded to the constructor."""
        valid = set(cls._PARAMS)
        filtered = {k: v for k, v in preset_dict.items() if k in valid}
        dropped = set(preset_dict.keys()) - valid - {'name'}
        if dropped:
            log(
                f'SamplerPreset.from_dict: ignoring unknown parameter(s) {sorted(dropped)}',
                2
            )
        return cls(name=preset_dict.get('name', 'custom'), **filtered)

#
# Presets
#
# To add another one, derive it from DEFAULT_PRESET:
#
#     CREATIVE_PRESET = DEFAULT_PRESET.replace(
#         name='creative', temp=1.25, top_k=160, top_p=0.98, min_p=0.05, mirostat=0
#     )
#

DEFAULT_PRESET = SamplerPreset(name='default')
"""The default preset: every parameter left unset, so all values come from `_ParamDefaults`.

Equivalent to constructing `SamplerParams(llama)` with no arguments, except that the seed
is resolved at construction time rather than being fixed here."""

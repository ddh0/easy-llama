# thread.py
# https://github.com/ddh0/easy-llama/
# MIT License -- Copyright (c) 2024 Dylan Halladay

"""This file provides functionality for multi-turn conversations with Llama models."""

import sys
import jinja2

from jinja2.ext import Extension
from jinja2.parser import Parser

from enum      import Enum
from .sampling import SamplerPreset, DEFAULT_PRESET
from typing    import Optional, Any
from .utils    import (
    _SupportsWriteAndFlush, ANSI, log, str_encode, suppress_output, KeyboardInterruptHandler,
    exc_to_str, get_verbose
)

from . import llama as _llama # avoid confusion with Thread.llama attribute

class IgnoreHFGenerationTags(Extension):
    """Ignore HuggingFace format `{% generation %}` and `{% endgeneration %}` tags when parsing
    jinja2 chat templates."""
    tags = {"generation"}
    def parse(self, parser: Parser):
        parser.stream.skip(1)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)

_CHAT_TEMPLATE_ENV = jinja2.Environment(
    extensions=[IgnoreHFGenerationTags], # XXX: do we also need to handle raise_exception, or no?
    trim_blocks=True, # TODO: double-check these params
    lstrip_blocks=True,
)

class Role(Enum):
    UNKNOWN = -1
    SYSTEM  = 0
    USER    = 1
    BOT     = 2
    TOOL    = 3

    def to_str(self) -> str:
        """The role name as chat templates expect to see it (matches the role strings used
        by llama.cpp's common/chat.cpp)."""
        if self == Role.SYSTEM:
            return 'system'
        elif self == Role.USER:
            return 'user'
        elif self == Role.BOT:
            return 'assistant'
        elif self == Role.TOOL:
            return 'tool'
        else:
            return 'unknown'

class Thread:
    """A multi-turn conversation backed by a single `Llama` instance.

    NOTE: a `Thread` owns the model's memory for as long as it holds it. Two `Thread` objects
    sharing one `Llama` will clobber each other's KV cache, since the cache is keyed on
    position and `seq_id 0` only."""

    def __init__(
        self,
        llama: _llama.Llama,

        sampler_preset:       Optional[SamplerPreset]  = None,
        chat_template:        Optional[str]            = None,
        chat_template_kwargs: Optional[dict[str, Any]] = None,
        stop_tokens:          Optional[list[int]]      = None
    ):
        """Create a conversation thread.

        - sampler_preset:
            The `SamplerPreset` used for every generation in this thread. Defaults to
            `DEFAULT_PRESET` (all values from `_ParamDefaults`).
        - chat_template:
            A Jinja chat template. Defaults to the template embedded in the GGUF; if the
            model has none, you must supply one here or generation will fail.
        - chat_template_kwargs:
            Extra variables merged into the template render context, for templates that
            reference anything beyond `messages` and `add_generation_prompt`.
        - stop_tokens:
            Token IDs that end generation. Defaults to the model's EOG tokens. Pass `[]` to
            disable early stopping entirely."""
        if not isinstance(llama, _llama.Llama):
            raise TypeError(
                f'Thread.__init__: llama must be an instance of {_llama.Llama}, not '
                f'{type(llama)}'
            )

        llama._validate_model_state()
        if llama.vocab_only:
            raise RuntimeError(
                f'Thread.__init__: cannot create a Thread with a vocab-only Llama!'
            )

        self.llama = llama

        self._llama_chat_template = self.llama.chat_template()

        # NOTE: construct a fresh SamplerPreset rather than sharing DEFAULT_PRESET, so that
        # mutating thread.sampler_preset cannot affect other threads
        self.sampler_preset = sampler_preset if sampler_preset is not None else SamplerPreset(
            name=DEFAULT_PRESET.name
        )
        self.chat_template = chat_template if chat_template is not None else self._llama_chat_template
        self.chat_template_kwargs = chat_template_kwargs if chat_template_kwargs is not None else {}
        self.stop_tokens = stop_tokens if stop_tokens is not None else self.llama.eog_tokens
        self.messages: list[dict[str, Any]] = []

        # compiled lazily by _render_msgs, and recompiled if chat_template changes
        self._compiled_template: Optional[jinja2.Template] = None
        self._compiled_for: Optional[str] = None

        if self.chat_template is None:
            log(
                f'Thread: this model has no chat template in its GGUF header; call '
                f'Thread.set_chat_template(...) or pass chat_template= before generating', 2
            )

    def __repr__(self) -> str:
        return (
            f"Thread("
            f"llama={self.llama!r}, "
            f"sampler_preset={self.sampler_preset!r}, "
            f"chat_template={self.chat_template!r}, "
            f"chat_template_kwargs={self.chat_template_kwargs!r}, "
            f"n_messages={len(self.messages)}"
            f")"
        )

    def set_chat_template(self, chat_template: str) -> None:
        """Replace this thread's chat template. Clears the compiled template cache."""
        self.chat_template = chat_template
        self._compiled_template = None
        self._compiled_for = None

    def _get_template(self) -> jinja2.Template:
        """Return the compiled chat template, compiling (or recompiling) as needed."""
        if self.chat_template is None:
            exc_str = '_render_msgs: unable to render messages because no chat template is set!'
            hint = (
                f'this usually happens when the GGUF file header fails to specify a chat '
                f'template. you can specify a jinja2 chat template when initializing the '
                f'Thread using `chat_template`, or later with `set_chat_template()`.'
            )
            log(f'{exc_str} {hint}', 3)
            raise ValueError(f'{exc_str} {hint}')

        if self._compiled_template is None or self._compiled_for != self.chat_template:
            try:
                self._compiled_template = _CHAT_TEMPLATE_ENV.from_string(self.chat_template)
                self._compiled_for = self.chat_template
            except Exception as exc:
                exc_str = f'_render_msgs: error creating chat template: {exc_to_str(exc)}'
                log(exc_str, 3)
                raise ValueError(exc_str) from exc

        return self._compiled_template

    def _render_msgs(self, add_generation_prompt: bool = True) -> str:
        """Render the content of this Thread using the chat template."""

        template = self._get_template()

        jinja_messages = []

        for message in self.messages:
            try:
                role = message['role']
            except KeyError:
                log(f'_render_msgs: skipping message with no role!', 2)
                continue
            try:
                content = message['content']
            except KeyError:
                log(f'_render_msgs: skipping message with no content!', 2)
                continue

            if not content:
                log(f'_render_msgs: {role} message content is empty (keeping anyway)', 2)

            if not isinstance(role, Role):
                raise ValueError(f'_render_msgs: message has invalid role {role!r}')
            if role == Role.UNKNOWN:
                raise ValueError(
                    f'_render_msgs: message has the UNKNOWN role, which cannot be rendered'
                )

            # pass through any extra keys (tool_calls, reasoning_content, names, etc.) so
            # that templates which reference them still work
            jinja_message = {'role': role.to_str(), 'content': content}
            for key, value in message.items():
                if key not in ('role', 'content'):
                    jinja_message[key] = value
            jinja_messages.append(jinja_message)

        conv_context = {
            'messages': jinja_messages,
            'add_generation_prompt': add_generation_prompt,
            **self.chat_template_kwargs
        }

        try:
            return template.render(conv_context)
        except Exception as exc:
            exc_str = (
                f"_render_msgs: error rendering chat template with context: {exc_to_str(exc)}"
            )
            log(exc_str, 3)
            raise ValueError(exc_str) from exc

    def get_input_ids(self, add_generation_prompt: bool = True) -> list[int]:
        """Get a list of token IDs in this thread, to be used for inference

        - add_generation_prompt:
            Whether or not to include the bot prefix tokens at the end of the input IDs."""
        thread_chat_string = self._render_msgs(add_generation_prompt=add_generation_prompt)
        input_ids = self.llama.tokenize(
            text_bytes=str_encode(thread_chat_string),
            add_special=True,
            parse_special=True
        )
        return input_ids

    def send(self, content: str, n_predict: Optional[int] = None) -> str:
        """Send a message in this thread and return the generated response.
        This adds your message and the bot's message to the thread."""
        self.messages.append({
            'role': Role.USER,
            'content': content
        })
        response_toks = self.llama.generate(
            input_tokens=self.get_input_ids(add_generation_prompt=True),
            n_predict=n_predict if n_predict is not None else -1,
            stop_tokens=self.stop_tokens,
            sampler_preset=self.sampler_preset
        )
        response_txt = self.llama.detokenize(response_toks, special=False)
        self.messages.append({
            'role': Role.BOT,
            'content': response_txt
        })
        return response_txt

    def set_sys_prompt(self, content: str) -> None:
        """Set the system prompt used in this thread."""
        if len(self.messages) > 0 and self.messages[0]['role'] == Role.SYSTEM:
            self.messages[0]['content'] = content
        else:
            self.messages.insert(0, {'role': Role.SYSTEM, 'content': content})

    def as_string(self) -> str:
        """Return this thread's message history as a string"""
        return self._render_msgs(add_generation_prompt=False)

    def add_message(self, role: Role, content: str, **extra) -> None:
        """Append a message to `Thread.messages` with the specified role and content

        - role:
            The role of the message.
        - content:
            The text content of the message.
        - extra:
            Any additional keys to store alongside the message. They are passed through to
            the chat template verbatim, for templates that expect `tool_calls` or similar."""
        if role not in Role:
            raise ValueError(f'Thread.add_message: invalid role {role!r}')
        if role == Role.UNKNOWN:
            raise ValueError(f'Thread.add_message: cannot add a message with role UNKNOWN')
        message: dict[str, Any] = {'role': role, 'content': content}
        message.update(extra)
        self.messages.append(message)

    def warmup(self) -> None:
        """Ingest the content of this thread into the model's memory"""
        input_ids = self.get_input_ids()
        if self.llama._first_valid_pos(input_ids) < len(input_ids):
            _llama.log_verbose('Thread.warmup: processing thread content with model ...')
            with suppress_output(disable=get_verbose()):
                self.llama.eval(
                    input_tokens=input_ids,
                    logits_all=False
                )
        _llama.log_verbose('Thread.warmup: done')

    def interact(self, stream: bool = True, n_predict: Optional[int] = None) -> None:
        """Start an interactive terminal-based chat using this thread"""
        R = ANSI.MODE_RESET_ALL
        B = ANSI.FG_BRIGHT_CYAN
        G = ANSI.FG_BRIGHT_GREEN
        with KeyboardInterruptHandler():
            print()
            while True:
                try:
                    user_input = input(f'{R}  > {G}')
                except EOFError:
                    # ctrl-D ends the conversation
                    print(R, flush=True)
                    break
                print(R, end='\n', flush=True)

                if stream:
                    self.messages.append({'role': Role.USER, 'content': user_input})
                    input_ids = self.get_input_ids(add_generation_prompt=True)
                    # stream UTF8 characters (as individual strings)
                    char_gen = self.llama.stream_chars(
                        input_tokens=input_ids,
                        n_predict=n_predict if n_predict is not None else -1,
                        stop_tokens=self.stop_tokens,
                        sampler_preset=self.sampler_preset
                    )
                    # print characters as they are generated
                    response_chars = []
                    for char in char_gen:
                        response_chars.append(char)
                        print(f"{B}{char}{R}", end='', flush=True)
                    # add complete response string as a bot message
                    response_str = "".join(response_chars)
                    self.messages.append({'role': Role.BOT, 'content': response_str})
                    print()
                    if not get_verbose():
                        print()

                else:
                    response = self.send(content=user_input, n_predict=n_predict)
                    print(f'\n{B}{response}{R}\n')

    def summarize(self, n_predict: int = 300) -> str:
        """Generate a summary of this thread."""
        thread_as_string = self.as_string()
        orig_thread_messages = self.messages.copy()
        self.messages = [
            {
                'role': Role.SYSTEM,
                'content': 'Follow the given instructions exactly. Do not add any unnecessary '
                           'information.'
            },
            {
                'role': Role.USER,
                'content': 'Please take your time to read through the following conversation '
                           'carefully. When you\'re done, write a single paragraph that '
                           'explains all of the most relevant details.'
                           f'\n\n```\n{thread_as_string}\n```\n\n'
                           'Now that you\'ve read the above conversation, provide a summary '
                           'in the form of a single paragraph.'
            }
        ]
        try:
            input_ids = self.get_input_ids(add_generation_prompt=True) # uses the above messages
            output_ids = self.llama.generate(
                input_tokens=input_ids,
                n_predict=n_predict,
                stop_tokens=self.stop_tokens,
                sampler_preset=self.sampler_preset
            )
            summary = self.llama.detokenize(output_ids, special=False)
        finally:
            # always restore the original history, even if generation fails
            self.messages = orig_thread_messages
        return summary

    def print_stats(self, file: Optional[_SupportsWriteAndFlush] = None) -> None:
        """Print stats about the context usage in this thread"""
        _file = sys.stdout if file is None else file
        input_ids = self.get_input_ids(add_generation_prompt=False)
        n_thread_tokens = len(input_ids)
        n_msgs = len(self.messages)
        n_ctx = self.llama._n_ctx
        c = (n_thread_tokens/n_ctx) * 100
        ctx_used_pct = int(c) + (c > int(c)) # round up to next integer
        print(f"{n_thread_tokens} / {n_ctx} tokens", file=_file)
        print(f"{ctx_used_pct}% of context used", file=_file)
        print(f"{n_msgs} messages", file=_file)

    def reset(self) -> None:
        """Clear this thread's message history and reset the underlying model."""
        self.messages = []
        self.llama.reset()

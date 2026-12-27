"""Preserve sampled Gemma actions when the browser appends tool results."""

from typing import Any

from verl.utils.tokenizer.continuous_token import (
    Gemma4ContinuousTokenBuilder,
    Gemma4VLContinuousTokenBuilder,
    MergeResult,
)
from verl.utils.tokenizer.continuous_token_wiring import (
    _CONTINUOUS_TOKEN_BUILDER_REGISTRY,
    ContinuousTokenModelFamily,
)


def _after_last(tokens: list[int], marker: int) -> int:
    try:
        return len(tokens) - tokens[::-1].index(marker)
    except ValueError as exc:
        raise ValueError("missing Gemma tool-call closing token") from exc


def _common_prefix_length(left: list[int], right: list[int]) -> int:
    for index, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return index
    return min(len(left), len(right))


class _BrowserBoundary:
    def merge_context_tokens(
        self,
        previous_messages: list[dict[str, Any]],
        updated_messages: list[dict[str, Any]],
        runtime_token_ids: list[int],
        *,
        tools=None,
        **media,
    ) -> MergeResult:
        self._assert_append_only(previous_messages, updated_messages)
        added = updated_messages[len(previous_messages) :]
        if not any(value is not None for value in media.values()):
            if added and all(message["role"] == "tool" for message in added):
                return self._merge_browser_results(
                    previous_messages[-1], added, runtime_token_ids, tools
                )
            if len(added) == 1 and added[0]["role"] == "user":
                return self._merge_user_turn(updated_messages, runtime_token_ids, tools)
        return super().merge_context_tokens(
            previous_messages, updated_messages, runtime_token_ids, tools=tools, **media
        )

    def _merge_browser_results(self, assistant, results, runtime, tools):
        if assistant["role"] != "assistant" or not assistant.get("tool_calls"):
            raise ValueError("Gemma tool results require a sampled assistant action")

        closing_id = self.tokenizer.convert_tokens_to_ids("<tool_call|>")
        sampled_end = _after_last(runtime, closing_id)
        sampled_tail = runtime[sampled_end:]
        opener = [self._tool_response_id]
        assistant_at_boundary = assistant
        if sampled_tail in ([], opener):
            # SGLang stops at the tool-call close. Any assistant prose before
            # the action is already present in the sampled prefix.
            assistant_at_boundary = {**assistant, "content": ""}

        # The native result suffix depends on just the current assistant's
        # call/result block. Avoid retokenizing the large search history.
        messages = [{"role": "user", "content": "Use the browser."}, assistant_at_boundary]
        rendered = self._render_tokens(messages, add_generation_prompt=False, tools=tools)
        rendered_end = _after_last(rendered, closing_id)
        expected = self._render_tokens(messages + results, add_generation_prompt=True, tools=tools)
        if (
            expected[:rendered_end] != rendered[:rendered_end]
            or expected[rendered_end : rendered_end + 1] != opener
        ):
            raise ValueError("Gemma template did not place tool results after the assistant action")

        result_tail = expected[rendered_end:]
        kept_tail = _common_prefix_length(sampled_tail, result_tail)
        rendered_tail = rendered[rendered_end:]
        if kept_tail < len(sampled_tail) and rendered_tail[: len(sampled_tail)] != sampled_tail:
            raise ValueError("Gemma tool boundary would remove tokens outside relocated prose")
        return _merge(runtime, result_tail[kept_tail:], trim=len(sampled_tail) - kept_tail)

    def _merge_user_turn(self, messages, runtime, tools):
        expected = self._render_tokens(messages, add_generation_prompt=True, tools=tools)
        if expected[: len(runtime)] == runtime:
            return _merge(runtime, expected[len(runtime) :])

        # The template can remove old reasoning on a new user turn. Keep the
        # sampled history and copy only the suffix at its final turn boundary.
        user_ids = self._tokenize_single_non_tool(
            messages[-1], tools=tools, add_generation_prompt=True
        )
        if user_ids and expected[-len(user_ids) :] == user_ids:
            before_user = expected[: -len(user_ids)]
            separator = self._turn_separator_ids
            boundaries = (separator, separator[:1], [self._tool_response_id])
            for boundary in boundaries:
                suffix = separator if boundary == separator[:1] else boundary
                if runtime[-len(boundary) :] == boundary and before_user[-len(suffix) :] == suffix:
                    return _merge(runtime, suffix[len(boundary) :] + user_ids)
        raise ValueError("no Gemma template boundary found for the new user turn")

    def align_response_metadata(
        self, merge_result, response_mask, response_logprobs=None, **kwargs
    ):
        if merge_result.removed_prefix_token_count > len(response_mask):
            raise ValueError("Gemma tool boundary would trim the initial prompt")
        if response_logprobs is not None and len(response_logprobs) != len(response_mask):
            raise ValueError("Gemma response mask and old logprobs have different lengths")
        return super().align_response_metadata(
            merge_result, response_mask, response_logprobs, **kwargs
        )


def _merge(runtime: list[int], appended: list[int], *, trim: int = 0) -> MergeResult:
    return MergeResult(
        token_ids=runtime[: len(runtime) - trim] + appended,
        appended_token_count=len(appended),
        removed_prefix_token_count=trim,
    )


class GemmaBrowserTokenBuilder(_BrowserBoundary, Gemma4ContinuousTokenBuilder):
    pass


class GemmaBrowserVLTokenBuilder(_BrowserBoundary, Gemma4VLContinuousTokenBuilder):
    pass


def install_gemma_browser_token_builder() -> None:
    """Use the project builder for both the worker check and browser loop."""
    _CONTINUOUS_TOKEN_BUILDER_REGISTRY.update(
        {
            ContinuousTokenModelFamily.GEMMA4: GemmaBrowserTokenBuilder,
            ContinuousTokenModelFamily.GEMMA4_VL: GemmaBrowserVLTokenBuilder,
        }
    )

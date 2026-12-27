"""Judge answers with the pinned BrowseComp-Plus rubric and a local endpoint."""

import ast
import json
import re
import unicodedata
from logging import getLogger
from pathlib import Path
from time import perf_counter, sleep
from urllib.request import Request, urlopen

logger = getLogger(__name__)
VERDICT = re.compile(
    r"^[ \t]*(?:[-*][ \t]+)?\*{0,2}correct\*{0,2}[ \t]*:[ \t*]*(yes|no)\b",
    re.I | re.M,
)


def rubric_template(path: Path) -> str:
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(name, ast.Name) and name.id == "GRADER_TEMPLATE" for name in node.targets
        ):
            value = node.value
            if (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Attribute)
                and value.func.attr == "strip"
                and not value.args
                and not value.keywords
            ):
                return ast.literal_eval(value.func.value).strip()
            return ast.literal_eval(value)
    raise ValueError("the pinned BrowseComp-Plus grader template was not found")


def _normalize(text: str) -> str:
    simplified = re.sub(r"^\s*\\boxed\{(.*)\}\s*$", r"\1", text.strip(), flags=re.S)
    return " ".join(unicodedata.normalize("NFKC", simplified).casefold().split())


def judge_answer(
    endpoint: str,
    template: str,
    question: str,
    reference: str,
    candidate: str,
    *,
    request_timeout_s: float = 120,
) -> tuple[bool, float]:
    if not reference or not candidate:
        return False, 0.0
    if _normalize(reference) == _normalize(candidate):
        return True, 0.0
    prompt = template.format(question=question, response=candidate, correct_answer=reference)
    start = perf_counter()
    for max_tokens in (384, 768):
        payload = json.dumps(
            {
                "model": "Qwen3-32B-judge",
                "temperature": 0,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode()
        request = Request(endpoint, data=payload, headers={"Content-Type": "application/json"})
        completion = _judge_completion(request, request_timeout_s)
        choice = completion["choices"][0]
        content = choice["message"]["content"] or ""
        flags = VERDICT.findall(content)
        if flags:
            return flags[-1].lower() == "yes", perf_counter() - start
        logger.warning(
            "Judge response lacked a verdict: max_tokens=%s finish_reason=%s "
            "completion_tokens=%s content_chars=%s",
            max_tokens,
            choice.get("finish_reason"),
            (completion.get("usage") or {}).get("completion_tokens"),
            len(content),
        )
    raise ValueError("the local judge did not return a verdict in either response")


def _judge_completion(request: Request, timeout: float) -> dict:
    for attempt in range(3):
        try:
            with urlopen(request, timeout=timeout) as response:
                result = json.load(response)
            # Retry malformed transport responses without changing the rubric.
            content = result["choices"][0]["message"]["content"]
            if content is not None and not isinstance(content, str):
                raise TypeError("the judge completion content is not text")
            return result
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            if attempt == 2:
                raise
            sleep(2**attempt)
    raise RuntimeError("unreachable judge retry state")

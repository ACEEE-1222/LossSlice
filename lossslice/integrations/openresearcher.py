"""Bind veRL's native Gemma loop to OpenResearcher's stateful local browser."""

import json
import os
from importlib import import_module
from ipaddress import ip_address
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

import regex
from openai_harmony import Message, Role, TextContent
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import Gemma4ToolParser, ToolParser
from verl.tools.base_tool import BaseTool
from verl.tools.schemas import ToolResponse

from lossslice.integrations.gemma_browser_tokens import install_gemma_browser_token_builder

install_gemma_browser_token_builder()


@ToolParser.register("lossslice_gemma_browser")
class Gemma4BrowserParser(Gemma4ToolParser):
    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        self.tool_call_regex = regex.compile(
            r"<\|tool_call>call:(browser\.(?:search|open|find))\{(.*?)\}<tool_call\|>",
            regex.DOTALL,
        )


class OpenResearcherTool(BaseTool):
    sessions = WeakKeyDictionary()

    def __init__(self, config, tool_schema):
        super().__init__(config, tool_schema)
        self.endpoint = os.environ.get("OPENRESEARCHER_SEARCH", "http://127.0.0.1:31435")
        address = urlsplit(self.endpoint)
        if address.hostname is None or address.scheme != "http":
            raise ValueError("the frozen OpenResearcher service needs a private HTTP address")
        if address.hostname != "localhost" and not ip_address(address.hostname).is_private:
            raise ValueError("the frozen OpenResearcher service must use a private host")

    async def execute(self, instance_id, parameters, *, agent_data, **kwargs):
        session = self.sessions.get(agent_data)
        if session is None:
            tools = import_module(os.environ.get("OPENRESEARCHER_TOOLS_MODULE", "browser"))
            session = tools.BrowserTool(
                backend=tools.LocalServiceBrowserBackend(base_url=self.endpoint)
            )
            self.sessions[agent_data] = session
        message = Message.from_role_and_content(
            Role.ASSISTANT, TextContent(text=json.dumps(parameters, ensure_ascii=False))
        )
        message.recipient = self.name
        parts = []
        async for result in session.process(message):
            parts.extend(item.text for item in result.content if hasattr(item, "text"))
        return ToolResponse(text="\n".join(parts)), 0.0, {}


def final_text(tokenizer, ids, mask):
    if len(ids) != len(mask) or not mask or not mask[-1]:
        return ""
    start = max((i for i, keep in enumerate(mask) if not keep), default=-1) + 1
    text = tokenizer.decode(ids[start:], skip_special_tokens=False)
    if "<|tool_call>" in text:
        return ""
    parsed = tokenizer.parse_response(text)
    answer = parsed.get("content", "")
    return answer.strip() if isinstance(answer, str) else ""


class OpenResearcherLoop(ToolAgentLoop):
    async def run(self, sampling_params, **kwargs):
        out = await super().run(sampling_params, **kwargs)
        out.extra_fields["browser_final_answer"] = final_text(
            self.tokenizer, out.response_ids, out.response_mask
        )

        out.extra_fields["lossslice_rollout_time"] = {
            "generate_sequences": float(out.metrics.generate_sequences),
            "tool_calls": float(out.metrics.tool_calls),
        }
        return out

from dataclasses import dataclass

from agents import Agent, ModelSettings, WebSearchTool
from openai.types.responses.web_search_tool import Filters


@dataclass
class UserInfo:
    user_id: str
    email: str | None = None


from .prompt import system_prompt
from .tools import PRIORITY_DOMAIN, internal_search, pmc_search

tools = [
    internal_search,
    pmc_search,
    WebSearchTool(
        search_context_size="medium", filters=Filters(allowed_domains=PRIORITY_DOMAIN)
    ),
]

agent = Agent[UserInfo](
    name="Research Agent",
    instructions=system_prompt,
    tools=tools,
    model="openai/gpt-5",
    model_settings=ModelSettings(parallel_tool_calls=True, reasoning={"effort": "low"}),
)

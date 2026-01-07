import json
from dataclasses import dataclass
from typing import Any, AsyncGenerator

from agents import RunContextWrapper, Runner
from agents.extensions.memory.advanced_sqlite_session import AdvancedSQLiteSession
from langchain_classic.globals import set_debug, set_verbose
from openai.types.responses import (
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseTextDeltaEvent,
)

from ..source_processor.openalex import OpenAlexClient, fetch_pubmed_metadata
from .agents.agent import UserInfo, agent
from .llm.llm_factory import LLMFactory

set_verbose(False)
set_debug(False)

llm = LLMFactory.create()

OPENALEX_BASE = "https://api.openalex.org"
CONTACT_EMAIL = "munvicha1@gmail.com"

OPENALEX_CLIENT = OpenAlexClient(OPENALEX_BASE, CONTACT_EMAIL)


async def generate_response(
    query: str, session: AdvancedSQLiteSession, current_user
) -> AsyncGenerator[str, None]:

    user_context = UserInfo(
        user_id=current_user.id,
        email=current_user.email,
    )

    report = None
    try:
        report = Runner.run_streamed(
            starting_agent=agent, input=query, session=session, context=user_context
        )
        function_calls: dict[Any, dict[str, Any]] = {}
        current_active_call_id = None
        tool_contexts = []
        tool_file_paths = []
        tool_metadatas = []
        async for event in report.stream_events():
            if getattr(event, "name", None) == "tool_output":
                output = event.item.output or {}

                if output.get("context"):
                    tool_contexts.append(output["context"])

                if output.get("file_path"):
                    fp = output["file_path"]
                    if isinstance(fp, list):
                        tool_file_paths.extend(fp)

                if output.get("metadata"):
                    tool_metadatas.extend(output["metadata"])

                event.item.output = output.get("context", "")

            if event.type == "raw_response_event":
                if isinstance(event.data, ResponseTextDeltaEvent):
                    yield f"0:{json.dumps(event.data.delta)}\n"
                # Function call started
                if event.data.type == "response.output_item.added":
                    if getattr(event.data.item, "type", None) == "function_call":
                        function_name = getattr(event.data.item, "name", "unknown")
                        call_id = getattr(event.data.item, "call_id", "unknown")

                        function_calls[call_id] = {
                            "name": function_name,
                            "arguments": "",
                        }
                        current_active_call_id = call_id
                        print(
                            f"\n📞 Function call streaming started: {function_name}()"
                        )
                        print("📝 Arguments building...")

                # Real-time argument streaming
                elif isinstance(event.data, ResponseFunctionCallArgumentsDeltaEvent):
                    if (
                        current_active_call_id
                        and current_active_call_id in function_calls
                    ):
                        function_calls[current_active_call_id][
                            "arguments"
                        ] += event.data.delta
                        print(event.data.delta, end="", flush=True)
                # Function call completed
                elif event.data.type == "response.output_item.done":
                    if hasattr(event.data.item, "call_id"):
                        call_id = getattr(event.data.item, "call_id", "unknown")
                        if call_id in function_calls:
                            function_info = function_calls[call_id]
                            print(
                                f"\n✅ Function call streaming completed: {function_info['name']}"
                            )
                            if current_active_call_id == call_id:
                                current_active_call_id = None

                elif event.data.type == "response.completed":
                    final_output = event.data.response.output_text
        print("\n=== Tool Contexts ===")
        print(tool_file_paths)
        if tool_file_paths:
            if isinstance(tool_file_paths, list):
                for path in tool_file_paths:
                    yield f"1:{json.dumps(path)}\n"
                    print(path)
            else:
                yield f"1:{json.dumps(tool_file_paths)}\n"
                print(tool_file_paths)
            print("=" * 100)

        reference_external_tool = []

        if final_output:
            punmed_reference_external_tool = await fetch_pubmed_metadata(
                final_output, openalex_client=OPENALEX_CLIENT
            )
            reference_external_tool.extend(punmed_reference_external_tool)
            if tool_metadatas:
                for metadata in tool_metadatas:
                    title = metadata.get("title", None)
                    if title and title in final_output:
                        reference_external_tool.append(metadata)

            if reference_external_tool:
                yield f"2:{json.dumps(reference_external_tool)}\n"

    except Exception as e:
        error_message = f"Error generating response: {str(e)}"
        print(error_message)
        yield "3:{text}\n".format(text=error_message)
    finally:
        session.close()

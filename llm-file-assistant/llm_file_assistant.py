"""LLM-powered file assistant for resume processing.

This module exposes a resume-focused assistant that uses OpenAI function
calling to invoke file system tools. It registers all available tool schemas,
allows the model to select the appropriate action, executes the chosen tool,
and returns the final natural language response.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Callable, Dict, List, Optional

try:
    import openai
except ImportError:  # pragma: no cover
    openai = None

from fs_tools import list_files, read_file, search_in_file, write_file

logger = logging.getLogger(__name__)


TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "read_file",
        "description": "Read the contents of a resume file and return extracted text.",
        "parameters": {
            "type": "object",
            "properties": {
                "filepath": {
                    "type": "string",
                    "description": "The path to the resume file to read.",
                }
            },
            "required": ["filepath"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_files",
        "description": "List files in a directory, optionally filtering by extension.",
        "parameters": {
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Directory to search for resume files.",
                },
                "extension": {
                    "type": "string",
                    "description": "Optional file extension filter, such as .pdf or .docx.",
                },
            },
            "required": ["directory"],
            "additionalProperties": False,
        },
    },
    {
        "name": "write_file",
        "description": "Write text content to a file, creating parent directories as needed.",
        "parameters": {
            "type": "object",
            "properties": {
                "filepath": {
                    "type": "string",
                    "description": "Destination path for the file.",
                },
                "content": {
                    "type": "string",
                    "description": "Text content to write to the file.",
                },
            },
            "required": ["filepath", "content"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_in_file",
        "description": "Search for a keyword inside a document and return every match with context.",
        "parameters": {
            "type": "object",
            "properties": {
                "filepath": {
                    "type": "string",
                    "description": "Path to the file to search.",
                },
                "keyword": {
                    "type": "string",
                    "description": "Keyword or phrase to search for within the document.",
                },
            },
            "required": ["filepath", "keyword"],
            "additionalProperties": False,
        },
    },
]

TOOL_MAP: Dict[str, Callable[..., dict[str, Any]]] = {
    "read_file": read_file,
    "list_files": list_files,
    "write_file": write_file,
    "search_in_file": search_in_file,
}


class AssistantError(Exception):
    """Generic assistant error."""


class OpenAIUnavailableError(AssistantError):
    """Raised when the OpenAI library is unavailable."""


class OpenAIApiKeyError(AssistantError):
    """Raised when no OpenAI API key is configured."""


class ResumeFileAssistant:
    """Assistant that routes user requests to file tools via OpenAI function calling."""

    def __init__(self, model: str = "gpt-4-0613") -> None:
        self.model = model
        self.system_prompt = self._build_system_prompt()
        self.tools = TOOL_DEFINITIONS

    def _build_system_prompt(self) -> str:
        """Return the system prompt that encourages correct tool usage."""

        return (
            "You are a Resume File Assistant. Use the registered tools to access and analyze resume files. "
            "Do not hallucinate file content or invent resume details. If the user asks for file content, search results, or summaries, "
            "call the appropriate tool instead of answering from memory. "
            "When a tool returns an error, explain the problem clearly and do not pretend the operation succeeded. "
            "For summary requests, prioritize reading the resume with read_file and saving the summary with write_file when requested. "
            "Keep responses concise and relevant."
        )

    def _get_api_key(self) -> str:
        """Retrieve the OpenAI API key from environment variables."""

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise OpenAIApiKeyError(
                "Missing OpenAI API key. Set the OPENAI_API_KEY environment variable."
            )
        return api_key

    def _get_openai_client(self) -> Any:
        """Create an OpenAI client compatible with installed library versions."""

        if openai is None:
            raise OpenAIUnavailableError(
                "OpenAI library is unavailable. Install the openai package to use the assistant."
            )

        api_key = self._get_api_key()
        if hasattr(openai, "OpenAI"):
            return openai.OpenAI(api_key=api_key)

        openai.api_key = api_key
        return openai

    def _extract_message(self, choice: Any) -> dict[str, Any]:
        """Extract a message dictionary from an OpenAI completion choice."""

        if isinstance(choice, dict):
            message = choice.get("message") or {}
        else:
            message = getattr(choice, "message", {}) or {}
            if not isinstance(message, dict):
                message = message.to_dict()
        return message

    def _create_chat_completion(
        self, messages: List[Dict[str, Any]], functions: List[Dict[str, Any]]
    ) -> Any:
        """Call the OpenAI chat completion API with function calling enabled."""

        client = self._get_openai_client()
        request_kwargs = {
            "model": self.model,
            "messages": messages,
            "functions": functions,
            "function_call": "auto",
        }

        if hasattr(client, "chat") and hasattr(client.chat, "completions"):
            return client.chat.completions.create(**request_kwargs)

        if hasattr(client, "ChatCompletion"):
            return client.ChatCompletion.create(**request_kwargs)
        return client.ChatCompletion.create(**request_kwargs)

    def _parse_function_call(self, message: dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Parse a tool function call from a model message."""

        function_call = message.get("function_call")
        if not function_call:
            return None

        arguments = function_call.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}

        return {
            "name": function_call.get("name", ""),
            "arguments": arguments or {},
        }

    def _execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute the selected tool and return its result."""

        if tool_name not in TOOL_MAP:
            return {
                "success": False,
                "error": f"Unknown tool: {tool_name}",
            }

        try:
            return TOOL_MAP[tool_name](**arguments)
        except TypeError as exc:
            logger.exception("Tool invocation failed due to invalid arguments.")
            return {
                "success": False,
                "error": f"Invalid arguments for {tool_name}: {exc}",
            }
        except Exception as exc:  # pragma: no cover
            logger.exception("Unexpected tool error.")
            return {
                "success": False,
                "error": f"Tool execution failed: {exc}",
            }

    def _get_response_content(self, response: Any) -> str:
        """Extract the assistant's text from the model response."""

        choice = response.choices[0]
        message = self._extract_message(choice)
        return message.get("content", "") or ""

    def ask(self, user_input: str, max_rounds: int = 3) -> dict[str, Any]:
        """Process user input, invoke tools as requested, and return the final assistant reply."""

        if not isinstance(user_input, str) or not user_input.strip():
            return {
                "success": False,
                "error": "User input must be a non-empty string.",
            }

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_input},
        ]

        for round_index in range(max_rounds):
            try:
                response = self._create_chat_completion(messages, self.tools)
            except OpenAIUnavailableError as exc:
                return {"success": False, "error": str(exc)}
            except OpenAIApiKeyError as exc:
                return {"success": False, "error": str(exc)}
            except Exception as exc:  # pragma: no cover
                logger.exception("OpenAI request failed.")
                return {"success": False, "error": f"OpenAI API error: {exc}"}

            choice = response.choices[0]
            message = self._extract_message(choice)
            function_call = self._parse_function_call(message)

            if function_call is None:
                return {
                    "success": True,
                    "message": message.get("content", ""),
                    "tool_used": None,
                }

            tool_name = function_call["name"]
            arguments = function_call["arguments"]
            tool_result = self._execute_tool(tool_name, arguments)

            messages.append(
                {
                    "role": "function",
                    "name": tool_name,
                    "content": json.dumps(tool_result),
                }
            )

            if not tool_result.get("success"):
                if round_index == max_rounds - 1:
                    return {
                        "success": False,
                        "error": tool_result.get("error", "Tool execution failed."),
                        "tool": tool_name,
                    }
                continue

        final_response = self._get_response_content(response)
        return {
            "success": True,
            "message": final_response,
            "tool_used": function_call["name"],
        }


def main() -> None:
    """Run a simple CLI loop for the resume assistant."""

    assistant = ResumeFileAssistant()
    print("Resume File Assistant is ready. Enter a question or type 'exit'.")
    while True:
        try:
            user_input = input("> ").strip()
        except EOFError:
            print()
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        result = assistant.ask(user_input)
        if not result["success"]:
            print(f"Error: {result['error']}")
            continue

        print(result["message"])


if __name__ == "__main__":
    main()

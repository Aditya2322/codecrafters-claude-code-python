import argparse
import json
import os
import subprocess

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
MODEL = os.getenv("OPENROUTER_MODEL", "anthropic/claude-haiku-4.5")
# PROGRAM_DIR = os.path.dirname(os.path.abspath(__file__))
SYSTEM_PROMPT = """You are a coding agent running in a project directory.

Use the Bash tool for any task that involves inspecting files, listing directories,
editing files, deleting files, or running commands.
Do not guess about the filesystem. If the task depends on files, use Bash first.
After using tools, answer briefly with the result you completed.
"""


def run_bash(command: str) -> str:
    completed = subprocess.run(
        command,
        shell=True,
        capture_output=True,
        text=True,
    )

    stdout = completed.stdout.strip()
    stderr = completed.stderr.strip()

    parts = [f"Exit code: {completed.returncode}"]
    if stdout:
        parts.append(f"stdout:\n{stdout}")
    if stderr:
        parts.append(f"stderr:\n{stderr}")
    if not stdout and not stderr:
        parts.append("stdout:\n")

    return "\n\n".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": args.p},
    ]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "Bash",
                "description": "Execute a shell command",
                "parameters": {
                    "type": "object",
                    "required": ["command"],
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The command to execute",
                        }
                    },
                },
            },
        }
    ]

    used_a_tool = False

    for _ in range(10):
        chat = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="required" if not used_a_tool else "auto",
        )

        if not chat.choices:
            raise RuntimeError("no choices in response")

        message = chat.choices[0].message

        assistant_message = {
            "role": "assistant",
            "content": message.content,
        }

        if message.tool_calls:
            assistant_message["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in message.tool_calls
            ]

        messages.append(assistant_message)

        tool_calls = message.tool_calls or []

        if not tool_calls:
            print(message.content or "", end="")
            break

        for tool_call in tool_calls:
            used_a_tool = True
            function_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments or "{}")

            if function_name == "Bash":
                command = arguments.get("command")
                if not isinstance(command, str) or not command.strip():
                    result = "Error: Missing required string argument 'command'."
                else:
                    result = run_bash(command)
            else:
                result = f"Unknown tool: {function_name}"

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )
    else:
        raise RuntimeError("agent loop exceeded the maximum number of iterations")


if __name__ == "__main__":
    main()

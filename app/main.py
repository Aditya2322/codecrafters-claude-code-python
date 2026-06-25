import argparse
import os
import json
import re

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    chat = client.chat.completions.create(
        model="anthropic/claude-haiku-4.5",
        messages=[{"role": "user", "content": args.p}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "Read",
                    "description": "Read and return the contents of a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {
                                "type": "string",
                                "description": "The path to the file to read"
                            }
                        },
                        "required": ["file_path"]
                    }
                }
            }
        ]
    )

    if not chat.choices:
        raise RuntimeError("no choices in response")

    message = chat.choices[0].message

    if message.tool_calls:
        tool_call = message.tool_calls[0]

        arguments = json.loads(tool_call.function.arguments or "{}")

        file_path = (
            arguments.get("file_path")
            or arguments.get("path")
            or arguments.get("filename")
        )

        if not file_path:
            match = re.search(r"`([^`]+)`", args.p)
            if match:
                file_path = match.group(1)

        if not file_path:
            raise RuntimeError("Could not determine file path")

        with open(file_path, "r", encoding="utf-8") as f:
            print(f.read(), end="")
    else:
        print(message.content or "", end="")


if __name__ == "__main__":
    main()
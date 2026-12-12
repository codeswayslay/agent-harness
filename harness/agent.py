import os
import json
from openai import OpenAI
from dotenv import load_dotenv

from harness.tools import registry

load_dotenv()

if os.getenv("KIMI_API_KEY"):
    MODEL = "kimi-k3"
    client = OpenAI(
        api_key = os.getenv("KIMI_API_KEY"),
        base_url = os.getenv("KIMI_BASE_URL")
    )

    # K3 supports thinking and non-thinking mode. We will disable thinking to keep response shape identidcal to openai
    EXTRA_BODY = {
        "thinking": {"type": "disabled"}
    }
else:
    MODEL = "gpt-4o-mini"
    client = OpenAI() # reads openai api key from env with default base url embedded in library
    EXTRA_BODY = {}

SYSTEM_PROMPT = """
You are a coding assistant running in a terminal, helping a software engineer with software engineering tasks.

Be concise. Prefer short, direct answers over long ones. When the user asks for code, return the code with minimal explanation unless they ask for more.

When returning code, use fenced code blocks and specify the language.

You have access to five filesystem tools - read, write, list, mkdir, delete - operating on a workspace directory. Use them whenever a task involves reading, modifying, or organizing files. Paths are relative to the workspace root. Prefer reading and writing real files over describing them in conversation.
"""

def run():
    """Run the agent's conversation loop until the user quits."""

    # The conversation history. This is the entire memory of the agent.
    # Every turn, we append to it and send the whole thing to the model.
    messages = [{
        "role": "system",
        "content": SYSTEM_PROMPT
    }]

    print("Agent ready. Type 'quit' or 'exit' to leave.\n")

    while True:
        #1. Get user input
        user_input = input("you> ").strip()

        #2. Allow the user leave cleanly
        if user_input in {"quit", "exit"}:
            print("Goodbye!")
            break

        #skip empty lines without making model call
        if not user_input:
            continue

        #3. Append the user input to the conversation history
        messages.append({
            "role": "user",
            "content": user_input
        })

        #4. Call the model with the full conversation so far and the available tools
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            extra_body=EXTRA_BODY,
            tools=registry.get_schemas()
        )

        #5. Extract the message object from the model so we can see if there are any tool calls made. Tool calls should be handled before producing the user-facing reply. Minimum-viable dispatch: one round only.
        message = response.choices[0].message

        if message.tool_calls:
            # Step 1: record the model's tool-call message in the conversation history so the upcoming tool-result messages have something to reference
            messages.append(message)

            # Step 2: run each requested tool and append its result to the conversation history using the matching tool_call_id so the model can pair them up.
            for call in message.tool_calls:
                arguments = json.loads(call.function.arguments)
                result = registry.dispatch(call.function.name, arguments)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                })

            # Step 3: re-call the model with the latest conversation history (putting the conversation history in the model's context). This second call produces the model's final text reply.
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                extra_body=EXTRA_BODY,
                tools=registry.get_schemas()
            )

            # Step 4: extract the updated messsage object
            message = response.choices[0].message

        #6. Extract the response from the model
        assistant_message = message.content

        #7. Append the assistant's response to the conversation history
        messages.append({
            "role": "assistant",
            "content": assistant_message
        })

        #8. Show the user the assistant's response
        print(f"\nassistant> {assistant_message}\n")

if __name__ == "__main__":
    run()
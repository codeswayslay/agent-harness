import os
import json
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path

from harness.tools import registry
from harness.memory import load_agents_md
from harness.config import MODEL, STEP_BUDGET

load_dotenv()

if os.getenv("KIMI_API_KEY"):
    client = OpenAI(
        api_key = os.getenv("KIMI_API_KEY"),
        base_url = os.getenv("KIMI_BASE_URL")
    )

    # K3 supports thinking and non-thinking mode. We will disable thinking to keep response shape identidcal to openai
    EXTRA_BODY = {
        "thinking": {"type": "disabled"}
    }
else:
    client = OpenAI() # reads openai api key from env with default base url embedded in library
    EXTRA_BODY = {}

# The synthetic system message injected when the step budget is exceeded. It tells the model why it's being asked to stop and what shape its response should take.
BUDGET_HIT_MESSAGE = f"""\
You've reached the step budget for this turn ({STEP_BUDGET} tool calls). Do not make any more tool calls. Instead, respond directly to the user with:

1. What you accomplished in this turn.
2. What remains to be done.
3. What the user should ask next to continue the work.

Your response will be the final message for this turn. The user will reply to it and you can continue from there.
"""

SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "system.txt").read_text()

def run():
    """Run the agent's conversation loop until the user quits."""

    # Load AGENTS.md and assemble the initial message list. The first message is the harness's prompt; the second is the project's accumulated memory.
    agents_md = load_agents_md()

    # The conversation history. This is the entire memory of the agent.
    # Every turn, we append to it and send the whole thing to the model.
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "system",
            "content": agents_md
        }
    ]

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

        # Full react dispatch loop - replaces the single-round dispatch
        step_count = 0

        while True:
            #4. Call the model with the full conversation so far and the available tools
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                extra_body=EXTRA_BODY,
                tools=registry.get_schemas()
            )

            #5. Extract the message object from the model so we can see if there are any tool calls made. Tool calls should be handled before producing the user-facing reply. Minimum-viable dispatch: one round only.
            message = response.choices[0].message

            #6. If no tool calls are made, break out of the react dispatch loop
            if not message.tool_calls:
                break

            #7. If tool calls were made but step count has reached the budget limit, then respond with the budget hit message and break out of react dispatch loop
            if step_count >= STEP_BUDGET:
                messages.append({
                    "role": "system",
                    "content": BUDGET_HIT_MESSAGE
                })

                response = client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    extra_body=EXTRA_BODY,
                    tools=registry.get_schemas(),
                    tool_choice="none"
                )

                message = response.choices[0].message

                break

            #8. If tool calls were made and step count is still within budget, record the model's tool-call message in the conversation history so the upcoming tool-result messages have something to reference
            messages.append(message)

            #9. Run each requested tool and append its result to the conversation history using the matching tool_call_id so the model can pair them up.
            for call in message.tool_calls:
                arguments = json.loads(call.function.arguments)
                result = registry.dispatch(call.function.name, arguments)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                })

            step_count += 1
        
        # After the dispatch loop: 'message.content' should have real text. if it doesn't, something unexpected happened (rare API edge case or a bug in the loop termination logic). Raise loudly rather than silently substituting a placeholder - silent fallbacks hide real problems and are exactly why we are removing the none-content workaround '(no text response - used tools only)'
        if not message.content:
            raise RuntimeError(
                "Loop terminated but message.content is empty. "
                "This shouldn't happen - check the API response and the termination logic."
            )
        
        assistant_message = message.content

        #10. Append the assistant's response to the conversation history
        messages.append({
            "role": "assistant",
            "content": assistant_message
        })

        #11. Show the user the assistant's response
        print(f"\nassistant> {assistant_message}\n")

if __name__ == "__main__":
    run()
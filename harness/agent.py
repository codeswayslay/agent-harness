import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

MODEL = "gpt-4o-mini"

client = OpenAI()

def run():
    """Run the agent's conversation loop until the user quits."""

    # The conversation history. This is the entire memory of the agent.
    # Every turn, we append to it and send the whole thing to the model.
    messages = []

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

        #4. Call the model with the full conversation
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages
        )

        #5. Extract the response from the model
        assistant_message = response.choices[0].message.content

        #6. Append the assistant's response to the conversation history
        messages.append({
            "role": "assistant",
            "content": assistant_message
        })

        #7. Show the user the assistant's response
        print(f"assistant> {assistant_message}\n")

if __name__ == "__main__":
    run()
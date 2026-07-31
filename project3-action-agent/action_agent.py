import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from ticket_functions import get_ticket_status

load_dotenv()

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
)

# Describe our function to the AI, so it knows it exists and how to use it
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_ticket_status",
            "description": "Get the current status, module, priority, and summary of a support ticket by its ID number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "type": "string",
                        "description": "The ticket ID number, e.g. '4521'"
                    }
                },
                "required": ["ticket_id"]
            }
        }
    }
]

# Map function names (as strings) to the actual Python functions
available_functions = {
    "get_ticket_status": get_ticket_status
}

def ask_agent(user_question):
    messages = [
        {
            "role": "system",
            "content": "You are a support ticket assistant. You have access to ONLY ONE tool: get_ticket_status. Never attempt to use any other tool, search the web, or invent tools that were not explicitly provided to you. If a question is unrelated to ticket lookups, answer directly from your own knowledge without calling any tool."
        },
        {"role": "user", "content": user_question}
    ]

# Step 1: Send the question + tool definitions to the model
    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            tools=tools,
        )
        response_message = response.choices[0].message
    except Exception:
        # Fallback: the tool call itself failed to format correctly.
        # Ask the model to respond helpfully anyway, without using tools this time.
        fallback_messages = messages + [
            {"role": "user", "content": "(System note: the ticket lookup tool failed unexpectedly for this request. Politely tell the user you couldn't retrieve that ticket's details and suggest they double-check the ticket ID.)"}
        ]
        fallback_response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=fallback_messages,
        )
        return fallback_response.choices[0].message.content

    # Step 2: Check if the model wants to call a tool
    if response_message.tool_calls:
        messages.append(response_message)  # add the model's tool request to the conversation

        for tool_call in response_message.tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)

            print(f"  [Agent is calling: {function_name}({function_args})]")

            # Step 3: Actually run the real Python function
            function_to_call = available_functions[function_name]
            function_result = function_to_call(**function_args)

            # Step 4: Add the result back into the conversation
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": function_name,
                "content": json.dumps(function_result)
            })

        # Step 5: Send everything back to the model to get a final natural-language answer
        second_response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
        )
        return second_response.choices[0].message.content
    else:
        # Model didn't need to call a tool, just answered directly
        return response_message.content

# Interactive loop
if __name__ == "__main__":
    print("Ticket Support Agent (type 'quit' to exit)")
    while True:
        question = input("\nYour question: ")
        if question.lower() == "quit":
            break
        answer = ask_agent(question)
        print(f"\nAgent: {answer}")
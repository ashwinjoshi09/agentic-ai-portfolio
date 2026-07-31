import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from tickets import tickets

load_dotenv()

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
)
def classify_ticket(ticket_text):
    prompt = f"""Classify this Oracle EBS support ticket. Return ONLY valid JSON, no other text, no markdown formatting, no backticks.

Ticket: "{ticket_text}"

Return JSON with these exact fields:
- category (string: "bug", "access_request", "urgent_issue", or "question")
- module (string: e.g. "GL", "AP", "AR", "Inventory", "HR", "Other")
- priority (string: "low", "medium", "high", "critical")
- summary (string: one sentence summary)
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content

# Process all tickets
for i, ticket in enumerate(tickets):
    print(f"\n--- Ticket {i+1} ---")
    print(f"Original: {ticket}")
    result = classify_ticket(ticket)
    print(f"Classification: {result}")
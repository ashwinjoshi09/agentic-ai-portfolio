import json

def get_ticket_status(ticket_id):
    """Look up a ticket by ID and return its details."""
    with open("tickets_db.json", "r") as f:
        tickets = json.load(f)

    ticket_id = str(ticket_id)  # ensure consistent lookup, in case a number is passed

    if ticket_id in tickets:
        return tickets[ticket_id]
    else:
        return {"error": f"Ticket {ticket_id} not found"}
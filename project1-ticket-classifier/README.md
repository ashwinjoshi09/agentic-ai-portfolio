# Oracle EBS Ticket Classifier

## Business Problem
Enterprise support teams handling Oracle EBS tickets spend significant time manually triaging incoming issues — determining category, module, priority, and ownership. This project automates that first triage step using an LLM.

## What It Does
Takes raw support ticket text and returns structured classification:
- **category**: bug, access_request, urgent_issue, or question
- **module**: GL, AP, AR, Inventory, HR, or Other
- **priority**: low, medium, high, or critical
- **confidence_score**: model's confidence in the classification
- **summary**: one-line summary of the issue

## Tech Stack
- Python 3.10
- Groq API (Llama 3.3 70B) for classification
- python-dotenv for secure API key management

## How to Run
1. Clone this repo
2. Create a virtual environment: `python -m venv venv`
3. Activate it: `venv\Scripts\activate` (Windows)
4. Install dependencies: `pip install openai python-dotenv`
5. Create a `.env` file with your own key: `GROQ_API_KEY=your_key_here`
6. Run: `python ticket_classifier.py`
7. Results are saved to `classified_tickets.json`

## Sample Output
```json
{
  "ticket_id": 1,
  "original_text": "User cannot generate AP invoice, getting error APP-FND-01564 in Oracle EBS 12.2",
  "category": "bug",
  "module": "AP",
  "priority": "high",
  "confidence_score": 0.9,
  "summary": "User encounters error APP-FND-01564 when attempting to generate an AP invoice."
}
```

## Author
Built by Ashwin Joshi as part of a career transition from Oracle EBS Administration to Agentic AI Engineering — drawing on 13 years of enterprise IT experience to build practical AI tooling for real support workflows.
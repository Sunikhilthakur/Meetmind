"""
action_extractor.py — Extract structured action items from meeting transcripts.

Uses GROQ API with a structured prompt to extract:
  - Action items (owner + task)
  - Decisions made
  - Deadlines mentioned
"""

import os
import json


def extract_action_items(text: str, api_key: str = None) -> dict:
    """
    Extract action items, decisions, and deadlines from a transcript.

    Args:
        text: Raw meeting transcript.
        api_key: GROQ API key. Falls back to GROQ_API_KEY env var.

    Returns:
        Dictionary with keys: 'action_items', 'decisions', 'deadlines'
        Each is a list of dicts.
    """
    try:
        from groq import Groq

        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            return _empty_result("[Error] No GROQ API key provided.")

        client = Groq(api_key=key)

        system_prompt = (
            "You are an assistant that extracts structured information from meeting transcripts.\n"
            "Return ONLY valid JSON with no additional text, using this exact schema:\n"
            "{\n"
            '  "action_items": [\n'
            '    {"owner": "Person Name", "task": "Description of task", "due_date": "Date or null"}\n'
            "  ],\n"
            '  "decisions": [\n'
            '    {"decision": "Description of decision made"}\n'
            "  ],\n"
            '  "deadlines": [\n'
            '    {"item": "What is due", "date": "When it is due", "owner": "Responsible person"}\n'
            "  ]\n"
            "}\n"
            "If no items are found for a category, return an empty list for that key."
        )

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Extract action items, decisions, and deadlines from this transcript:\n\n{text}"}
            ],
            temperature=0.1,
            max_tokens=1500
        )

        raw = response.choices[0].message.content.strip()

        # Try to parse JSON — handle cases where model wraps in markdown code blocks
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        parsed = json.loads(raw)

        return {
            "action_items": parsed.get("action_items", []),
            "decisions": parsed.get("decisions", []),
            "deadlines": parsed.get("deadlines", [])
        }

    except json.JSONDecodeError:
        return _empty_result("[Error] Failed to parse AI response as JSON.")
    except Exception as e:
        return _empty_result(f"[Error] {str(e)}")


def _empty_result(error_msg: str = "") -> dict:
    """Return empty structure with optional error message."""
    return {
        "action_items": [],
        "decisions": [],
        "deadlines": [],
        "error": error_msg
    }

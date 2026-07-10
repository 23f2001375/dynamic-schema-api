from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any
import json
import ollama
from dateutil import parser


app = FastAPI(title="Dynamic Schema Structured Extraction API")


class ExtractRequest(BaseModel):
    text: str
    schema: Dict[str, str]


SUPPORTED_TYPES = {
    "string",
    "integer",
    "float",
    "boolean",
    "date"
}


def convert_value(value, dtype):
    if value is None:
        return None

    try:

        if dtype == "string":
            return str(value)

        elif dtype == "integer":
            return int(value)

        elif dtype == "float":
            return float(value)

        elif dtype == "boolean":
            if isinstance(value, bool):
                return value

            value = str(value).strip().lower()

            if value in ["true", "yes", "1"]:
                return True

            if value in ["false", "no", "0"]:
                return False

            return None

        elif dtype == "date":
            return parser.parse(str(value)).date().isoformat()

    except Exception:
        return None

    return None


@app.post("/dynamic-extract")
def dynamic_extract(req: ExtractRequest):

    for field, dtype in req.schema.items():
        if dtype not in SUPPORTED_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported type '{dtype}' for field '{field}'"
            )

    schema_json = json.dumps(req.schema, indent=2)

    prompt = f"""
You are an information extraction engine.

Extract ONLY the fields defined in this schema.

Rules:

1. Return ONLY JSON.
2. Do not include explanations.
3. Do not add extra keys.
4. If a value is missing, return null.
5. Follow the requested field names exactly.

Schema:

{schema_json}

Text:

{req.text}
"""

    try:

        response = ollama.chat(
            model="gemma3:4b",
            format="json",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        content = response["message"]["content"]

        

        start = content.find("{")
        end = content.rfind("}")

        if start == -1 or end == -1:
            raise Exception("No JSON returned.")

        data = json.loads(content[start:end + 1])

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"LLM parsing failed: {str(e)}"
        )

    validated = {}

    for field, dtype in req.schema.items():

        value = data.get(field)

        validated[field] = convert_value(value, dtype)

    extra = set(data.keys()) - set(req.schema.keys())

    if extra:
        raise HTTPException(
            status_code=400,
            detail=f"Extra keys returned: {list(extra)}"
        )

    return validated
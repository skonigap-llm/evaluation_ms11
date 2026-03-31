from __future__ import annotations
import base64
import os
from pathlib import Path

class ImageUnderstandingError(Exception):
    pass

def _encode_image(path: str | Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def describe_image_openai(image_path: str | Path, prompt: str | None = None, model: str = "gpt-4o-mini") -> str:
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ImageUnderstandingError("OPENAI_API_KEY is missing.")

    client = OpenAI(api_key=api_key)
    instruction = prompt or (
        "Describe this image for retrieval. Identify tables, fields, relationships, diagram meaning, "
        "titles, labels, metrics, and any SQL/schema/governance information."
    )

    encoded = _encode_image(image_path)
    ext = Path(image_path).suffix.lower().replace(".", "") or "png"
    mime = "jpeg" if ext in ("jpg", "jpeg") else "png"

    response = client.responses.create(
        model=model,
        input=[{
            "role": "user",
            "content": [
                {"type": "input_text", "text": instruction},
                {"type": "input_image", "image_url": f"data:image/{mime};base64,{encoded}"}
            ]
        }]
    )
    return response.output_text.strip()

def describe_image_stub(image_path: str | Path) -> str:
    name = Path(image_path).name.lower()
    if "schema" in name:
        return "Image likely shows a schema diagram with tables and relationships."
    if "governance" in name:
        return "Image likely shows governance rules and SQL safety constraints."
    return f"Image file {Path(image_path).name} with unknown content."

def describe_image(image_path: str | Path, backend: str = "openai", model: str = "gpt-4o-mini") -> str:
    if backend == "openai":
        return describe_image_openai(image_path=image_path, model=model)
    return describe_image_stub(image_path)

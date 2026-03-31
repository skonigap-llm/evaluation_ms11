from typing import Any, Dict, List


def retrieve_context(retriever, query: str) -> List[Dict[str, Any]]:
    return retriever.retrieve(query)


def validate_json_output(tool_validate_model_json, raw_text: str):
    return tool_validate_model_json(raw_text)


def validate_sql_output(tool_validate_sql, sql: str, max_rows: int = 500):
    return tool_validate_sql(sql, max_rows=max_rows)


def parse_document(doc_loader, path: str):
    return doc_loader.load(path)


def analyze_image(image_processor, image_path: str):
    return image_processor.describe(image_path)
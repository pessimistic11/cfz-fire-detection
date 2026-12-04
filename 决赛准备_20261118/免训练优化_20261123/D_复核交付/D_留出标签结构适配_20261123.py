"""Adapt the merged manifest's top-level images key without editing frozen review code."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

script = Path(__file__).with_name("D_独立配对复核_20261123.py")
spec = spec_from_file_location("frozen_review", script)
review = module_from_spec(spec)
spec.loader.exec_module(review)
original_read = review.read


def read_with_schema_alias(path):
    document = original_read(path)
    if path == review.MERGED:
        if "records" in document or not isinstance(document.get("images"), list):
            raise ValueError("Unexpected merged label manifest schema")
        document["records"] = document["images"]
    return document


if __name__ == "__main__":
    review.read = read_with_schema_alias
    review.evaluate()

"""Shared worker batching and primitive Spark output types for distributed prediction."""

from collections.abc import Callable, Iterator
from typing import Any

import pandas as pd


def score_chunks(
    frame: pd.DataFrame, score: Callable[[pd.DataFrame], pd.DataFrame], rows: int
) -> Iterator[tuple[int, pd.DataFrame]]:
    """Stream bounded results with their positional offsets for separate key transport."""
    for start in range(0, len(frame), rows):
        chunk = frame.iloc[start : start + rows]
        output = score(chunk)
        if not output.index.equals(chunk.index):
            raise ValueError("Spark prediction chunk changed row identity or order.")
        yield start, output


def spark_output_type(types: Any, dtype: str, *, allow_32bit: bool = False) -> Any:
    """Map exact scalar output types, including 32-bit extensions for pyfunc signatures."""
    mapping = {
        "bool": types.BooleanType,
        "float64": types.DoubleType,
        "int64": types.LongType,
        "string": types.StringType,
    }
    if allow_32bit:
        mapping.update(int32=types.IntegerType, float32=types.FloatType)
    try:
        return mapping[dtype]()
    except KeyError as error:
        if allow_32bit:
            raise ValueError(f"Unsupported Spark pyfunc output dtype: {dtype}.") from error
        raise ValueError(f"Unsupported Spark prediction dtype {dtype!r}.") from error

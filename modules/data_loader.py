"""
Data loading module.

Provides a universal loader that auto-detects file type and parses CSV, TSV,
XLSX, XLS, and JSON into a pandas DataFrame using robust strategies. No
schema or column assumptions are made.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

from config import logger

# Type alias for accepted inputs: a path, bytes, or a file-like object.
LoadableSource = Union[str, Path, bytes, io.BytesIO, Any]


class DataLoadError(Exception):
    """Raised when a dataset cannot be loaded or parsed."""


class DataLoader:
    """Universal dataset loader with automatic format detection."""

    SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".xlsx", ".xls", ".json", ".jsonl"}

    def __init__(self) -> None:
        self._logger = logger

    def load(
        self,
        source: LoadableSource,
        filename: Optional[str] = None,
    ) -> pd.DataFrame:
        """Load a dataset from a path, bytes, or file-like object.

        Args:
            source: The data source. May be a filesystem path, raw bytes, or a
                file-like object (e.g. a Streamlit ``UploadedFile``).
            filename: Optional original filename used to infer the extension
                when ``source`` is not a path.

        Returns:
            A parsed pandas DataFrame.

        Raises:
            DataLoadError: If the format is unsupported or parsing fails.
        """
        ext = self._resolve_extension(source, filename)
        self._logger.info("Loading dataset with detected extension: %s", ext)

        try:
            raw_bytes = self._read_bytes(source)
            if ext == ".csv":
                return self._load_delimited(raw_bytes, default_sep=",")
            if ext == ".tsv":
                return self._load_delimited(raw_bytes, default_sep="\t")
            if ext in {".xlsx", ".xls"}:
                return self._load_excel(raw_bytes, ext)
            if ext in {".json", ".jsonl"}:
                return self._load_json(raw_bytes)
        except DataLoadError:
            raise
        except Exception as exc:  # noqa: BLE001 - convert to domain error.
            raise DataLoadError(f"Failed to load {ext} file: {exc}") from exc

        raise DataLoadError(
            f"Unsupported file extension '{ext}'. "
            f"Supported: {sorted(self.SUPPORTED_EXTENSIONS)}"
        )

    def _resolve_extension(
        self, source: LoadableSource, filename: Optional[str]
    ) -> str:
        """Determine the file extension from available metadata."""
        name: Optional[str] = filename
        if name is None:
            if isinstance(source, (str, Path)):
                name = str(source)
            else:
                name = getattr(source, "name", None)

        if not name:
            raise DataLoadError(
                "Cannot determine file type: no filename or path provided."
            )

        ext = Path(name).suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise DataLoadError(
                f"Unsupported file extension '{ext}'. "
                f"Supported: {sorted(self.SUPPORTED_EXTENSIONS)}"
            )
        return ext

    @staticmethod
    def _read_bytes(source: LoadableSource) -> bytes:
        """Read raw bytes from any supported source type."""
        if isinstance(source, bytes):
            return source
        if isinstance(source, (str, Path)):
            with open(source, "rb") as handle:
                return handle.read()
        # File-like object (Streamlit UploadedFile, BytesIO, etc.).
        if hasattr(source, "read"):
            try:
                source.seek(0)
            except (AttributeError, ValueError, OSError):
                pass
            data = source.read()
            if isinstance(data, str):
                return data.encode("utf-8")
            return data
        raise DataLoadError(f"Unsupported source type: {type(source)!r}")

    def _load_delimited(self, raw: bytes, default_sep: str) -> pd.DataFrame:
        """Load a delimited text file (CSV/TSV) with encoding fallbacks."""
        encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
        last_error: Optional[Exception] = None

        for encoding in encodings:
            try:
                text = raw.decode(encoding)
            except (UnicodeDecodeError, LookupError) as exc:
                last_error = exc
                continue

            buffer = io.StringIO(text)
            try:
                # Use the python engine with sep=None to sniff the delimiter
                # when the default separator does not yield multiple columns.
                df = pd.read_csv(buffer, sep=default_sep)
                if df.shape[1] == 1 and default_sep == ",":
                    buffer.seek(0)
                    df = pd.read_csv(buffer, sep=None, engine="python")
                self._logger.info(
                    "Loaded delimited file using encoding=%s shape=%s",
                    encoding,
                    df.shape,
                )
                return df
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                continue

        raise DataLoadError(
            f"Could not parse delimited file with any encoding: {last_error}"
        )

    def _load_excel(self, raw: bytes, ext: str) -> pd.DataFrame:
        """Load an Excel file, reading the first sheet."""
        engine = "openpyxl" if ext == ".xlsx" else None
        buffer = io.BytesIO(raw)
        df = pd.read_excel(buffer, engine=engine)
        self._logger.info("Loaded Excel file shape=%s", df.shape)
        return df

    def _load_json(self, raw: bytes) -> pd.DataFrame:
        """Load a JSON file supporting records, nested, and column orientations."""
        text = raw.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            # Attempt JSON Lines format.
            records = [
                json.loads(line) for line in text.splitlines() if line.strip()
            ]
            df = pd.json_normalize(records)
            self._logger.info("Loaded JSON Lines file shape=%s", df.shape)
            return df

        if isinstance(parsed, list):
            df = pd.json_normalize(parsed)
        elif isinstance(parsed, dict):
            # If the dict looks like a column->values mapping, build directly;
            # otherwise normalize a single record or a nested 'data' key.
            if "data" in parsed and isinstance(parsed["data"], list):
                df = pd.json_normalize(parsed["data"])
            else:
                values = list(parsed.values())
                if values and all(isinstance(v, list) for v in values):
                    df = pd.DataFrame(parsed)
                else:
                    df = pd.json_normalize(parsed)
        else:
            raise DataLoadError("Unsupported JSON structure for tabular data.")

        self._logger.info("Loaded JSON file shape=%s", df.shape)
        return df

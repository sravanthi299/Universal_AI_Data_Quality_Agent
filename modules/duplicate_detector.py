"""
Duplicate detection module.

Detects exact duplicates via pandas and near-duplicates via TF-IDF cosine
similarity (with an optional RapidFuzz refinement). Produces duplicate
percentages, previews, and clusters. All logic is schema-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import logger, settings

try:  # RapidFuzz is optional; cosine similarity is the primary method.
    from rapidfuzz import fuzz

    _RAPIDFUZZ_AVAILABLE = True
except ImportError:  # pragma: no cover - handled gracefully.
    _RAPIDFUZZ_AVAILABLE = False


@dataclass
class DuplicateResult:
    """Result of duplicate detection."""

    exact_duplicate_count: int
    exact_duplicate_percentage: float
    near_duplicate_pairs: int
    near_duplicate_clusters: List[List[int]] = field(default_factory=list)
    exact_preview: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "exact_duplicate_count": int(self.exact_duplicate_count),
            "exact_duplicate_percentage": round(
                float(self.exact_duplicate_percentage), 2
            ),
            "near_duplicate_pairs": int(self.near_duplicate_pairs),
            "near_duplicate_clusters": self.near_duplicate_clusters,
            "exact_preview": self.exact_preview,
        }


class DuplicateDetector:
    """Detects exact and near-duplicate rows."""

    def __init__(self) -> None:
        self._logger = logger
        self._threshold = settings.near_duplicate_threshold

    def detect(self, df: pd.DataFrame) -> DuplicateResult:
        """Detect duplicates within a dataset.

        Args:
            df: The dataset to inspect.

        Returns:
            A :class:`DuplicateResult` summarizing findings.
        """
        self._logger.info("Detecting duplicates for shape=%s", df.shape)
        rows = len(df)

        exact_mask = df.duplicated(keep="first")
        exact_count = int(exact_mask.sum())
        exact_pct = (exact_count / rows * 100) if rows else 0.0

        preview = (
            df[df.duplicated(keep=False)].head(10).to_dict(orient="records")
            if exact_count
            else []
        )
        preview = _sanitize_records(preview)

        clusters, pair_count = self._near_duplicates(df)

        return DuplicateResult(
            exact_duplicate_count=exact_count,
            exact_duplicate_percentage=exact_pct,
            near_duplicate_pairs=pair_count,
            near_duplicate_clusters=clusters,
            exact_preview=preview,
        )

    def _near_duplicates(self, df: pd.DataFrame) -> tuple[List[List[int]], int]:
        """Detect near-duplicate rows using TF-IDF cosine similarity."""
        rows = len(df)
        if rows < 2:
            return [], 0

        # Cap rows for the O(n^2) similarity computation.
        cap = min(rows, 2000)
        subset = df.head(cap)

        # Build a single text representation per row across all columns.
        # Convert each cell explicitly with ``str`` so the join never receives
        # a non-string element (e.g. a float NaN), which differs across pandas
        # versions when using ``astype(str)`` on mixed/nullable dtypes.
        row_text = subset.apply(
            lambda r: " ".join(str(v) for v in r), axis=1
        ).tolist()

        # Guard against empty corpora.
        if not any(text.strip() for text in row_text):
            return [], 0

        try:
            vectorizer = TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                token_pattern=r"(?u)\b\w+\b",
            )
            tfidf = vectorizer.fit_transform(row_text)
        except ValueError:
            # Vocabulary may be empty (e.g. only stop words / punctuation).
            return [], 0

        similarity = cosine_similarity(tfidf)
        np.fill_diagonal(similarity, 0.0)

        # Union-Find to cluster rows whose similarity exceeds the threshold.
        parent = list(range(cap))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        pair_count = 0
        # Iterate the upper triangle only.
        candidates = np.argwhere(np.triu(similarity, k=1) >= self._threshold)
        for i, j in candidates:
            i_idx, j_idx = int(i), int(j)
            if _RAPIDFUZZ_AVAILABLE:
                # Refine with token sort ratio to reduce false positives.
                ratio = fuzz.token_sort_ratio(row_text[i_idx], row_text[j_idx]) / 100.0
                if ratio < self._threshold:
                    continue
            pair_count += 1
            union(i_idx, j_idx)

        clusters_map: Dict[int, List[int]] = {}
        for idx in range(cap):
            root = find(idx)
            clusters_map.setdefault(root, []).append(idx)

        clusters = [
            sorted(members) for members in clusters_map.values() if len(members) > 1
        ]
        clusters.sort(key=len, reverse=True)
        return clusters[:50], pair_count


def _sanitize_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert numpy/NaN values in record dicts to JSON-friendly types."""
    clean: List[Dict[str, Any]] = []
    for rec in records:
        new_rec: Dict[str, Any] = {}
        for key, value in rec.items():
            if isinstance(value, (np.integer,)):
                new_rec[str(key)] = int(value)
            elif isinstance(value, (np.floating,)):
                new_rec[str(key)] = (
                    None if np.isnan(value) else float(value)
                )
            elif value is None or (
                isinstance(value, float) and np.isnan(value)
            ):
                new_rec[str(key)] = None
            else:
                new_rec[str(key)] = str(value)
        clean.append(new_rec)
    return clean

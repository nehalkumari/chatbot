"""
rag_retriever.py
────────────────
TF-IDF based RAG retriever over the Udemy courses CSV.
Indexes course titles + subjects and retrieves top-k relevant courses
for a given query using cosine similarity.
"""

from __future__ import annotations

import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class UdemyRAG:
    """
    Lightweight TF-IDF RAG over the Udemy CSV.
    Indexes course titles + subjects; retrieves top-k relevant to a query.
    """

    def __init__(self, csv_path: str, top_k: int = 3):
        self.top_k = top_k

        df = pd.read_csv(csv_path, on_bad_lines="skip")

        # Keep only useful columns; drop rows with missing titles
        needed = ["course_title", "subject", "num_subscribers", "num_reviews",
                  "price", "level", "url"]
        existing = [c for c in needed if c in df.columns]
        self.df = df[existing].dropna(subset=["course_title"]).reset_index(drop=True)

        # Normalize price & subscribers to clean types
        self.df["price"] = pd.to_numeric(self.df["price"], errors="coerce").fillna(0)
        self.df["num_subscribers"] = pd.to_numeric(
            self.df["num_subscribers"], errors="coerce"
        ).fillna(0).astype(int)

        # Build TF-IDF index on title + subject
        subject_col = (
            self.df["subject"].fillna("") if "subject" in self.df else ""
        )
        corpus = (self.df["course_title"] + " " + subject_col).tolist()
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(corpus)

        print(f"[RAG] Indexed {len(self.df)} courses from {csv_path}")

    def retrieve(
        self,
        query: str,
        level_filter: str | None = None,
        price_max: float | None = None,
        sort_by: str | None = None,
        exclude_titles: set[str] | None = None,
        top_k: int | None = None,
    ) -> list[dict]:
        """Return top-k courses matching query topic, with optional level filter.

        Args:
            query:         Topic search string (e.g. "Machine Learning").
                           Never pass level here — use level_filter instead.
            level_filter:  Optional level string (e.g. "beginner"). Courses
                           labelled "All Levels" always pass through.
            exclude_titles: Course titles already shown to the user.
            top_k:         Override default top_k.
        """
        if not query or not query.strip():
            return []

        k = top_k or self.top_k
        query_lower = query.lower().strip()
        level_lower = level_filter.lower().strip() if level_filter else None

        # ── Step 1: topic substring match ──────────────────────────────────────
        # Split multi-word query into tokens (skip very short words ≤ 2 chars).
        # IMPORTANT: if tokens is empty, all(... for tok in []) would return True
        # for EVERY course — so we must bail out early.
        query_tokens = [t for t in query_lower.split() if len(t) > 2]
        if not query_tokens:
            # No meaningful tokens — also try keeping short tokens (e.g. "R", "C")
            query_tokens = query_lower.split()
        if not query_tokens:
            return []

        # Precompile regexes with word boundaries for exact word matching
        # so "ml" doesn't match "html" or "xml".
        token_regexes = [re.compile(rf"\b{re.escape(tok)}\b") for tok in query_tokens]

        matched_indices = []
        for idx, row in self.df.iterrows():
            title   = str(row.get("course_title", "")).lower()
            subject = str(row.get("subject",      "")).lower()
            combined = title + " " + subject
            # AND logic: all tokens must appear as distinct words in title+subject
            if all(regex.search(combined) for regex in token_regexes):
                matched_indices.append(idx)

        if not matched_indices:
            return []

        # ── Step 2: level filter (applied AFTER topic match) ──────────────────
        if level_lower:
            level_filtered = []
            for idx in matched_indices:
                course_level = str(self.df.iloc[idx].get("level", "")).lower()
                # "all levels" courses are always surfaced regardless of filter
                if "all levels" in course_level or level_lower in course_level:
                    level_filtered.append(idx)
            # Only apply the filter if it produces results; otherwise keep all
            if level_filtered:
                matched_indices = level_filtered

        # ── Step 3: price filter ──────────────────────────────────────────────
        if price_max is not None:
            price_filtered = []
            for idx in matched_indices:
                course_price = float(self.df.iloc[idx].get("price", 0))
                if course_price <= price_max:
                    price_filtered.append(idx)
            matched_indices = price_filtered

        # If we still want to rank them by TF-IDF, we can, but let's just use the TF-IDF to sort the matched ones
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        
        # Sort matched indices
        if sort_by == "price":
            # Sort by price ascending, then by TF-IDF score descending
            matched_indices.sort(
                key=lambda idx: (float(self.df.iloc[idx].get("price", 0)), -scores[idx])
            )
        else:
            # Sort by TF-IDF score descending
            matched_indices.sort(key=lambda idx: scores[idx], reverse=True)

        results = []
        for idx in matched_indices:
            row = self.df.iloc[idx]
            title = row["course_title"]
            if exclude_titles and title in exclude_titles:
                continue
            results.append({
                "title":       title,
                "subject":     str(row.get("subject", "")),
                "level":       str(row.get("level", "All Levels")),
                "price":       int(row.get("price", 0)),
                "subscribers": int(row.get("num_subscribers", 0)),
                "url":         str(row.get("url", "")),
            })
            if len(results) >= k:
                break

        return results

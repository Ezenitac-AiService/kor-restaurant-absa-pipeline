"""Tests for public sample_reviews.csv sanitization and public-repo boundary."""

import csv
import os
import re
import sqlite3
import unittest

from absa_common import EMAIL_RE, PHONE_RE

URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
HANDLE_RE = re.compile(r"(?<!\S)@[A-Za-z0-9_.-]+")

FORBIDDEN_PUBLIC_TERMS = (
    "g4h_aug",
)


class TestSampleSanitization(unittest.TestCase):
    """Verify public sample CSV parity, fictionalization, and boundary hygiene."""

    def setUp(self) -> None:
        self.pipeline_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.internal_csv = os.path.join(self.pipeline_dir, "data", "sample_reviews.csv")
        self.public_repo = os.path.abspath(
            os.path.join(self.pipeline_dir, "..", "..", "kor-restaurant-absa-pipeline")
        )
        self.public_csv = os.path.join(self.public_repo, "data", "sample_reviews.csv")
        self.internal_db = os.path.join(self.pipeline_dir, "data", "absa.db")

    def test_sample_csv_parity_and_fictional_hygiene(self) -> None:
        if not os.path.exists(self.internal_csv) or not os.path.exists(self.public_csv):
            self.skipTest("Dual-repo sample_reviews.csv pair not present in standalone repo")

        with open(self.internal_csv, "r", encoding="utf-8") as f1, open(
            self.public_csv, "r", encoding="utf-8"
        ) as f2:
            self.assertEqual(f1.read(), f2.read(), "sample_reviews.csv differs across repos")

        with open(self.public_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 300)

        norm_texts = []
        ngrams_list = []
        for row in rows:
            rname = row["restaurant_name"].strip()
            text = row["text"].strip()
            nt = re.sub(r"\s+", " ", text.lower())
            norm_texts.append(nt)
            ngrams_list.append({nt[i : i + 3] for i in range(max(1, len(nt) - 2))})
            self.assertTrue(rname.startswith("가상"), f"Non-fictional restaurant name: {rname}")
            self.assertFalse(PHONE_RE.search(text), f"Phone leak in {row['review_id']}")
            self.assertFalse(EMAIL_RE.search(text), f"Email leak in {row['review_id']}")
            self.assertFalse(URL_RE.search(text), f"URL leak in {row['review_id']}")
            self.assertFalse(HANDLE_RE.search(text), f"Handle leak in {row['review_id']}")

        self.assertEqual(len(set(norm_texts)), 300, "Duplicate review texts found in sample_reviews.csv")
        for i in range(len(ngrams_list)):
            for j in range(i + 1, len(ngrams_list)):
                a, b = ngrams_list[i], ngrams_list[j]
                jac = len(a & b) / len(a | b)
                self.assertLess(jac, 0.80, f"Near-duplicate rows {i+1} and {j+1}: Jaccard={jac:.3f}")

        if os.path.exists(self.internal_db):
            conn = sqlite3.connect(f"file:{self.internal_db}?mode=ro", uri=True)
            try:
                real_names = {
                    r[0] for r in conn.execute("SELECT DISTINCT restaurant_name FROM restaurants").fetchall()
                }
                real_texts = {
                    r[0].strip() for r in conn.execute("SELECT text FROM reviews").fetchall()
                }
            finally:
                conn.close()
            for row in rows:
                self.assertNotIn(row["restaurant_name"], real_names)
                self.assertNotIn(row["text"].strip(), real_texts)

    def test_public_markdown_has_no_internal_curation_leaks(self) -> None:
        if not os.path.isdir(self.public_repo):
            self.skipTest("kor-restaurant-absa-pipeline sibling repo not present")
        for root, dirs, files in os.walk(self.public_repo):
            dirs[:] = [d for d in dirs if d != ".git"]
            for fname in files:
                if not fname.endswith(".md"):
                    continue
                fpath = os.path.join(root, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    content = f.read().lower()
                for term in FORBIDDEN_PUBLIC_TERMS:
                    self.assertNotIn(
                        term, content, f"Internal curation term '{term}' leaked in {fpath}"
                    )


if __name__ == "__main__":
    unittest.main()

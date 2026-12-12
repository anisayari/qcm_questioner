"""Offline checks for the two notebooks and every bundled correction."""

from ast import literal_eval
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd


def first_cell(name):
    notebook = json.loads(Path(name + ".ipynb").read_text(encoding="utf8"))
    return "".join(notebook["cells"][0]["source"])


class NotebookTests(unittest.TestCase):
    def test_all_answer_keys_match_source_files(self):
        state = {}
        exec(first_cell("preprocess"), state)
        existing = pd.read_csv("data_csv/all_qcm.csv")
        for file, group in existing.groupby("file"):
            table = state["preprocess"](file)
            self.assertEqual(list(table["Reponse_preprocess"]), list(group["Reponse_preprocess"].map(literal_eval)))
            self.assertTrue(all(title == title.strip() for title in table.Question))
        self.assertEqual(len(existing), 108)

    def test_retries_only_mistakes_and_counts_actual_attempts(self):
        state = {}
        with patch("builtins.input", return_value="q"), redirect_stdout(io.StringIO()):
            exec(first_cell("qcm_questioner"), state)
        questions = state["selection"].to_dict("records")[:2]
        output = io.StringIO()
        with patch("random.shuffle"), patch("builtins.input", side_effect=["", "A", "d,c,a", "c"]), redirect_stdout(output):
            state["reviser"](questions)
        self.assertIn("2/2 questions maîtrisées", output.getvalue())
        self.assertIn("66.7 % de réussite sur 3 essai(s)", output.getvalue())
        self.assertEqual(output.getvalue().count(questions[1]["Question"].strip()), 1)

"""Offline checks for the two notebooks and every bundled correction."""

from ast import literal_eval
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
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

    def test_multi_answer_separators_and_annotations(self):
        state = {}
        exec(first_cell("preprocess"), state)
        for key in ("A C D", "A,C,D", "A, C et D", "ACD"):
            raw = f"QCM 12 : Test\nA. a\nB. b\nC. c\nD. d\nE. e\nRéponse : {key} – Exemple."
            with self.subTest(key=key), patch.object(Path, "read_text", return_value=raw):
                table = state["preprocess"]("example")
                self.assertEqual(table.iloc[0].Reponse_preprocess, list("ACD"))

    def test_invalid_key_or_duplicate_is_rejected(self):
        state = {}
        exec(first_cell("preprocess"), state)
        for key in ("A F", "AA", "A, A", "A ou D"):
            raw = f"QCM 1 : Test\nA. a\nB. b\nC. c\nD. d\nE. e\nRéponse : {key}"
            with self.subTest(key=key), patch.object(Path, "read_text", return_value=raw), self.assertRaises(ValueError):
                state["preprocess"]("example")

    def quiz(self):
        state = {}
        with patch("builtins.input", return_value="q"), redirect_stdout(io.StringIO()):
            exec(first_cell("qcm_questioner"), state)
        questions = [
            {"Question": f"Essai {i} ?", **{letter: f"{letter}. test" for letter in "ABCDE"},
             "Reponse_preprocess": str([key]), "Reponse": f"Réponse : {key}"}
            for i, key in enumerate("ABC")
        ]
        return state["reviser"], questions

    def test_all_keys_are_checked_before_the_first_attempt(self):
        quiz, questions = self.quiz()
        questions[-1]["Reponse_preprocess"] = "['Y']"
        with patch("random.shuffle"), patch("builtins.input", return_value="q") as ask, redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError):
                quiz(questions)
            ask.assert_not_called()

    def test_resume_preserves_mistakes_and_denominator_until_completion(self):
        quiz, questions = self.quiz()
        with TemporaryDirectory() as folder, patch("random.shuffle"):
            output = io.StringIO()
            with patch("builtins.input", side_effect=["A", "A", "Q"]), redirect_stdout(output):
                quiz(questions, Path(folder))
            self.assertIn("1/3 questions maîtrisées", output.getvalue())
            self.assertEqual(len(list(Path(folder).glob("*.json"))), 1)
            output = io.StringIO()
            with patch("builtins.input", side_effect=["B", "C"]), redirect_stdout(output):
                quiz(questions, Path(folder))
            self.assertNotIn("Essai 0 ?", output.getvalue())
            self.assertIn("3/3 questions maîtrisées. 75.0 % de réussite sur 4 essai(s)", output.getvalue())
            self.assertFalse(list(Path(folder).iterdir()))

    def test_bad_progress_does_not_get_overwritten_or_affect_a_changed_chapter(self):
        quiz, questions = self.quiz()
        with TemporaryDirectory() as folder, patch("random.shuffle"):
            with patch("builtins.input", side_effect=["A", "Q"]), redirect_stdout(io.StringIO()):
                quiz(questions, Path(folder))
            checkpoint, = Path(folder).glob("*.json")
            original = checkpoint.read_bytes()
            updated = [dict(questions[0], Question="Essai modifié ?"), *questions[1:]]
            output = io.StringIO()
            with patch("builtins.input", return_value="q"), redirect_stdout(output):
                quiz(updated, Path(folder))
            self.assertIn("Essai modifié ?", output.getvalue())
            self.assertEqual(checkpoint.read_bytes(), original)
            checkpoint.write_bytes(b'{"acquis":[0,1],"essais":1}')
            output = io.StringIO()
            with patch("builtins.input", side_effect=["A", "B", "C"]), redirect_stdout(output):
                quiz(questions, Path(folder))
            self.assertIn("Sauvegarde illisible", output.getvalue())
            self.assertIn("3/3 questions maîtrisées", output.getvalue())
            self.assertEqual(checkpoint.read_bytes(), b'{"acquis":[0,1],"essais":1}')

    def test_save_failure_keeps_the_last_checkpoint_and_allows_in_memory_review(self):
        quiz, questions = self.quiz()
        with TemporaryDirectory() as folder, patch("random.shuffle"):
            with patch("builtins.input", side_effect=["A", EOFError]), redirect_stdout(io.StringIO()):
                quiz(questions, Path(folder))
            checkpoint, = Path(folder).glob("*.json")
            original = checkpoint.read_bytes()
            output = io.StringIO()
            with patch.object(Path, "replace", side_effect=OSError("disk full")), redirect_stdout(output):
                with patch("builtins.input", side_effect=["B", "C"]):
                    quiz(questions, Path(folder))
            self.assertIn("Sauvegarde impossible", output.getvalue())
            self.assertIn("3/3 questions maîtrisées", output.getvalue())
            self.assertEqual(list(Path(folder).iterdir()), [checkpoint])
            self.assertEqual(checkpoint.read_bytes(), original)

    def test_partial_csv_encoding_failure_leaves_the_previous_series_intact(self):
        state = {}
        exec(first_cell("preprocess"), state)
        tables = {name: pd.DataFrame({"Question": [name]}) for name in ["first", "second"]}
        save = pd.DataFrame.to_csv

        def fail_second(table, path, *args, **kwargs):
            if path.name == "second.csv":
                path.write_bytes(b"partial")
                raise OSError("disk full")
            return save(table, path, *args, **kwargs)

        with TemporaryDirectory() as folder:
            root = Path(folder)
            expected = {name + ".csv": b"old" for name in [*tables, "all_qcm"]}
            for name, previous in expected.items():
                (root / name).write_bytes(previous)
            with patch.object(pd.DataFrame, "to_csv", fail_second), self.assertRaises(OSError):
                state["exporter"](tables, root)
            self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()}, expected)
            state["exporter"](tables, root)
            self.assertEqual(list(pd.read_csv(root / "all_qcm.csv").Question), list(tables))

"""Offline checks for the two notebooks and every bundled correction."""

from ast import literal_eval
from contextlib import redirect_stdout
import io
import json
import shutil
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

    def test_scoring_key_must_match_the_visible_correction(self):
        quiz, questions = self.quiz()
        questions[-1]["Reponse_preprocess"] = "['B']"
        with patch("builtins.input", return_value="q") as ask, redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError):
                quiz(questions)
            ask.assert_not_called()

    def test_stale_session_cannot_erase_another_students_progress(self):
        quiz, questions = self.quiz()
        with TemporaryDirectory() as folder, patch("random.shuffle"), redirect_stdout(io.StringIO()) as output:
            root = Path(folder)
            replies = iter(["A", "Q"])

            def overlap(_):
                answer = next(replies)
                if answer == "A":
                    with patch("builtins.input", side_effect=["A", "B", "Q"]):
                        quiz(questions, root)
                return answer

            with patch("builtins.input", side_effect=overlap):
                quiz(questions, root)
            checkpoint, = root.glob("*.json")
            self.assertEqual(json.loads(checkpoint.read_text())["acquis"], [0, 1])

            def stale_completion(_):
                with patch("builtins.input", side_effect=["A", "Q"]):
                    quiz(questions, root)
                return "C"

            with patch("builtins.input", side_effect=stale_completion):
                quiz(questions, root)
            self.assertEqual(json.loads(checkpoint.read_text())["essais"], 3)
            self.assertIn("autre séance", output.getvalue())
            with patch("builtins.input", side_effect=["C"]):
                quiz(questions, root)
            self.assertFalse(list(root.iterdir()))

    def test_interruption_during_publication_rolls_back_old_and_new_csv(self):
        state = {}
        exec(first_cell("preprocess"), state)
        tables = {name: pd.DataFrame({"Question": [name]}) for name in ["first", "new", "second"]}
        replace = Path.replace
        for error in (KeyboardInterrupt, OSError):
            with self.subTest(error=error), TemporaryDirectory() as directory:
                root = Path(directory)
                expected = {name + ".csv": b"old" for name in ("first", "second", "all_qcm")}
                for name, previous in expected.items():
                    (root / name).write_bytes(previous)

                def stop(file, target):
                    if file.name == "second.csv":
                        raise error
                    return replace(file, target)

                with patch.object(Path, "replace", stop), self.assertRaises(error):
                    state["exporter"](tables, root)
                self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()}, expected)
                state["exporter"](tables, root)
                self.assertEqual(list(pd.read_csv(root / "all_qcm.csv").Question), list(tables))

    def test_incomplete_rollback_keeps_the_originals_and_stops_a_second_export(self):
        state = {}
        exec(first_cell("preprocess"), state)
        tables = {name: pd.DataFrame({"Question": [name]}) for name in ("first", "second")}
        replace = Path.replace

        def unavailable(file, target):
            if file.name == "second.csv" or file.parent.name == "anciens":
                raise OSError("storage unavailable")
            return replace(file, target)

        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in (*tables, "all_qcm"):
                (root / f"{name}.csv").write_bytes(b"prior " + name.encode())
            with patch.object(Path, "replace", unavailable), self.assertRaisesRegex(RuntimeError, "anciens"):
                state["exporter"](tables, root)
            backups = root / ".qcm-publication" / "anciens"
            with self.assertRaisesRegex(RuntimeError, "interrompue"):
                state["exporter"](tables, root)
            self.assertEqual((root / "second.csv").read_bytes(), b"prior second")
            self.assertEqual((root / "all_qcm.csv").read_bytes(), b"prior all_qcm")
            self.assertEqual((backups / "first.csv").read_bytes(), b"prior first")

    def test_abandoned_lock_does_not_destroy_a_checkpoint_or_interrupt_a_review(self):
        quiz, questions = self.quiz()
        with TemporaryDirectory() as folder, patch("random.shuffle"), redirect_stdout(io.StringIO()) as output:
            root = Path(folder)
            with patch("builtins.input", side_effect=["A", "Q"]):
                quiz(questions, root)
            checkpoint, = root.glob("*.json")
            before = checkpoint.read_bytes()
            lock = checkpoint.with_suffix(".lock")
            lock.mkdir()
            draft = lock / "progression.json"
            draft.write_bytes(b"partial")
            with patch("builtins.input", side_effect=["B", "C"]):
                quiz(questions, root)
            self.assertIn("3/3 questions maîtrisées", output.getvalue())
            self.assertIn("autre séance", output.getvalue())
            self.assertEqual(checkpoint.read_bytes(), before)
            self.assertEqual(draft.read_bytes(), b"partial")
            draft.unlink()
            lock.rmdir()
            with patch("builtins.input", side_effect=["B", "C"]):
                quiz(questions, root)
            self.assertEqual(list(root.iterdir()), [])

    def test_chapter_names_cannot_replace_the_quiz_or_collide_by_case(self):
        state = {}
        exec(first_cell("preprocess"), state)
        table = pd.DataFrame({"Question": ["Question"]})
        for names in [("First", "first"), ("ALL_QCM",)]:
            with self.subTest(names=names), TemporaryDirectory() as folder:
                root = Path(folder)
                with self.assertRaises(ValueError):
                    state["exporter"](dict.fromkeys(names, table), root)
                self.assertEqual(list(root.iterdir()), [])

    def test_csv_text_that_looks_like_a_missing_value_survives_the_round_trip(self):
        _, questions = self.quiz()
        titles = ["NA", "null", "001"]
        for question, title in zip(questions, titles):
            question.update(Question=title, file="chapitre2")
        table = pd.DataFrame(questions)
        content = io.StringIO(table.to_csv(index=False))
        read_csv = pd.read_csv
        state = {}
        with patch.object(pd, "read_csv", lambda source, **options: read_csv(content, **options)):
            with patch("builtins.input", return_value="q"), redirect_stdout(io.StringIO()):
                exec(first_cell("qcm_questioner"), state)
        self.assertEqual(state["selection"].Question.tolist(), titles)

    def test_only_complete_previous_csv_files_appear_in_the_recovery_folder(self):
        state = {}
        exec(first_cell("preprocess"), state)
        tables = {name: pd.DataFrame({"Question": [name]}) for name in ("first", "second")}
        copy = shutil.copy2
        observed = {}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in tables:
                (root / f"{name}.csv").write_bytes(b"complete")

            def interrupted(source, target):
                if source.name == "second.csv":
                    target.write_bytes(b"partial")
                    backups = root / ".qcm-publication" / "anciens"
                    observed.update({p.name: p.read_bytes() for p in backups.iterdir()})
                    raise KeyboardInterrupt
                return copy(source, target)

            with patch.object(shutil, "copy2", interrupted), self.assertRaises(KeyboardInterrupt):
                state["exporter"](tables, root)
            self.assertEqual(observed, {"first.csv": b"complete"})
            self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()},
                             {"first.csv": b"complete", "second.csv": b"complete"})

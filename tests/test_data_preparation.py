
import unittest

from data.prepare_data import (
    extract_play_text,
    chronological_split,
)


class TestDatasetPreparation(unittest.TestCase):

    def test_metadata_removal(self):
        raw = (
            "Hamlet\n"
            "by William Shakespeare\n"
            "Characters in the Play\n"
            "ACT 1\n"
            "Scene 1\n"
            "Actual play begins.\n"
        )

        result = extract_play_text(raw)

        self.assertTrue(result.startswith("ACT 1"))
        self.assertNotIn("Characters in the Play", result)
        self.assertIn("Actual play begins.", result)

    def test_line_endings(self):
        raw = "Hamlet\r\nACT 1\r\nScene 1\r\nText.\r\n"

        result = extract_play_text(raw)

        self.assertNotIn("\r", result)
        self.assertIn("\n", result)

    def test_missing_marker(self):
        with self.assertRaises(ValueError):
            extract_play_text("Hamlet\nNo act marker here.")

    def test_chronological_split(self):
        text = "\n".join(f"Line {i}" for i in range(100))

        train, validation = chronological_split(text, 0.9)

        self.assertTrue(train)
        self.assertTrue(validation)
        self.assertIn("Line 0", train)
        self.assertIn("Line 99", validation)

    def test_invalid_ratio(self):
        with self.assertRaises(ValueError):
            chronological_split("Some text", 1.0)


if __name__ == "__main__":
    unittest.main()

"""Tests for the ResultMatrix class."""
import os
import tempfile
import unittest
from unittest.mock import patch

import axelrod as axl
import pandas as pd


class TestResultMatrix(unittest.TestCase):
    def setUp(self):
        # The matrix files are written relative to the working directory.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(directory.name)

        self.players = [axl.Cooperator(), axl.Defector()]
        tournament = axl.Tournament(self.players, turns=2, repetitions=3)
        tournament.play(filename="interactions.csv", progress_bar=False)
        self.kwargs = {
            "filename": "interactions.csv",
            "players": self.players,
            "repetitions": 3,
            "run_scope": "test",
            "tour_type": "matrix",
        }

    def check_files(self):
        df = pd.read_csv("results_matrix/test_post_tour_results_test.csv")
        winners = dict(zip(df["P1_vs_P2"], df["Winners[P1_P2_EQ]"]))
        self.assertEqual(
            winners,
            {
                "Cooperator,Cooperator": "[0, 0, 3]",
                "Cooperator,Defector": "[0, 3, 0]",
                "Defector,Defector": "[0, 0, 3]",
            },
        )

    def test_without_progress_bar(self):
        with patch("tqdm.tqdm") as mock_tqdm:
            axl.ResultMatrix(progress_bar=False, **self.kwargs)
        mock_tqdm.assert_not_called()
        self.check_files()

    def test_progress_bar_is_the_default(self):
        with patch("tqdm.tqdm") as mock_tqdm:
            axl.ResultMatrix(**self.kwargs)
        mock_tqdm.assert_called_once()
        mock_tqdm.return_value.close.assert_called_once_with()
        self.check_files()

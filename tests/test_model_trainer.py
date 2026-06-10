"""
tests/test_model_trainer.py — Unit tests for the Model Training Platform.
"""

import os
import tempfile
import unittest

from src.tools.model_trainer import ModelTrainingPlatform
from src.tools.base import ToolResult


class TestModelTrainingPlatform(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.runs_db_path = os.path.join(self.temp_dir, "test_experiments.json")
        self.platform = ModelTrainingPlatform(runs_db_path=self.runs_db_path)

    def tearDown(self):
        if os.path.exists(self.runs_db_path):
            try:
                os.remove(self.runs_db_path)
            except Exception:
                pass
        try:
            os.rmdir(self.temp_dir)
        except Exception:
            pass

    def test_tool_name_and_conformance(self):
        self.assertEqual(self.platform.name, "model_trainer")
        self.assertIn("fine-tunes", self.platform.description)
        schema = self.platform.args_schema
        self.assertIn("action", schema["required"])

    def test_train_classifier_action(self):
        res = self.platform.execute(
            action="train_classifier",
            hyperparameters={"epochs": 2, "lr": 0.01}
        )
        self.assertTrue(res.success)
        self.assertIn("epochs", res.data)
        self.assertIn("accuracy", res.data)

    def test_finetune_llm_action(self):
        res = self.platform.execute(
            action="finetune_llm",
            model_type="llama3",
            hyperparameters={"lora_rank": 16, "lora_alpha": 32}
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data["base_model"], "llama3")
        self.assertEqual(res.data["lora_rank"], 16)

    def test_train_recommender_action(self):
        res = self.platform.execute(
            action="train_recommender",
            hyperparameters={"latent_factors": 10}
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data["latent_factors"], 10)
        self.assertIn("rmse", res.data)

    def test_tune_hyperparameters_action(self):
        res = self.platform.execute(
            action="tune_hyperparameters",
            hyperparameters={"lr": [0.1, 0.01], "epochs": [5, 10]}
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data["total_runs"], 4)
        self.assertIn("best_accuracy", res.data)

    def test_log_and_track_experiment_runs(self):
        """Verifies runs are persisted to JSON database."""
        self.platform.log_run("custom_run", {"acc": 0.9}, {"batch_size": 32})
        
        # Verify from file
        self.assertTrue(os.path.exists(self.runs_db_path))
        import json
        with open(self.runs_db_path, "r", encoding="utf-8") as f:
            runs = json.load(f)
            
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["run_name"], "custom_run")
        self.assertEqual(runs[0]["metrics"]["acc"], 0.9)


if __name__ == "__main__":
    unittest.main()

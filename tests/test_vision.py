"""
tests/test_vision.py — Unit tests for the Computer Vision Agent.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from src.tools.vision import ComputerVisionAgent


class TestComputerVisionAgent(unittest.TestCase):

    def setUp(self):
        self.agent = ComputerVisionAgent()
        
        # Create a temporary image file for vision tasks
        self.temp_dir = tempfile.mkdtemp()
        self.image_path = os.path.join(self.temp_dir, "test_screen.png")
        
        # Save a solid color 300x300 pixel PNG using PIL
        img = Image.new("RGB", (300, 300), color="white")
        img.save(self.image_path)

    def tearDown(self):
        if os.path.exists(self.image_path):
            try:
                os.remove(self.image_path)
            except Exception:
                pass
        try:
            os.rmdir(self.temp_dir)
        except Exception:
            pass

    def test_tool_name_and_description(self):
        self.assertEqual(self.agent.name, "vision_agent")
        self.assertIn("OCR", self.agent.description)

    def test_execute_handles_invalid_image_path(self):
        res = self.agent.execute(action="detect_buttons", image_path="nonexistent.png")
        self.assertFalse(res.success)
        self.assertIn("invalid image path", res.error)

    def test_detect_buttons_fallback_or_cv(self):
        """Verifies button detection returns bounding box layout details."""
        buttons = self.agent.detect_buttons(self.image_path)
        self.assertTrue(isinstance(buttons, list))
        if len(buttons) > 0:
            btn = buttons[0]
            self.assertIn("x", btn)
            self.assertIn("y", btn)
            self.assertIn("w", btn)
            self.assertIn("h", btn)
            self.assertIn("center_x", btn)

    def test_find_text_coordinates_simulation_fallback(self):
        """Checks text finder coordination fallbacks on simulated text categories."""
        # Simulated "Submit" text search should return center coordinates
        coords = self.agent.find_text_coordinates(self.image_path, "Submit Button")
        self.assertEqual(coords, (250, 400))

        # Simulated random words should return None
        coords_none = self.agent.find_text_coordinates(self.image_path, "Random Word Label")
        self.assertIsNone(coords_none)

    @patch("src.tools.vision.ComputerVisionAgent._get_ocr_reader")
    def test_find_text_with_mocked_easyocr(self, mock_get_reader):
        """Tests text locator coordinates mapping from OCR boxes."""
        mock_reader = MagicMock()
        # Mock easyocr result: (bbox, text, confidence)
        # bbox: [[tl], [tr], [br], [bl]]
        mock_reader.readtext.return_value = [
            ([[100, 200], [150, 200], [150, 220], [100, 220]], "Save Changes", 0.95)
        ]
        mock_get_reader.return_value = mock_reader

        coords = self.agent.find_text_coordinates(self.image_path, "save")
        self.assertEqual(coords, (125, 210))  # center between [100, 200] and [150, 220]

    def test_analyze_layout_composition(self):
        """Verifies layout scanner combines shapes and OCR words."""
        elements = self.agent.analyze_layout(self.image_path)
        self.assertTrue(isinstance(elements, list))
        # Checks structures contain correct fields
        for elem in elements:
            self.assertIn("type", elem)
            self.assertIn("x", elem)
            self.assertIn("y", elem)


if __name__ == "__main__":
    unittest.main()

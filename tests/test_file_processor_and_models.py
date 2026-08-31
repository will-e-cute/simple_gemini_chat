from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd
from PIL import Image

from src.file_processor import FileProcessor
from src.gemini_client import GeminiService
from src.ollama_client import OllamaService
from src.config import Persona


class TestGeminiChatEnhancements(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dir_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_gemini_model_list(self):
        service = GeminiService(api_key="test-key")
        models = service.get_available_models()
        self.assertIn("gemini-3.0-flash", models)
        self.assertIn("gemini-3.5-flash", models)
        self.assertIn("gemini-2.5-flash", models)

    def test_process_csv_file(self):
        csv_path = self.dir_path / "test_data.csv"
        df = pd.DataFrame({
            "Produit": ["Pomme", "Banane", "Orange"],
            "Prix": [1.5, 0.8, 2.0],
            "Stock": [100, 150, 80],
        })
        df.to_csv(csv_path, index=False)

        processed = FileProcessor.process_file(csv_path)
        self.assertEqual(processed.file_type, "csv")
        self.assertEqual(processed.mime_type, "text/csv")
        self.assertTrue(processed.is_tabular)
        self.assertIn("Pomme", processed.text_representation)
        self.assertIn("Prix", processed.text_representation)
        self.assertIn("3 ligne(s)", processed.text_representation)

    def test_process_excel_file(self):
        xlsx_path = self.dir_path / "test_workbook.xlsx"
        df1 = pd.DataFrame({"Ventes": [100, 200], "Trimestre": ["T1", "T2"]})
        df2 = pd.DataFrame({"Employe": ["Alice", "Bob"], "Role": ["Dev", "Design"]})
        
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            df1.to_excel(writer, sheet_name="Finances", index=False)
            df2.to_excel(writer, sheet_name="Equipe", index=False)

        processed = FileProcessor.process_file(xlsx_path)
        self.assertEqual(processed.file_type, "excel")
        self.assertTrue(processed.is_tabular)
        self.assertIn("Finances", processed.text_representation)
        self.assertIn("Equipe", processed.text_representation)
        self.assertIn("Alice", processed.text_representation)
        self.assertIn("Ventes", processed.text_representation)

    def test_process_image_file(self):
        img_path = self.dir_path / "test_image.png"
        img = Image.new("RGB", (64, 64), color="blue")
        img.save(img_path, format="PNG")

        processed = FileProcessor.process_file(img_path)
        self.assertEqual(processed.file_type, "image")
        self.assertEqual(processed.mime_type, "image/png")
        self.assertTrue(processed.is_image)
        self.assertTrue(len(processed.base64_str) > 0)
        self.assertIn("🖼️", processed.badge_label)

    def test_gemini_service_send_message_with_files(self):
        service = GeminiService(api_key="fake-key")
        persona = Persona(
            key="assistant",
            name="Assistant",
            description="Test",
            system_instruction="Instruction",
        )
        
        mock_chat = MagicMock()
        mock_response = MagicMock()
        mock_response.text = "Analysis complete"
        mock_chat.send_message.return_value = mock_response
        service.chat_session = mock_chat

        csv_path = self.dir_path / "data.csv"
        csv_path.write_text("a,b\n1,2", encoding="utf-8")

        img_path = self.dir_path / "img.jpg"
        img = Image.new("RGB", (10, 10), color="green")
        img.save(img_path, format="JPEG")

        res = service.send_message("Please analyze", files=[csv_path, img_path])
        self.assertEqual(res, "Analysis complete")
        self.assertTrue(mock_chat.send_message.called)
        call_arg = mock_chat.send_message.call_args[0][0]
        # Should be a list containing Part (image) and str (csv context + user prompt)
        self.assertIsInstance(call_arg, list)
        self.assertEqual(len(call_arg), 2)

    def test_ollama_service_send_message_payload(self):
        service = OllamaService(base_url="http://localhost:11434", model_name="llama3")
        persona = Persona(
            key="assistant",
            name="Assistant",
            description="General",
            system_instruction="You are a helpful assistant.",
        )
        service.start_chat(persona)

        img_path = self.dir_path / "test_image.png"
        img = Image.new("RGB", (32, 32), color="red")
        img.save(img_path, format="PNG")

        csv_path = self.dir_path / "test.csv"
        csv_path.write_text("a,b\n1,2\n3,4", encoding="utf-8")

        response = service.send_message("Test message", files=[img_path, csv_path])
        self.assertTrue("[Erreur Ollama]" in response or "200" in response)

    def test_save_and_load_personas(self):
        from src.config import AppConfig
        import os
        config = AppConfig(config_dir=self.dir_path)
        dummy_path = self.dir_path / "personas.json"
        dummy_path.write_text("{}", encoding="utf-8")
        
        personas = config.load_personas()
        self.assertEqual(len(personas), 0)
        
        p1 = Persona(key="test1", name="Test 1", description="Desc 1", system_instruction="Sys 1")
        p2 = Persona(key="test2", name="Test 2", description="Desc 2", system_instruction="Sys 2")
        
        config.save_personas({"test1": p1, "test2": p2})
        
        loaded = config.load_personas()
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded["test1"].name, "Test 1")
        self.assertEqual(loaded["test2"].system_instruction, "Sys 2")

    def test_ollama_history_pruning(self):
        service = OllamaService(model_name="llama3")
        service.messages = [
            {"role": "system", "content": "You are assistant"},
            {"role": "user", "content": "A" * 15000},
            {"role": "assistant", "content": "B" * 10000},
            {"role": "user", "content": "C" * 5000},
            {"role": "assistant", "content": "D" * 5000},
        ]
        user_payload = {"role": "user", "content": "E" * 1000}
        service.messages.append(user_payload)
        service._prune_history()
        
        self.assertEqual(len(service.messages), 4)
        self.assertEqual(service.messages[0]["role"], "system")
        self.assertEqual(service.messages[1]["content"], "C" * 5000)
        self.assertEqual(service.messages[3]["content"], "E" * 1000)

    def test_gemini_history_pruning(self):
        service = GeminiService(api_key="fake-key")
        persona = Persona(
            key="assistant",
            name="Assistant",
            description="Test",
            system_instruction="Instruction",
        )
        service.current_persona = persona
        
        mock_chat = MagicMock()
        mock_turn1 = MagicMock()
        mock_turn1.role = "user"
        part1 = MagicMock()
        part1.text = "A" * 15000
        mock_turn1.parts = [part1]
        
        mock_turn2 = MagicMock()
        mock_turn2.role = "model"
        part2 = MagicMock()
        part2.text = "B" * 10000
        mock_turn2.parts = [part2]
        
        mock_turn3 = MagicMock()
        mock_turn3.role = "user"
        part3 = MagicMock()
        part3.text = "C" * 5000
        mock_turn3.parts = [part3]
        
        mock_turn4 = MagicMock()
        mock_turn4.role = "model"
        part4 = MagicMock()
        part4.text = "D" * 5000
        mock_turn4.parts = [part4]
        
        mock_chat.get_history.return_value = [mock_turn1, mock_turn2, mock_turn3, mock_turn4]
        service.chat_session = mock_chat
        
        mock_client = MagicMock()
        service.client = mock_client
        
        service._prune_history("E" * 1000)
        
        mock_client.chats.create.assert_called_once()
        called_history = mock_client.chats.create.call_args[1].get("history")
        self.assertEqual(len(called_history), 2)
        self.assertEqual(called_history[0], mock_turn3)
        self.assertEqual(called_history[1], mock_turn4)


if __name__ == "__main__":
    unittest.main()

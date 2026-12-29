import unittest
from unittest.mock import Mock

from ai4bharat.IndicLID import IndicLID


class MultilineInputTest(unittest.TestCase):
    def setUp(self):
        self.model = IndicLID.__new__(IndicLID)
        self.model.input_threshold = 0.5
        self.model.model_threshold = 0.6
        self.model.IndicLID_FTR = Mock()
        self.model.IndicLID_FTN = Mock()

    def test_newlines_count_as_whitespace_once(self):
        ratio = self.model.char_percent_check
        self.assertEqual(ratio("a\nक"), 0.5)
        self.assertEqual(ratio("a\r\nb"), 1.0)
        self.assertEqual(ratio("\n"), 0.0)

    def test_batch_keeps_original_text_and_order(self):
        texts = ["hello\r\nworld", "नमस्ते\nभारत"]
        self.model.IndicLID_FTR.predict.return_value = ([["__label__eng_Latn"]], [[0.9]])
        self.model.IndicLID_FTN.predict.return_value = ([["__label__hin_Deva"]], [[0.9]])

        results = self.model.batch_predict(texts, 2)

        self.model.IndicLID_FTR.predict.assert_called_once_with(["hello world"])
        self.model.IndicLID_FTN.predict.assert_called_once_with(["नमस्ते भारत"])
        self.assertEqual([row[0] for row in results], texts)

    def test_bert_fallback_receives_original_text(self):
        self.model.IndicLID_FTR.predict.return_value = ([["__label__eng_Latn"]], [[0.2]])
        self.model.IndicBERT_roman_inference = Mock(return_value={})
        self.model.batch_predict(["kya\nhaal"], 1)
        self.model.IndicBERT_roman_inference.assert_called_once_with([(0, "kya\nhaal")], {}, 1)

import unittest
from types import SimpleNamespace

import tiktoken
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from flashrag.pipeline import FLAREPipeline


class TestFLAREPipeline(unittest.TestCase):
    def setUp(self):
        self.pipeline = FLAREPipeline.__new__(FLAREPipeline)
        self.pipeline.threshold = 0.2

    def test_tiktoken_scores_and_retrieval_query(self):
        # One token per byte, without downloading a vocabulary.
        tokenizer = tiktoken.Encoding(
            name="test",
            pat_str=r"(?s:.)",
            mergeable_ranks={bytes([i]): i for i in range(256)},
            special_tokens={},
        )
        self.pipeline.generator = SimpleNamespace(tokenizer=tokenizer)
        scores = [0.9] * 5 + [0.1] + [0.8] * 8

        sentence, sent_scores = self.pipeline.get_next_sentence(
            "Paris. London.", scores
        )

        self.assertEqual(sentence, "Paris.")
        self.assertEqual(sent_scores, scores[:6])
        self.assertEqual(
            self.pipeline.judge_sent_confidence(sentence, sent_scores), (False, "Paris")
        )

    def test_transformers_ignores_low_scores_in_later_sentences(self):
        tokenizer = Tokenizer(WordLevel({"Paris": 0, ".": 1, "London": 2}))
        tokenizer.pre_tokenizer = Whitespace()
        self.pipeline.generator = SimpleNamespace(
            tokenizer=PreTrainedTokenizerFast(tokenizer_object=tokenizer)
        )

        sentence, sent_scores = self.pipeline.get_next_sentence(
            "Paris. London.", [0.9, 0.8, 0.1, 0.1]
        )

        self.assertEqual(sentence, "Paris.")
        self.assertEqual(sent_scores, [0.9, 0.8])
        self.assertEqual(
            self.pipeline.judge_sent_confidence(sentence, sent_scores), (True, None)
        )

import io
import unittest
from contextlib import redirect_stdout

from app.constants import ANSWER_LABEL, CHAT_GREETING, CLEAR_LINE
from app.ui import PullProgress, StatusLine, print_answer, print_greeting


class TestStatusLine(unittest.TestCase):
    def test_status_line_can_be_cleared(self) -> None:
        stream = io.StringIO()
        status = StatusLine(stream=stream)

        status.show("Thinking...")
        status.clear()

        output = stream.getvalue()
        self.assertIn("Thinking...", output)
        self.assertTrue(output.endswith(CLEAR_LINE))


class TestPullProgress(unittest.TestCase):
    def test_pull_progress_updates_one_terminal_line(self) -> None:
        stream = io.StringIO()
        progress = PullProgress("test-model", stream=stream)

        progress(1, 2)
        progress(2, 2)

        output = stream.getvalue()
        self.assertEqual(output.count(CLEAR_LINE), 2)
        self.assertNotIn("\n", output)
        self.assertTrue(output.endswith("(2.0 B of 2.0 B)"))

    def test_pull_progress_finish_ends_line(self) -> None:
        stream = io.StringIO()
        progress = PullProgress("test-model", stream=stream)

        progress(1, 1)
        progress.finish()

        self.assertTrue(stream.getvalue().endswith("\n"))


class TestAnswerOutput(unittest.TestCase):
    def test_print_answer_labels_the_chatbot_response(self) -> None:
        stream = io.StringIO()

        with redirect_stdout(stream):
            print_answer(iter(["Hello"]))

        output = stream.getvalue()
        self.assertIn(ANSWER_LABEL, output)
        self.assertIn("Hello", output)

    def test_print_greeting_includes_chat_instructions(self) -> None:
        stream = io.StringIO()

        with redirect_stdout(stream):
            print_greeting()

        self.assertIn(CHAT_GREETING, stream.getvalue())

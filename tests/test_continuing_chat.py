"""Model-request checks for a continuing chat. No credentials, network or optional provider."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock

from langchain.agents.middleware import ModelRequest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime

from langchain_brain_new import BrainMemoryMiddleware


class ClaudeModel(GenericFakeChatModel):
    @property
    def _llm_type(self):
        return "anthropic-chat"


def thinking():
    return {"type": "thinking", "thinking": "", "signature": "opaque-fixture"}


class ContinuingChatTests(TestCase):
    def setUp(self):
        self.store = Mock()
        self.store.recall.return_value.citations = [Mock(text="Deliver to the front desk.")]
        self.middleware = BrainMemoryMiddleware(self.store, authorize=lambda user, action: True)
        self.model = ClaudeModel(messages=iter(()))
        self.question = HumanMessage(content="Where does the desk go?")

    def prepare(self):
        turn, _ = self.middleware.prepare(user="user_1", question=self.question.content)
        return Runtime(context=turn)

    def send(self, messages, runtime=None):
        request = ModelRequest(model=self.model, messages=messages, runtime=runtime or self.prepare())
        before = deepcopy(request.messages)
        sent = self.middleware.wrap_model_call(request, lambda req: req)
        self.assertEqual(request.messages, before)
        return sent.messages

    def test_finished_turn_changes_only_in_the_request_copy(self):
        for block in [thinking(), {"type": "redacted_thinking", "data": "opaque"},
                      {"type": "reasoning", "reasoning": "", "extras": {"signature": "opaque"}},
                      {"type": "non_standard", "value": {"type": "redacted_thinking", "data": "opaque"}}]:
            with self.subTest(kind=block["type"]):
                answer = AIMessage(content=[block, {"type": "text", "text": "OK"}], id="prior",
                                   response_metadata={"model_provider": "anthropic"})
                previous = HumanMessage(content="Hello")
                _, first, sent, latest = self.send([previous, answer, self.question])
                self.assertEqual((first, latest), (previous, self.question))
                self.assertEqual(sent, answer.model_copy(update={"content": answer.content[1:]}))
                self.assertEqual(answer.content[0], block)

    def test_a_new_turn_without_quotes_can_follow_one_with_quotes(self):
        self.store.recall.return_value.citations = []
        old = AIMessage(content=[thinking()])
        first = HumanMessage(content="Hello")
        self.assertEqual(self.send([first, old, self.question]), [first, self.question])

    def test_tool_result_uses_the_same_quotes_and_current_thinking(self):
        turn = self.prepare()
        prior = [HumanMessage(content="Hello"), AIMessage(content=[thinking(), "Hi"])]
        first = self.send([*prior, self.question], turn)
        call = AIMessage(content=[thinking()], tool_calls=[{"name": "lookup", "args": {}, "id": "c"}])
        result = ToolMessage(content="Ready", tool_call_id="c")
        self.store.recall.return_value.citations = [Mock(text="A different quote")]
        second = self.send([*prior, self.question, call, result], turn)
        self.assertEqual(first[2].content, ["Hi"])
        self.assertEqual(first, second[:-2])
        self.assertEqual(second[-2:], [call, result])
        self.store.recall.assert_called_once()

    def test_prior_tool_call_and_result_survive(self):
        call = AIMessage(content=[thinking()], tool_calls=[{"name": "lookup", "args": {}, "id": "c"}])
        result = ToolMessage(content="Ready", tool_call_id="c")
        sent = self.send([HumanMessage(content="Check"), call, result, AIMessage(content="OK"), self.question])
        self.assertEqual(sent[2].tool_calls, call.tool_calls)
        self.assertFalse(sent[2].content)
        self.assertEqual(sent[3], result)

    def test_other_models_keep_their_history(self):
        self.model = GenericFakeChatModel(messages=iter(()))
        history = [HumanMessage(content="Hello"), AIMessage(content=[thinking(), "Hi"]), self.question]
        self.assertEqual(self.send(history)[1:], history)

    def test_user_data_and_unrelated_reasoning_are_unchanged(self):
        human = HumanMessage(content=[{"type": "text", "text": "thinking"}])
        answer = AIMessage(content=[{"type": "reasoning", "reasoning": "example"}, "OK"],
                           response_metadata={"model_provider": "other"})
        self.assertEqual(self.send([human, answer, self.question])[1:], [human, answer, self.question])


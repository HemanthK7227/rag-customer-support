"""Customer support chat agent: retrieves grounded context, answers with
citations, keeps conversation memory, and escalates when confidence is low
or the model can't ground an answer in retrieved context."""
import logging

from openai import APIError, OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import Config
from .retriever import Retriever

logger = logging.getLogger("rag_support.agent")

SYSTEM_PROMPT = """You are a customer support agent. You will be given
retrieved context chunks from the knowledge base and the conversation
history. Answer ONLY using the provided context. Cite the source file for
each claim like [source: filename]. If the context does not contain a clear
answer, say you don't know and recommend escalating to a human agent —
never guess."""

MAX_HISTORY_TURNS = 20  # user+assistant messages kept, not full conversations


class SupportAgent:
    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(api_key=config.openai_api_key)
        self.retriever = Retriever(
            client=self.client,
            embedding_model=config.embedding_model,
            persist_dir=config.persist_dir,
            collection_name=config.collection_name,
        )
        self.history: list[dict] = []

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(APIError),
        reraise=True,
    )
    def _call_model(self, messages: list[dict]) -> str:
        response = self.client.chat.completions.create(model=self.config.openai_model, messages=messages)
        return response.choices[0].message.content

    def ask(self, user_message: str) -> dict:
        if not user_message or not user_message.strip():
            raise ValueError("user_message must be non-empty")

        hits = self.retriever.retrieve(user_message)
        top_score = hits[0]["score"] if hits else 0.0

        if not hits or top_score < self.config.escalation_threshold:
            logger.info("Escalating (top_score=%.3f < threshold=%.3f)",
                        top_score, self.config.escalation_threshold)
            answer = (
                "I don't have enough information in the knowledge base to answer "
                "that confidently. I'm escalating this to a human support agent."
            )
            self._record(user_message, answer)
            return {"answer": answer, "escalated": True, "sources": []}

        context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *self.history,
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {user_message}"},
        ]

        try:
            answer = self._call_model(messages)
        except APIError as exc:
            logger.error("Model call failed after retries: %s", exc)
            answer = "I'm having trouble reaching the assistant right now — please try again shortly."
            self._record(user_message, answer)
            return {"answer": answer, "escalated": True, "sources": []}

        self._record(user_message, answer)
        return {
            "answer": answer,
            "escalated": False,
            "sources": sorted({h["source"] for h in hits}),
        }

    def _record(self, user_message: str, answer: str):
        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": answer})
        self.history = self.history[-MAX_HISTORY_TURNS:]

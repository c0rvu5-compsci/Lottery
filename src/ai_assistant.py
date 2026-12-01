"""LangChain + OpenAI integration. API calls occur only after a user action."""

from __future__ import annotations

from importlib import import_module
from typing import Any


def _model(api_key: str, model_name: str = "gpt-4o-mini") -> Any:
    ChatOpenAI = import_module("langchain_openai").ChatOpenAI
    return ChatOpenAI(model=model_name, temperature=0.2, api_key=api_key)


def ask_data_question(
    question: str, context: str, api_key: str, model_name: str = "gpt-4o-mini"
) -> str:
    ChatPromptTemplate = import_module("langchain_core.prompts").ChatPromptTemplate
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are a careful data-science assistant reviewing a Powerball historical-data project. "
                    "Use only the supplied project context for factual claims. Distinguish statistical association "
                    "from causation. Do not claim lottery numbers are predictable. Explain uncertainty and limitations. "
                    "If context is insufficient, say so. Give concise, structured answers."
                ),
            ),
            (
                "human",
                "Project results and data context:\n{context}\n\nUser question:\n{question}",
            ),
        ]
    )
    chain = prompt | _model(api_key, model_name)
    return str(chain.invoke({"context": context, "question": question}).content)


def review_decision(
    decision: str,
    prompt_text: str,
    evidence: str,
    api_key: str,
    model_name: str = "gpt-4o-mini",
) -> str:
    ChatPromptTemplate = import_module("langchain_core.prompts").ChatPromptTemplate
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are a critical data-science reviewer. Assess the proposed decision, do not just agree with it. "
                    "Identify assumptions, risks, alternatives, and what evidence would justify acceptance, modification, "
                    "or rejection. Do not invent dataset facts. End with a suggested disposition: ACCEPT, MODIFY, or REJECT."
                ),
            ),
            (
                "human",
                (
                    "Decision: {decision}\nPrompt used: {prompt_text}\nObserved evidence: {evidence}\n"
                    "Evaluate whether this is methodologically sound for this Powerball dataset."
                ),
            ),
        ]
    )
    return str(
        (prompt | _model(api_key, model_name))
        .invoke(
            {"decision": decision, "prompt_text": prompt_text, "evidence": evidence}
        )
        .content
    )


DECISION_PROMPTS = {
    "Missing-value strategy": (
        "The dataset has missing values in Multiplier and double_play_winning_numbers. "
        "Recommend a defensible handling strategy without deleting otherwise valid main-draw records."
    ),
    "Anomaly detection": (
        "Recommend a transparent method for flagging unusual white-ball sums. Explain why a flagged value "
        "should be investigated rather than automatically removed."
    ),
    "Statistical test selection": (
        "Evaluate whether a chi-square goodness-of-fit test is appropriate for current-era white-ball and "
        "Powerball frequency counts. State assumptions and limitations."
    ),
    "Machine-learning design": (
        "Evaluate a chronological number-level classification setup using only prior-draw rolling frequency, "
        "historical frequency, and gap features. Identify leakage risks and suitable metrics."
    ),
}

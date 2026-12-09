"""LangChain model boundary for AnswerFinder."""

from langchain_core.messages import HumanMessage

from oqm_verifier.rag.openai_api_key_access import ensure_openai_api_key


def create_answer_model(model: str):
    if not ensure_openai_api_key():
        raise RuntimeError("OpenAI API key is unavailable in the environment or macOS Keychain.")
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise RuntimeError("The LangChain OpenAI adapter is required for AnswerFinder.") from exc
    return ChatOpenAI(
        model=model, use_responses_api=True, output_version="responses/v1", store=False
    )


def invoke_answer_model(
    client, *, instructions: str, content: str, response_format: dict, max_output_tokens: int
):
    return client.invoke(
        [HumanMessage(content=content)],
        instructions=instructions,
        text=response_format,
        max_output_tokens=max_output_tokens,
    )

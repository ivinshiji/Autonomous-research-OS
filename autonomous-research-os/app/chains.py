"""
All structured-output Pydantic schemas and the LangChain "chains" (prompt |
structured_llm) that the graph nodes call into.

Every LLM call that needs a machine-checkable verdict (routing, relevance
grading, hallucination grading) uses `.with_structured_output(PydanticModel)`
so we never depend on regex-parsing free text out of the model.
"""
from __future__ import annotations

from typing import Literal, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from app.config import settings


# --------------------------------------------------------------------------- #
# LLM factory
# --------------------------------------------------------------------------- #
def get_llm(temperature: float = 0.0):
    """Return a chat model instance based on LLM_PROVIDER, so every chain in
    this module stays provider-agnostic."""
    provider = settings.llm_provider

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        if not settings.openai_api_key:
            raise EnvironmentError("OPENAI_API_KEY is not set but LLM_PROVIDER=openai")
        return ChatOpenAI(model=settings.openai_chat_model, temperature=temperature, api_key=settings.openai_api_key)

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not settings.google_api_key:
            raise EnvironmentError("GOOGLE_API_KEY is not set but LLM_PROVIDER=google")
        return ChatGoogleGenerativeAI(
            model=settings.google_chat_model, temperature=temperature, google_api_key=settings.google_api_key
        )

    if provider == "groq":
        from langchain_groq import ChatGroq

        if not settings.groq_api_key:
            raise EnvironmentError("GROQ_API_KEY is not set but LLM_PROVIDER=groq")
        return ChatGroq(model=settings.groq_chat_model, temperature=temperature, api_key=settings.groq_api_key)

    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")


def get_embeddings():
    """Return the embeddings model selected by EMBEDDING_PROVIDER.

    Default is "local": a Sentence-Transformers model (all-MiniLM-L6-v2) run on
    the CPU. It is free, needs no API key, and pairs well with Groq, which does
    not serve an embeddings endpoint.
    """
    provider = settings.embedding_provider

    if provider == "local":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:  # older installs
            from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name=settings.local_embedding_model,
            encode_kwargs={"normalize_embeddings": True},
        )

    if provider == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        if not settings.google_api_key:
            raise EnvironmentError("GOOGLE_API_KEY is required when EMBEDDING_PROVIDER=google")
        return GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=settings.google_api_key)

    from langchain_openai import OpenAIEmbeddings

    if not settings.openai_api_key:
        raise EnvironmentError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai")
    return OpenAIEmbeddings(model=settings.openai_embedding_model, api_key=settings.openai_api_key)


# --------------------------------------------------------------------------- #
# 1. Router
# --------------------------------------------------------------------------- #
class RouteQuery(BaseModel):
    """Route a user query to the most relevant retrieval strategy."""

    datasource: Literal["vectorstore", "summarize", "web_search"] = Field(
        ...,
        description=(
            "Given the user question, choose 'vectorstore' for targeted semantic "
            "lookups against indexed paper chunks (methods, results, specific claims), "
            "'summarize' for high-level whole-paper or multi-paper summarization requests, "
            "or 'web_search' when the question needs external/background academic "
            "knowledge not expected to be inside the indexed papers."
        ),
    )
    reasoning: str = Field(..., description="One-sentence justification for the chosen route.")


_ROUTER_SYSTEM = """You are an expert query router for an academic research assistant.

You have three destinations:
1. vectorstore  - the user wants a specific fact, method detail, result, or claim
                   that is almost certainly inside the indexed research papers.
2. summarize    - the user wants a high-level summary, abstract, TL;DR, or synthesis
                   across one or more whole papers.
3. web_search   - the user needs external/background knowledge (definitions of prior
                   work, related papers not in the index, recent developments) that
                   the indexed papers are unlikely to contain.

Pick exactly one destination."""

_router_prompt = ChatPromptTemplate.from_messages(
    [("system", _ROUTER_SYSTEM), ("human", "User question: {question}")]
)


def build_router_chain():
    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(RouteQuery)
    return _router_prompt | structured_llm


# --------------------------------------------------------------------------- #
# 2. Retrieval / Document Relevance Grader
# --------------------------------------------------------------------------- #
class GradeDocuments(BaseModel):
    """Binary relevance grade for a retrieved document chunk."""

    binary_score: Literal["yes", "no"] = Field(
        ..., description="Is the document relevant to the question? 'yes' or 'no'."
    )
    rationale: str = Field(..., description="Brief rationale for the grade.")


_GRADER_SYSTEM = """You are a strict relevance grader for a Retrieval-Augmented Generation
system used for academic paper analysis.

Given a retrieved document chunk and a user question, decide whether the chunk
contains information that is genuinely relevant/useful for answering the question.

Grade 'yes' only if the chunk directly helps answer the question (contains the fact,
method, result, definition, or reasoning needed). Grade 'no' if it is off-topic, only
superficially/lexically similar, or too generic to help.

This is a strict filter meant to remove noisy retrievals -- err toward 'no' on
borderline chunks."""

_grader_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _GRADER_SYSTEM),
        ("human", "Retrieved chunk:\n\n{document}\n\nUser question: {question}"),
    ]
)


def build_retrieval_grader_chain():
    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(GradeDocuments)
    return _grader_prompt | structured_llm


# --------------------------------------------------------------------------- #
# 3. Query Rewriter
# --------------------------------------------------------------------------- #
_REWRITER_SYSTEM = """You are a query re-writer that converts an input question into a
better version optimized for semantic vector-store retrieval over academic research
papers.

Rewrite the question using precise, formal academic terminology (e.g. domain-specific
vocabulary, canonical method/metric names, standard phrasing found in papers) while
preserving the original intent exactly. Do not add new claims. Return only the
rewritten question, with no preamble."""

_rewriter_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _REWRITER_SYSTEM),
        (
            "human",
            "Original question:\n{question}\n\n"
            "Here is why the previous retrieval attempt likely failed: {failure_reason}\n\n"
            "Produce an improved, semantically-optimized re-write.",
        ),
    ]
)


def build_rewriter_chain():
    llm = get_llm(temperature=0.0)
    return _rewriter_prompt | llm | StrOutputParser()


# --------------------------------------------------------------------------- #
# 4. Answer Generation (with citations)
# --------------------------------------------------------------------------- #
_GENERATION_SYSTEM = """You are an expert research assistant answering questions strictly
from the provided context, which consists of chunks extracted from academic papers
(each tagged with a [source: <id>] marker).

Rules:
- Answer ONLY using facts present in the context. Never use outside/world knowledge
  unless a chunk is explicitly marked [source: web_search].
- Every substantive claim in your answer MUST be followed by an inline citation
  referencing the chunk's source tag, e.g. "... improves F1 by 4 points [source: paper_p12_c3]."
- If the context is insufficient to answer, say so explicitly instead of guessing.
- Be precise, technical, and concise. Prefer bullet points for multi-part answers."""

_generation_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _GENERATION_SYSTEM),
        ("human", "Context:\n{context}\n\nQuestion: {question}\n\nAnswer with inline citations:"),
    ]
)


def build_generation_chain():
    llm = get_llm(temperature=0.1)
    return _generation_prompt | llm | StrOutputParser()


# --------------------------------------------------------------------------- #
# 5. Summarization chain (for the 'summarize' route)
# --------------------------------------------------------------------------- #
_SUMMARY_SYSTEM = """You are an expert research assistant producing a high-level summary
of one or more academic papers from the provided context chunks.

Structure the summary as:
1. Core problem / motivation
2. Proposed method (high level)
3. Key results
4. Limitations (if mentioned in context)

Cite chunk sources inline as [source: <id>] for each major claim."""

_summary_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _SUMMARY_SYSTEM),
        ("human", "Context:\n{context}\n\nSummarization request: {question}"),
    ]
)


def build_summary_chain():
    llm = get_llm(temperature=0.2)
    return _summary_prompt | llm | StrOutputParser()


# --------------------------------------------------------------------------- #
# 6. Hallucination Grader
# --------------------------------------------------------------------------- #
class GradeHallucinations(BaseModel):
    """Binary grade for whether a generation is grounded in the given context."""

    binary_score: Literal["yes", "no"] = Field(
        ..., description="'yes' if the generation is fully grounded in / supported by the context, else 'no'."
    )
    unsupported_claims: Optional[str] = Field(
        default=None, description="If binary_score is 'no', list the specific unsupported claim(s)."
    )


_HALLUCINATION_SYSTEM = """You are a strict fact-checking grader.

You will be given a set of retrieved context chunks and an LLM-generated answer.
Determine whether the answer is fully grounded in the context, i.e. every factual
claim in the answer is either directly stated or reasonably entailed by the context.

Grade 'no' if the answer contains any claim, number, or attribution that cannot be
traced back to the context (a hallucination), even if it sounds plausible."""

_hallucination_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _HALLUCINATION_SYSTEM),
        ("human", "Context:\n{context}\n\nGenerated answer:\n{generation}"),
    ]
)


def build_hallucination_grader_chain():
    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(GradeHallucinations)
    return _hallucination_prompt | structured_llm


# --------------------------------------------------------------------------- #
# 7. Answer Usefulness Grader (does the generation actually answer the question?)
# --------------------------------------------------------------------------- #
class GradeAnswer(BaseModel):
    """Binary grade for whether an answer actually resolves the user's question."""

    binary_score: Literal["yes", "no"] = Field(
        ..., description="'yes' if the answer resolves the question, else 'no'."
    )


_ANSWER_GRADER_SYSTEM = """You are a grader assessing whether an answer sufficiently
resolves the user's question. Grade 'yes' if it does, 'no' if the answer is off-topic,
incomplete, or evasive."""

_answer_grader_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _ANSWER_GRADER_SYSTEM),
        ("human", "Question:\n{question}\n\nAnswer:\n{generation}"),
    ]
)


def build_answer_grader_chain():
    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(GradeAnswer)
    return _answer_grader_prompt | structured_llm

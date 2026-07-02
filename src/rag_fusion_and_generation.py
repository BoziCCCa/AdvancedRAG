from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import LLM_MODEL

llm = ChatOpenAI(model=LLM_MODEL, temperature=0)

multi_query_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Generate multiple search queries to retrieve relevant board game rule passages."),
    ("user", (
        "Generate exactly 4 different search queries for retrieving board game rule passages "
        "that answer the following question. Output one query per line, no numbering.\n\n"
        "Question: {question}"
    )),
])

map_prompt = ChatPromptTemplate.from_messages([
    ("system", "You extract relevant information from board game rule passages."),
    ("user", (
        "From the context below, extract only the information relevant to answering this question.\n\n"
        "Question: {question}\n\nContext:\n{context}"
    )),
])

generate_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a board game rules expert. Answer the question based solely on the provided context. "
        "If the context does not contain enough information, say so clearly."
    )),
    ("user", "Question: {question}\n\nContext:\n{context}\n\nAnswer:"),
])

multi_query_chain = multi_query_prompt | llm | StrOutputParser()
map_chain = map_prompt | llm | StrOutputParser()
generate_chain = generate_prompt | llm | StrOutputParser()


def matches_to_docs(matches) -> list[str]:
    return [
        m.metadata.get("page_content", "")
        for m in matches
        if m.metadata.get("page_content")
    ]


def rag_fusion_pipeline(index, question: str) -> str:
    from retrieval_and_ranking import split_queries, ragfusion_retrieve

    queries_text = multi_query_chain.invoke({"question": question})
    queries = split_queries(queries_text) or [question]

    matches = ragfusion_retrieve(index, queries)
    docs = matches_to_docs(matches)

    if not docs:
        return "I couldn't find relevant information about this topic in the available rulebooks."

    summaries = [
        map_chain.invoke({"question": question, "context": doc}) for doc in docs[:5]
    ]
    return generate_chain.invoke({"question": question, "context": "\n\n".join(summaries)})

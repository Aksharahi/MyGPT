import asyncio
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

#phi from ollama
llm = ChatOllama(
    model="phi",      
    temperature=0.2
)

#summary chain
prompt_summary = ChatPromptTemplate.from_messages([
    ("system", "Summarize the text in 3–4 lines."),
    ("human", "{text}")
])
summary_chain = prompt_summary | llm

#keyword chain
prompt_keywords = ChatPromptTemplate.from_messages([
    ("system", "Extract 5 important keywords from the text."),
    ("human", "{text}")
])
keywords_chain = prompt_keywords | llm

#parallel run
async def run_parallel(text):
    t1 = summary_chain.ainvoke({"text": text})
    t2 = keywords_chain.ainvoke({"text": text})

    summary, keywords = await asyncio.gather(t1, t2)

    return {
        "summary": summary.content,
        "keywords": keywords.content
    }

if __name__ == "__main__":
    print("Enter text to analyze (summary + keywords):\n")
    user_text = input("> ")

    result = asyncio.run(run_parallel(user_text))

    print("\n=== STUDY DESCRIPTION ===")
    print(result["summary"])

    print("\n=== KEYWORDS ===")
    print(result["keywords"])

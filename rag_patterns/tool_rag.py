"""
RAG with Tool Use (Retrieval + External Tools)
"""
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.llms import OpenAI
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.tools import Tool

# Example setup
docs = ["Quantum computing is a type of computation..."]
vectorstore = FAISS.from_texts(docs, OpenAIEmbeddings())
retriever = vectorstore.as_retriever()
llm = OpenAI()

def calculator_tool(input):
    # Dummy calculator tool
    return str(eval(input))

calc = Tool(
    name="Calculator",
    func=calculator_tool,
    description="Useful for math questions."
)

rag_chain = RetrievalQAWithSourcesChain.from_chain_type(llm=llm, retriever=retriever, tools=[calc])

query = "What is 2+2?"
result = rag_chain({"question": query})
print(result["answer"])

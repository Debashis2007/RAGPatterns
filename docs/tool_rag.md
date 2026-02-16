# RAG with Tool Use

**Description:**
Combine retrieval with external tool calls (e.g., calculators, APIs) before generation.

**Use Case:**
Questions requiring both knowledge and computation/tool use.

**Code Example:**
```python
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.llms import OpenAI
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.tools import Tool

def calculator_tool(input):
    return str(eval(input))

calc = Tool(
    name="Calculator",
    func=calculator_tool,
    description="Useful for math questions."
)
docs = ["Quantum computing is a type of computation..."]
vectorstore = FAISS.from_texts(docs, OpenAIEmbeddings())
retriever = vectorstore.as_retriever()
llm = OpenAI()
rag_chain = RetrievalQAWithSourcesChain.from_chain_type(llm=llm, retriever=retriever, tools=[calc])
query = "What is 2+2?"
result = rag_chain({"question": query})
print(result["answer"])
```

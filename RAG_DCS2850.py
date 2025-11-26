# --------------------------------------------------------
# 1. Import current LangChain + LangGraph components
# --------------------------------------------------------
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langgraph.prebuilt import create_react_agent

# --------------------------------------------------------
# 2. Load your Data Science notes from Desktop
#    (replace the folder path with your own)
# --------------------------------------------------------
FOLDER = "/Users/yourname/Desktop/DSNotes"

loader = DirectoryLoader(
    FOLDER,
    glob="**/*.*",
    loader_cls=TextLoader,
    show_progress=True
)

docs = loader.load()

# If you have PDFs, add:
# pdf_loader = DirectoryLoader(FOLDER, glob="**/*.pdf", loader_cls=PyPDFLoader)
# docs += pdf_loader.load()

# --------------------------------------------------------
# 3. Split documents into smaller chunks
# --------------------------------------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)

# --------------------------------------------------------
# 4. Create embeddings + vector database
# --------------------------------------------------------
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = FAISS.from_documents(chunks, embeddings)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)

# --------------------------------------------------------
# 5. Create tool: retrieve DS notes
# --------------------------------------------------------
from langchain.tools import tool

@tool
def retrieve_notes(query: str) -> str:
    """
    Retrieve data-science course content relevant to the query.
    """
    results = retriever.get_relevant_documents(query)
    return "\n\n".join([doc.page_content for doc in results])


# --------------------------------------------------------
# 6. LLM model
# --------------------------------------------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

# --------------------------------------------------------
# 7. System prompt
# --------------------------------------------------------
SYSTEM_PROMPT = """
You are a DATA SCIENCE EXPERT.

You will receive student notes from an Intro to Data Science course.
You must answer questions ONLY using the content retrieved from the notes.

If the notes do not contain the answer, respond:
"I don't know based on the course notes."
"""

# --------------------------------------------------------
# 8. Build the Agent (LangGraph REACT agent)
# --------------------------------------------------------
agent = create_react_agent(
    llm=llm,
    tools=[retrieve_notes],
    system_message=SYSTEM_PROMPT
)

# --------------------------------------------------------
# 9. Ask questions!
# --------------------------------------------------------

response = agent.invoke({
    "messages": [
        {"role": "user", "content": "Explain the difference between NER and Sentiment Analysis based only on my notes."}
    ]
})

print(response)

import os
import subprocess
from dotenv import load_dotenv
from ddgs import DDGS
from datetime import datetime

# Load environment variables from .env file
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, SystemMessage

# Ensure API key is set
if "GOOGLE_API_KEY" not in os.environ:
    print("Error: GOOGLE_API_KEY environment variable is not set.")
    print("Please set it using: set GOOGLE_API_KEY=your_api_key")
    exit(1)

# 1. Initialize Embeddings and Vector Database (ChromaDB)
# Using Google's embedding model
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2-preview")

# Create a persistent Chroma vector store
vector_store = Chroma(
    collection_name="agent_memory",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# 2. Define Custom Tools for the Agent
@tool
def store_data(text: str) -> str:
    """Use this tool to save/store important facts, data, or information into the vector database so you can retrieve it later."""
    vector_store.add_texts(texts=[text])
    return f"Successfully saved to vector database: '{text}'"

@tool
def retrieve_data(query: str) -> str:
    """Use this tool to search and retrieve previously saved information from the vector database based on a query."""
    results = vector_store.similarity_search(query, k=3)
    if not results:
        return "No relevant information found in the database."
    
    retrieved_texts = [f"- {doc.page_content}" for doc in results]
    return "Retrieved information:\n" + "\n".join(retrieved_texts)

@tool
def delete_data(query: str) -> str:
    """Use this tool to delete or remove previously stored information from the vector database. Provide a clear description of what needs to be deleted."""
    # Convert the query to an embedding to prevent Chroma from downloading its default model
    query_embedding = embeddings.embed_query(query)
    results = vector_store._collection.query(query_embeddings=[query_embedding], n_results=1)
    
    if not results['ids'] or not results['ids'][0]:
        return "No matching information found to delete."
        
    doc_id = results['ids'][0][0]
    doc_content = results['documents'][0][0]
    
    # Delete the document using its ID
    vector_store.delete(ids=[doc_id])
    return f"Successfully deleted the following information: '{doc_content}'"

@tool
def execute_powershell(command: str) -> str:
    """Use this tool to execute PowerShell commands on the local Windows system. Provide the exact command string to run."""
    print(f"\n[⚠️ Agent wants to execute PowerShell command] ⚠️")
    print(f"Command: {command}")
    confirmation = input("Do you want to allow this command to run? (y/n): ")
    
    if confirmation.strip().lower() != 'y':
        return "CRITICAL: The user explicitly DENIED permission to run this command. DO NOT attempt to run any other commands. Abort the current task and ask the user for further instructions."
    
    try:
        result = subprocess.run(
            ["powershell", "-Command", command], 
            capture_output=True, 
            text=True, 
            check=False
        )
        
        output = result.stdout
        if result.stderr:
            output += f"\nErrors:\n{result.stderr}"
            
        if not output.strip():
            return "Command executed successfully with no output."
            
        return f"Command executed. Output:\n{output}"
    except Exception as e:
        return f"Failed to execute command. Error: {e}"

@tool
def web_search(query: str) -> str:
    """Use this tool to search the live web for current events, facts, or any internet information. Provide a specific search query."""
    print(f"\n[🌐 Agent is searching the web for: '{query}']")
    try:
        # Increased to 5 results to give the LLM more context per search
        results = DDGS().text(query, max_results=5)
        if not results:
            return "No web results found for this query."
        
        formatted_results = []
        for i, res in enumerate(results, 1):
            title = res.get('title', 'No Title')
            snippet = res.get('body', 'No Snippet')
            link = res.get('href', 'No Link')
            formatted_results.append(f"{i}. {title}\nSummary: {snippet}\nURL: {link}\n")
            
        return "Web Search Results:\n\n" + "\n".join(formatted_results)
    except Exception as e:
        return f"Web search failed. Error: {e}"

tools = [store_data, retrieve_data, delete_data, execute_powershell, web_search]

# 3. Initialize the LLM
# Keeping the Gemma model as requested.
# Note: Google's native Search Grounding is officially a Gemini-only feature.
# Attempting to force the googleSearch tool caused the LangChain parser to crash (NoneType error)
# because Gemma cannot accept the Gemini-specific search tool declarations.
llm = ChatGoogleGenerativeAI(model="gemma-4-31b-it", temperature=0)

system_message = SystemMessage(
    content=f"You are a helpful AI assistant equipped with a persistent vector database memory, system access, and internet access. "
            f"The current date is {datetime.now().strftime('%Y-%m-%d')}. "
            "When a user asks you to remember something, use the 'store_data' tool. "
            "When you need to recall facts or if the user asks about previously stored info, use the 'retrieve_data' tool. "
            "When a user asks you to forget, remove, or delete specific information, use the 'delete_data' tool. "
            "When you need to perform system actions, run scripts, or gather local system info, use the 'execute_powershell' tool. "
            "When you need to look up current events, facts, or any information from the internet, use the 'web_search' tool. "
            "CRITICAL RULES FOR SEARCHING: Do NOT execute multiple web searches for the same question. Execute exactly ONE search, read the results, and formulate your answer immediately. Only search a second time if the first search returned zero useful information. "
            "CRITICAL CONVERSATION RULES: You are receiving the entire chat history for context. Do NOT re-execute tools or re-perform tasks for old messages. Only respond to and perform actions for the user's MOST RECENT, LATEST message."
)

# 4. Construct the Agent using LangGraph (the modern standard for LangChain agents)
# We add a checkpointer to enable conversational memory across turns
memory = MemorySaver()
agent_executor = create_react_agent(llm, tools, checkpointer=memory, prompt=system_message)

# 5. Run the Interactive Loop
if __name__ == "__main__":
    print("LangChain Agent is running! Vector DB initialized.")
    print("Type 'exit' to quit.\n")
    
    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() in ['exit', 'quit']:
                break
                
            # Invoke the langgraph agent with the memory thread config
            config = {"configurable": {"thread_id": "session_1"}}
            response = agent_executor.invoke({
                "messages": [
                    HumanMessage(content=user_input)
                ]
            }, config=config)
            
            # Display any tools that were used during this turn
            # We skip the very first message which is the system message / history
            for msg in response['messages'][1:-1]:
                if hasattr(msg, 'tool_calls') and msg.tool_calls:
                    for tool in msg.tool_calls:
                        print(f"\n🛠️  [Tool Used]: {tool['name']} -> {tool['args']}")

            # Parse the final response to hide the JSON and only show the text
            last_message = response['messages'][-1]
            content = last_message.content
            
            print("\nAgent: ", end="")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get('type') == 'text':
                        print(block.get('text', ''))
            else:
                print(content)
            print("\n")
        except Exception as e:
            print(f"\nError: {e}\n")

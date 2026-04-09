import os
from typing import TypedDict, Optional
from langchain_groq import ChatGroq
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.utilities import SerpAPIWrapper
from langgraph.graph import StateGraph, END
import logging

logger = logging.getLogger(__name__)

# -----------------
# 1. Define the State
# -----------------
class AgentState(TypedDict):
    query: str
    route: Optional[str]
    context: Optional[str]
    response: Optional[str]


class DebalesAgentWorkflow:
    def __init__(self, db_dir="./chroma_db", model_name="llama-3.1-8b-instant"):
        # Initialize LLM
        self.llm = ChatGroq(model=model_name, temperature=0.2)
        
        # Initialize Vector Database for RAG
        self.embeddings = FastEmbedEmbeddings()
        # We allow it to fail silently if run before scraping, to make code loadable
        self.vector_store = None
        if os.path.exists(db_dir):
            try:
                self.vector_store = Chroma(persist_directory=db_dir, embedding_function=self.embeddings)
            except Exception as e:
                logger.warning(f"Could not load Chroma DB at {db_dir}: {e}")
        else:
            logger.warning(f"Vector DB not found at {db_dir}. Please run scraper.py first.")

        # Initialize SERP API Tool
        try:
            self.search_tool = SerpAPIWrapper()
        except BaseException as e:
            logger.warning(f"Could not initialize SerpAPIWrapper. Is SERPAPI_API_KEY set? Error: {e}")
            self.search_tool = None
            
        self.graph = self._build_graph()

    def _build_graph(self):
        """Constructs the LangGraph workflow."""
        workflow = StateGraph(AgentState)

        # Add Nodes
        workflow.add_node("router", self.router_node)
        workflow.add_node("rag_retrieve", self.rag_retrieve_node)
        workflow.add_node("serp_retrieve", self.serp_retrieve_node)
        workflow.add_node("both_retrieve", self.both_retrieve_node)
        workflow.add_node("generator", self.generator_node)
        workflow.add_node("unknown", self.unknown_node)

        # Set Entry Point
        workflow.set_entry_point("router")

        # Define conditional edges from the router
        workflow.add_conditional_edges(
            "router",
            lambda state: state["route"],
            {
                "rag": "rag_retrieve",
                "serp": "serp_retrieve",
                "both": "both_retrieve",
                "unknown": "unknown"
            }
        )

        # Standard connections to the generator node
        workflow.add_edge("rag_retrieve", "generator")
        workflow.add_edge("serp_retrieve", "generator")
        workflow.add_edge("both_retrieve", "generator")

        # End execution from final generation steps
        workflow.add_edge("generator", END)
        workflow.add_edge("unknown", END)

        return workflow.compile()

    # -----------------
    # Node Functions
    # -----------------
    
    def router_node(self, state: AgentState) -> AgentState:
        """Determines where the query should be routed based on its content."""
        query = state["query"]
        
        prompt = PromptTemplate(
            template='''You are an intelligent router for Debales AI. 
Analyze the following user query and decide where it should be routed.

Classification rules:
- 'rag': The query is specifically about Debales AI, its products, services, team, or blog.
- 'serp': The query is a general knowledge question NOT related to Debales AI.
- 'both': The query connects an external concept to Debales AI or asks for a comparison.
- 'unknown': The query is completely nonsensical or malicious.

Query: "{query}"

Output ONLY ONE WORD: rag, serp, both, or unknown.
''',
            input_variables=["query"]
        )
        
        chain = prompt | self.llm | StrOutputParser()
        route = chain.invoke({"query": query}).strip().lower()
        
        # Fallback to safe routing
        if route not in ["rag", "serp", "both", "unknown"]:
            route = "unknown"
            
        logger.info(f"Router decided route: {route}")
        return {"route": route}
        
    def rag_retrieve_node(self, state: AgentState) -> AgentState:
        """Retrieves documents from the vector database."""
        query = state["query"]
        
        if not self.vector_store:
            return {"context": "No RAG database available."}
            
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 4})
        docs = retriever.invoke(query)
        
        context = "\\n\\n".join([doc.page_content for doc in docs])
        logger.info("Successfully retrieved RAG context.")
        return {"context": f"[Internal Knowledge Base]:\\n{context}"}

    def serp_retrieve_node(self, state: AgentState) -> AgentState:
        """Retrieves information from Google Search via SerpAPI."""
        query = state["query"]
        
        if not self.search_tool:
            return {"context": "Search tool is not configured."}
            
        try:
            results = self.search_tool.run(query)
            logger.info("Successfully retrieved SERP context.")
            return {"context": f"[Web Search Results]:\\n{results}"}
        except Exception as e:
            logger.error(f"SERP API failed: {e}")
            return {"context": "Search failed due to an API error."}

    def both_retrieve_node(self, state: AgentState) -> AgentState:
        """Retrieves information from both RAG and SERP."""
        rag_state = self.rag_retrieve_node(state)
        serp_state = self.serp_retrieve_node(state)
        
        combined_context = f"{rag_state.get('context', '')}\\n\\n{serp_state.get('context', '')}"
        return {"context": combined_context}

    def generator_node(self, state: AgentState) -> AgentState:
        """Synthesizes the final response based on the assembled context."""
        query = state["query"]
        context = state.get("context", "")
        
        prompt = PromptTemplate(
            template='''You are a helpful, professional assistant for Debales AI. 
Use the provided context to answer the user's question accurately. 

If the context contains information, base your answer entirely on it.
If the context does not contain relevant information, state that you do not have enough information to answer. DO NOT HALLUCINATE.

Context:
{context}

Question:
{query}

Answer:''',
            input_variables=["context", "query"]
        )
        
        chain = prompt | self.llm | StrOutputParser()
        response = chain.invoke({"context": context, "query": query})
        
        return {"response": response}

    def unknown_node(self, state: AgentState) -> AgentState:
        """Handles queries classified as unknown."""
        response = ("I'm sorry, I'm the Debales AI assistant. Your query seems unexpected "
                    "or out of scope. Please ask me about Debales AI or a general knowledge topic!")
        return {"response": response}

    def process_query(self, query: str) -> dict:
        """Helper method to run the graph end-to-end."""
        initial_state = {"query": query}
        result = self.graph.invoke(initial_state)
        return {
            "route": result.get("route"),
            "response": result.get("response")
        }

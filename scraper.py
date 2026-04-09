import os
import logging
from bs4 import BeautifulSoup
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

# Set up logging for better visibility during operations
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Debales AI links (We'll use standard placeholder links for the assignment assuming these exist)
# In reality, you'd want to expand this list to cover all relevant pages.
TARGET_URLS = [
    "https://debales.com/",               # Main homepage
    "https://debales.com/about",          # About page
    "https://debales.com/blog",           # Blog landing
    "https://debales.com/integrations",   # Integrations/Product page
]

DB_DIR = "./chroma_db"

def scrape_and_store():
    """
    Scrapes content from predefined Debales AI URLs, splits it into chunks, 
    and stores the embeddings in a Chroma vector database.
    """
    # Using HuggingFace local embeddings doesn't require an API key
    logger.info(f"Starting to scrape {len(TARGET_URLS)} URLs.")
    
    docs = []
    for url in TARGET_URLS:
        try:
            logger.info(f"Loading content from: {url}")
            loader = WebBaseLoader(url)
            # Use BeautifulSoup to parse text out cleanly
            loader.requests_kwargs = {'verify': False} # Added just in case SSL is finicky locally
            page_docs = loader.load()
            docs.extend(page_docs)
        except Exception as e:
            logger.warning(f"Failed to load {url}: {e}")

    if not docs:
        logger.error("No documents were loaded. Exiting.")
        return

    logger.info("Splitting documents into smaller chunks.")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        length_function=len
    )
    splits = text_splitter.split_documents(docs)
    logger.info(f"Created {len(splits)} text chunks from the scraped pages.")

    logger.info("Initializing FastEmbed Embeddings and Chroma vector store.")
    embeddings = FastEmbedEmbeddings()

    # Create and persist the vector store
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    
    logger.info(f"Successfully saved vector database to {DB_DIR}")

if __name__ == "__main__":
    scrape_and_store()

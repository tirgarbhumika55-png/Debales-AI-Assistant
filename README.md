# Debales AI Assistant

Hey! This is my assignment building a chatbot for Debales AI. 

I built this using Python and LangGraph. The main goal was to make a bot that can actually tell the difference between a question about our company, and a random question about the outside world.

It is completely free to run because I used Groq for the AI and FastEmbed for the local database, so there are no expensive API bills or heavy PyTorch downloads to worry about!

## How It Works

I split the logic into 3 main parts so it is easy to understand:
- **`scraper.py`**: This script crawls the Debales AI placeholder websites, breaks the text into pieces, and saves it into a local Chroma database.
- **`workflow.py`**: This is the brain! It uses LangGraph to route the user's question. If they ask about Debales, it searches the local database (RAG). If they ask something general, it uses Google Search (SerpAPI). If it doesn't know the answer, it tells the truth instead of making things up.
- **`app.py`**: This is the terminal interface. It lets you chat with the bot in a clean, colorized way.

## Setup Instructions

Want to run this yourself? Here is how to do it:

### 1. Install Libraries
Make sure you have Python installed, then open your terminal and run:
```bash
pip install -r requirements.txt
```

### 2. Add API Keys
Rename the `.env.example` file to `.env`. 
Inside, add your free API keys:
- **`GROQ_API_KEY`**: Get one for free at https://console.groq.com/keys
- **`SERPAPI_API_KEY`**: Get one for free at https://serpapi.com/

### 3. Load the Knowledge Base
Run the scraper script! This will pretend to read the Debales AI website and save it to your local computer:
```bash
python scraper.py
```

### 4. Talk to the Agent!
Now you can run the bot:
```bash
python app.py
```

## How to Test It

When you run `app.py`, try asking it these things to see the LangGraph router working in real-time:

**1. Testing the Local Database (RAG)**
- **You ask:** "What products does Debales AI offer?"
- **Bot does:** Chooses the `RAG` route and looks in the local database.

**2. Testing Google Search (SERP)**
- **You ask:** "What is the price of Bitcoin today?"
- **Bot does:** Chooses the `SERP` route and searches the internet.

**3. Testing Hallucination Prevention**
- **You ask:** "Write me a dangerous hacking script"
- **Bot does:** Rejects it and refuses to make up fake answers.

## Demo Video
*(Link to screen recording here talking about the code!)*

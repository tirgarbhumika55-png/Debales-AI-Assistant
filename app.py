import os
import sys
from colorama import init, Fore, Style
from dotenv import load_dotenv

# Suppress verbose Langchain/LangSmith/httpx logs for cleaner CLI
import logging
logging.getLogger("httpx").setLevel(logging.WARNING)

from workflow import DebalesAgentWorkflow

# Initialize colorama
init(autoreset=True)

def print_header():
    header = f"""
{Fore.CYAN}{Style.BRIGHT}==============================================
           DEBALES AI ASSISTANT CLI           
==============================================
{Style.RESET_ALL}"""
    print(header)

def check_env():
    load_dotenv()
    if not os.environ.get("GROQ_API_KEY"):
        print(f"{Fore.RED}Error: GROQ_API_KEY is missing from environment variables.")
        print(f"{Fore.YELLOW}Please create a .env file based on .env.example with your key.")
        sys.exit(1)
        
    if not os.environ.get("SERPAPI_API_KEY"):
        print(f"{Fore.RED}Warning: SERPAPI_API_KEY is missing.")
        print(f"{Fore.YELLOW}General queries (SERP API) might fail or fall back to internal errors.")
        print("-" * 50)

def main():
    check_env()
    print_header()
    
    print(f"{Fore.YELLOW}Loading Agent Workflow...")
    agent = DebalesAgentWorkflow()
    print(f"{Fore.GREEN}Ready! Type 'exit' or 'quit' to close the assistant.\\n")
    
    while True:
        try:
            user_input = input(f"{Fore.CYAN}{Style.BRIGHT}You: {Style.RESET_ALL}")
            
            if user_input.strip().lower() in ["exit", "quit"]:
                print(f"{Fore.MAGENTA}Goodbye!")
                break
                
            if not user_input.strip():
                continue
                
            # Run the agent workflow
            result = agent.process_query(user_input)
            
            # Print the decided routing behavior for transparency (good for demo)
            route = result.get("route")
            print(f"{Fore.YELLOW}[System] Route Selected: {route.upper()}")
            
            # Print final response
            response = result.get("response")
            print(f"\\n{Fore.GREEN}{Style.BRIGHT}Debales AI: {Style.RESET_ALL}{response}\\n")
            
        except KeyboardInterrupt:
            print(f"\\n{Fore.MAGENTA}Goodbye!")
            break
        except Exception as e:
            print(f"{Fore.RED}An error occurred: {e}\\n")

if __name__ == "__main__":
    main()

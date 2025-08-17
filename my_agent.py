from agents.tracing import set_tracing_disabled
from agents import Agent, OpenAIChatCompletionsModel, Runner, function_tool
from openai import AsyncOpenAI
from dotenv import load_dotenv
import os


set_tracing_disabled(True)

# SETUP
load_dotenv()
GOOGLE_KEY = os.getenv("GOOGLE_API_KEY")

client = AsyncOpenAI(
    api_key=GOOGLE_KEY,
base_url="https://generativelanguage.googleapis.com/v1beta/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=client
)

#  TOOLS 
@function_tool
def check_answer(question: str, options: list[str], correct: str) -> str:
    """Check if correct answer is inside options."""
    if correct in options:
        return f"Question: {question}\nOptions: {options}\nCorrect Answer: {correct}"
    else:
        return f"Question: {question}\nOptions: {options}\n'{correct}' not found in options."


#  AGENTS
english_agent = Agent(
    name="EnglishAgent",
    instructions="You are an assistant who only answers questions asked in English.",
    model=model
)

roman_urdu_agent = Agent(
    name="RomanUrduAgent",
    instructions="Tum Roman Urdu main jawab do, English main kabhi nahi.",
    model=model
)

quiz_agent = Agent(
    name="QuizAgent",
    instructions=(
        "You are a quiz agent. "
        "1. Take the question. "
        "2. Suggest 3-4 answer options. "
        "3. Choose the correct answer and call the tool."
    ),
    model=model,
    tools=[check_answer]
)

master_agent = Agent(
    name="MasterAgent",
    instructions=(
        "You are a router agent. "
        "If input is in English -> handoff to EnglishAgent. "
        "If input is in Roman Urdu -> handoff to RomanUrduAgent. "
        "If input looks like a quiz (MCQ, 'options', 'correct answer') -> handoff to QuizAgent."
    ),
    model=model,
)

# QUERY FUNCTION 
def query(input_text: str) -> str:
    """Run query against master agent and return final answer."""
    result = Runner.run_sync(master_agent, input_text)
    return result.final_output


if __name__ == "__main__":
    print("Master Agent Ready! (type 'exit' to quit)\n")
    while True:
        user_input = input("Apna sawal likho: ")
        if user_input.lower() in ["exit", "quit"]:
        
            print("Exiting... Bye!")
            break
        try:
            answer = query(user_input)
            print("\nAgent ka jawab:\n", answer, "\n")
        except Exception as e:
            print("Error:", e)

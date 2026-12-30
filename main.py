import os
from typing import TypedDict
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

# 1. STATE DEFINITION (LangGraph)
# State is an object passed between consecutive steps of the graph
class GraphState(TypedDict):
    topic: str       # Post topic
    draft: str       # Current draft
    feedback: str    # Feedback from the critic
    is_good: bool    # Whether the post passed verification
    iterations: int  # Attempt counter (to prevent an infinite loop)


# Initialize the model via OpenRouter (using the ChatOpenAI client)
llm = ChatOpenAI(
    model="openai/gpt-4o-mini",  # Required OpenRouter format: provider/model-name
    api_key=os.environ.get("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",  # Full OpenRouter API endpoint URL
    temperature=0.7,
    # Optional headers identifying your app in OpenRouter statistics and rankings
    default_headers={
        "HTTP-Referer": "https://twoja-aplikacja.pl",
        "X-Title": "LangGraph LinkedIn Post Generator",
    }
)


# 2. NODE DEFINITIONS (LangChain)
def writer_node(state: GraphState):
    """Generates or revises a post using a simple LangChain chain."""
    print(f"--- WRITING ({state['iterations'] + 1} attempt) ---")

    prompt = ChatPromptTemplate.from_template(
        "Write a short, engaging LinkedIn post about: {topic}.\n"
        "Take into account this feedback from the previous version (if any): {feedback}"
    )
    # Combine the prompt template with the model (LCEL syntax)
    chain = prompt | llm
    response = chain.invoke({
        "topic": state["topic"],
        "feedback": state.get("feedback", "No feedback")
    })

    return {
        "draft": response.content,
        "iterations": state["iterations"] + 1
    }


def critic_node(state: GraphState):
    """Evaluates the generated text for length and emoji usage."""
    print("--- EVALUATION ---")

    prompt = ChatPromptTemplate.from_template(
        "Evaluate the following LinkedIn post. It must be under 300 characters and include emojis.\n"
        "Post: {draft}\n\n"
        "Respond STARTING with the word 'YES' (if it meets the criteria) or 'NO' (if it does not), "
        "followed by a brief justification."
    )
    chain = prompt | llm
    response = chain.invoke({"draft": state["draft"]})
    result = response.content

    # Check if the model's response starts with the word 'YES'
    is_good = result.strip().upper().startswith("YES")
    print(f"Evaluation result: {'ACCEPTED' if is_good else 'NEED IMPROVEMENTS'}")

    return {
        "is_good": is_good,
        "feedback": result
    }


# 3. CONDITIONAL LOGIC (LangGraph)
def should_continue(state: GraphState):
    """Decides whether to end the graph execution or return to text revision."""
    if state["is_good"] or state["iterations"] >= 3:
        return "end"
    return "rewrite"


# 4. GRAPH CONSTRUCTION (LangGraph)

workflow = StateGraph(GraphState)

# Add nodes responsible for writing and evaluating
workflow.add_node("writer", writer_node)
workflow.add_node("critic", critic_node)

# Set the entry point and the edge between the writer and the critic
workflow.set_entry_point("writer")
workflow.add_edge("writer", "critic")

# Add conditional branching (revision loop)
workflow.add_conditional_edges(
    "critic",
    should_continue,
    {
        "rewrite": "writer",  # Go back to writing a new version
        "end": END            # Finish graph execution
    }
)

# Compile the graph into an executable application
app = workflow.compile()

if __name__ == "__main__":
    user_topic = input("Provide a topic for a LinkedIn post: ").strip()

    if not user_topic:
        print(f"Topic is missing.")
    else:
        initial_state = {
            "topic": user_topic,
            "iterations": 0,
            "feedback": ""
        }

        final_state = app.invoke(initial_state)

        print("\n=== FINAL POST ===")
        print(final_state["draft"])

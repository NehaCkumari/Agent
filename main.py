from typing_extensions import TypedDict, Annotated

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from phoenix.otel import register
from openinference.instrumentation.langchain import LangChainInstrumentor

# Register Phoenix tracer (local)
register()
LangChainInstrumentor().instrument()

# 1) Define graph state: a list of chat messages.
class State(TypedDict):
    messages: Annotated[list, add_messages]


# 2) Create an LLM client (change model if needed).
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")


# 3) Define a node: it takes state in, returns state updates out.
def call_llm(state: State) -> dict:
    response = llm.invoke(state["messages"])
    # add_messages will append this AI message into the state's messages list
    return {"messages": [response]}


# 4) Build the graph: START -> call_llm -> END
builder = StateGraph(State)
builder.add_node("call_llm", call_llm)
builder.add_edge(START, "call_llm")
builder.add_edge("call_llm", END)

graph = builder.compile()


if __name__ == "__main__":
    state: State = {"messages": []}

    print("Type 'exit' to stop.\n")

    while True:
        user_text = input("You: ").strip()
        if user_text.lower() in {"exit", "quit"}:
            break

        # add the new user message into the running conversation
        state["messages"].append(HumanMessage(content=user_text))

        # run one step of the graph (START -> call_llm -> END)
        state = graph.invoke(state)

        # print the latest assistant message
        print("Bot:", state["messages"][-1].content)
        print()


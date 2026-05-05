"""
LangGraph Agent for Voice pipeline.

Replaces the raw LLM call with a stateful Graph that can determine
if a tool is needed, run the tool, and then respond.

Nodes:
  1. understand: Checks if tool is needed based on transcript.
  2. tool_call: Executes the required tool (e.g., get date/time).
  3. respond: Streams the final response to the user.
"""

from datetime import datetime
from typing import TypedDict, AsyncGenerator

from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.llm import (
    _build_system_prompt_for_query,
    get_llm_client,
    history_to_messages,
)
from app.logger import get_logger

logger = get_logger(__name__)


class VoiceAgentState(TypedDict):
    """State for the voice agent graph."""
    transcript: str
    history: list[dict]
    language: str
    session_id: str
    needs_tool: bool
    tool_outputs: str | None
    response_tokens: list[str]


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def get_current_datetime() -> str:
    """Returns the current date and time."""
    now = datetime.now()
    return f"Current date and time is {now.strftime('%Y-%m-%d %H:%M:%S')}."


# ---------------------------------------------------------------------------
# Graph Nodes
# ---------------------------------------------------------------------------

async def understand_node(state: VoiceAgentState) -> dict:
    """
    Decide if a tool is needed based on the transcript.
    For this simple implementation, we just use a heuristic to trigger
    the date/time tool if keywords are present.
    """
    transcript = state["transcript"].lower()
    
    # Simple keyword-based routing for our dummy tool
    time_keywords = ["time", "date", "samay", "tarikh", "din", "day", "today"]
    needs_tool = any(word in transcript for word in time_keywords)
    
    logger.debug(
        "understand_node_complete", 
        transcript=state["transcript"], 
        needs_tool=needs_tool
    )
    
    return {"needs_tool": needs_tool}


async def tool_call_node(state: VoiceAgentState) -> dict:
    """
    Execute the required tool. 
    Currently only supports get_current_datetime.
    """
    output = get_current_datetime()
    logger.info("tool_call_executed", tool="get_current_datetime", output=output)
    
    return {"tool_outputs": output}


async def respond_node(state: VoiceAgentState) -> dict:
    """
    This node doesn't do the actual streaming (which is handled by the wrapper),
    but it prepares the final messages. In a typical LangGraph setup, 
    streaming happens by observing the node's LLM calls.
    
    Since we need an `AsyncGenerator[str, None]` for our `stream_from_text` TTS,
    we'll wrap the graph execution differently. 
    This node simply returns the final LLM inputs to be streamed.
    """
    # This node is mostly a placeholder in our specific streaming architecture,
    # because we need to yield tokens directly from the graph runner.
    return {"response_tokens": []}


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------

def build_voice_agent_graph() -> StateGraph:
    """Build and compile the StateGraph."""
    workflow = StateGraph(VoiceAgentState)
    
    workflow.add_node("understand", understand_node)
    workflow.add_node("tool_call", tool_call_node)
    workflow.add_node("respond", respond_node)
    
    # Edges
    workflow.set_entry_point("understand")
    
    def route_tool(state: VoiceAgentState) -> str:
        if state.get("needs_tool"):
            return "tool_call"
        return "respond"
        
    workflow.add_conditional_edges(
        "understand",
        route_tool,
        {
            "tool_call": "tool_call",
            "respond": "respond"
        }
    )
    
    workflow.add_edge("tool_call", "respond")
    workflow.add_edge("respond", END)
    
    return workflow.compile()


# ---------------------------------------------------------------------------
# Graph Runner wrapper
# ---------------------------------------------------------------------------

class VoiceAgentRunner:
    """
    Wraps the LangGraph compiled graph to provide a streaming interface
    compatible with our existing TTS pipeline.
    """
    def __init__(self):
        self.graph = build_voice_agent_graph()
        self.llm_client = get_llm_client()
        
    async def stream_response(
        self,
        transcript: str,
        history: list[dict],
        language_code: str,
        session_id: str,
    ) -> AsyncGenerator[str, None]:
        """
        Run the graph, execute tools if needed, and stream the final LLM response.
        """
        initial_state: VoiceAgentState = {
            "transcript": transcript,
            "history": history,
            "language": language_code,
            "session_id": session_id,
            "needs_tool": False,
            "tool_outputs": None,
            "response_tokens": []
        }
        
        # Run the graph up to the respond node
        # In a full setup, we could stream the graph events, but here we 
        # just run it to collect tool outputs, then stream the final LLM call.
        final_state = await self.graph.ainvoke(initial_state)
        
        # Build the LLM prompt: route to relevant KB section based on query
        prior_messages = history_to_messages(history)

        system_prompt = await _build_system_prompt_for_query(transcript)
        if final_state.get("tool_outputs"):
            system_prompt += f"\n\nContext from tools: {final_state['tool_outputs']}"

        all_messages = (
            [SystemMessage(content=system_prompt)]
            + prior_messages
            + [HumanMessage(content=transcript)]
        )
        
        # Stream via LLMClient — OpenRouter primary, Groq fallback
        async for token in self.llm_client.stream_messages(
            all_messages,
            session_id=session_id,
        ):
            yield token

# Singleton
_agent_runner: VoiceAgentRunner | None = None

def get_agent_runner() -> VoiceAgentRunner:
    global _agent_runner
    if _agent_runner is None:
        _agent_runner = VoiceAgentRunner()
    return _agent_runner

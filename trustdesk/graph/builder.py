"""Wire the nodes into a LangGraph `StateGraph`.

                START
                  |  (chat history?) -> contextualize (resolve follow-up)
                  |
            check_memory --remembered top-graded answer--> answer_from_memory -> END
                  | no match
            route_question
             /          \\
     retrieve_kb      direct_answer -> END
          |
       grade_kb --GOOD--> generate_kb_answer -> END
          | WEAK
       web_search          (skipped when web search is disabled)
          |
       grade_web --GOOD--> generate_web_answer -> END
          | WEAK
   rewrites left? --yes--> rewrite_query -> retrieve_kb  (loop)
          | no
     fallback_answer -> escalate_to_human (ticket for a human engineer) -> END
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from trustdesk.graph.nodes import TrustDeskNodes
from trustdesk.graph.state import GraphState

NODE_NAMES = [
    "contextualize",
    "check_memory",
    "answer_from_memory",
    "route_question",
    "direct_answer",
    "retrieve_kb",
    "grade_kb",
    "generate_kb_answer",
    "web_search",
    "grade_web",
    "generate_web_answer",
    "rewrite_query",
    "fallback_answer",
    "escalate_to_human",
]


def build_graph(nodes: TrustDeskNodes):
    graph = StateGraph(GraphState)
    for name in NODE_NAMES:
        graph.add_node(name, getattr(nodes, name))

    graph.add_conditional_edges(START, nodes.entry, ["contextualize", "check_memory", "route_question"])
    graph.add_conditional_edges("contextualize", nodes.after_contextualize, ["check_memory", "route_question"])
    graph.add_conditional_edges("check_memory", nodes.after_memory, ["answer_from_memory", "route_question"])
    graph.add_conditional_edges("route_question", nodes.after_route, ["retrieve_kb", "direct_answer"])

    graph.add_edge("retrieve_kb", "grade_kb")
    graph.add_conditional_edges(
        "grade_kb",
        nodes.after_grade_kb,
        ["generate_kb_answer", "web_search", "rewrite_query", "fallback_answer"],
    )

    graph.add_edge("web_search", "grade_web")
    graph.add_conditional_edges(
        "grade_web",
        nodes.after_grade_web,
        ["generate_web_answer", "rewrite_query", "fallback_answer"],
    )

    graph.add_edge("rewrite_query", "retrieve_kb")

    graph.add_conditional_edges("fallback_answer", nodes.after_fallback, {"escalate_to_human": "escalate_to_human", "end": END})

    for terminal in ("answer_from_memory", "direct_answer", "generate_kb_answer", "generate_web_answer", "escalate_to_human"):
        graph.add_edge(terminal, END)

    return graph.compile()

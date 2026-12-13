import json
from datetime import datetime
from typing import Annotated

# from json_repair import loads as repair_loads
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from loguru import logger

from agents.rag.agent import RagAgent
from agents.rag.names import RagNames
from agents.rag.prompts import rag_prompt
from api.config.manager import settings
from chats.utils.names import ChatNames

RECURSION_LIMIT = 9


@tool()
async def rag_agent_tool(
    question: str, state: Annotated[dict, InjectedState], config: RunnableConfig
) -> str:
    """
    Call this tool to get RAG Agent working, which will get you the answer from the internal documents.
    The knowledge base contains the internal IT service desk documents of a telecommunications
    company (sourced from SharePoint, in English): runbooks, troubleshooting procedures,
    known-error articles, service catalogue and SLA definitions, escalation matrices, network
    and platform documentation, and tabular Excel data. When asking the question provide as much
    information as possible, so the tool better understands the context.

    Args:
        question (str): Full, self-contained user question for the document knowledge base
            (include systems, services, error codes, and context; English preferred).
        state (InjectedState): Propagated state of the execution process.
        config (RunnableConfig): Configuration for the RAG agent.
    """
    agent = RagAgent(
        settings=settings, model_provider=config["configurable"]["model_provider"]
    )
    try:
        response = await agent.graph.ainvoke(
            {
                "messages": [
                    (
                        "system",
                        rag_prompt.format(
                            DATE_NOW=datetime.today().strftime("%Y-%m-%d")
                        ),
                    ),
                    (
                        "human",
                        f"User question is: `{question}`",
                    ),
                ],
                "user_question": question,
                RagNames.rag_references_key: {},
            },
            RunnableConfig(
                recursion_limit=RECURSION_LIMIT,
                configurable={
                    "model_provider": config["configurable"]["model_provider"],
                },
            ),
        )
        output = json.loads(response["messages"][-1].text)

        # We pop it as we use it only to steer llm output, to avoid irrelevant info
        output.pop("output_analysis", "")

        # Place to store RAG references: state["references"]["RAG"] (filename -> Citation)
        if RagNames.main_references_key in state[ChatNames.references_config_key]:
            for filename, citation in response.get(RagNames.rag_references_key).items():
                state[ChatNames.references_config_key][
                    RagNames.main_references_key
                ].setdefault(filename, citation)
        else:
            state[ChatNames.references_config_key][RagNames.main_references_key] = (
                response.get(RagNames.rag_references_key, {})
            )

        answer = json.dumps(output.get("answer_paragraphs"))

        return f"Answer from RagAgentTool to question: `{question}` - <answer>{answer}</answer>, references are stored in answer JSON."
    except Exception as e:
        logger.error(e)
        return "Error while calling RagAgentTool"

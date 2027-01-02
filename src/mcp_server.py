"""
Lets an AI app, like Claude Desktop, search our documents.

MCP is a standard way to give an AI app new tools. In this code I offer two functions, the app decides when to call them.

How it works
1. Claude Desktop starts this file and keeps it running in the background.
2. It asks which tools we have. It gets the names, the parameters and the docstrings below.
   So the docstrings are for the AI: they are how it knows when to use a tool.
3. When we ask something about GitLab, Claude calls a tool, reads the result and writes the answer.

We only search. Claude does the work of our router and our answer LLM, so no separate LLM requests.

To run: uv run python -m src.mcp_server  (it waits silently for an app, stop it with Ctrl+C)
"""

import io
from typing import Literal

from mcp.server import MCPServer
from mcp.server.mcpserver import Image

from src.chunk import split_by_heading
from src.load import load_chunks, load_page
from src.log import get_logger

logger = get_logger(__name__)

HOW_MANY = 5  # results per search, the same as in answer.py
IMAGE_WIDTH = 1024  # smaller than for our own LLM bc 5 slides have to fit in one message to the app

server = MCPServer("gitlab-documents")


def slide_image(page_id: str) -> Image:
    """The slide as a small JPEG."""
    from src.answer import draw_page  # here and not at the top: see the top of this file

    page = draw_page(page_id).convert("RGB")
    page.thumbnail((IMAGE_WIDTH, IMAGE_WIDTH))  # makes it smaller, keeps the shape
    buffer = io.BytesIO()
    page.save(buffer, format="JPEG")
    return Image(data=buffer.getvalue(), format="jpeg")


@server.tool() # by default takes the docstring as description and the function signature as parameters
def search_documents(question: str, source: Literal["handbook", "slides"]) -> list[str | Image]:
    """Search documents of the company GitLab. Returns the 5 best results, each with its id.

    handbook: how GitLab works inside, such as leave, expenses, hiring, security and engineering rules.
    slides: GitLab's investor presentations, such as revenue, customers, margins and forecasts per quarter.
    If you are not sure which one has the answer, search both, one after the other.

    Slides come as pictures. An id like q2_fy27#11 means page 11 of the deck for Q2 of fiscal year 2027.
    Name the quarter in the question, like "Q2 FY27": then the decks around it get a boost.
    Still check that a slide is from the right quarter.

    Answer only from the results and name the ids you used. If the answer is not there, say so.
    """
    from src import colbert, visual  # here and not at the top: see the top of this file

    logger.info("searching the %s: %s", source, question)
    results = []
    if source == "handbook":
        texts = {chunk.id: chunk.text for chunk in load_chunks()}
        for hit in colbert.search(question, HOW_MANY):
            results.append(f"id: {hit.id}\n\n{texts[hit.id]}")
    else:
        for hit in visual.search(question, HOW_MANY):
            results.append(f"id: {hit.id}")  # the id goes right before its picture
            results.append(slide_image(hit.id))
    return results


@server.tool()
def read_section(chunk_id: str) -> str:
    """Read the whole handbook section that a search result comes from.

    Use this when a result seems cut off. chunk_id is an id from search_documents, like "finance/expenses.md#12".
    Does not work for slides, those are already complete.
    """
    logger.info("reading the section of %s", chunk_id)
    chunks = {chunk.id: chunk for chunk in load_chunks()}
    if chunk_id not in chunks:
        return f"There is no handbook chunk with the id {chunk_id}."

    # I don't send chunk.text because it might have been chunked so I check for all parts of that section
    chunk = chunks[chunk_id]
    wanted = chunk.text.split("\n\n")[0]  # the first line of a chunk, like "Expenses > Travel > Hotels"
    title, markdown = load_page(chunk.doc)
    for headings, text in split_by_heading(markdown):
        path = " > ".join([title, *headings])
        if path == wanted:
            return f"{path}\n\n{text}"
    return f"The section of {chunk_id} was not found."


if __name__ == "__main__":
    server.run()  # talks through stdin and stdout by default

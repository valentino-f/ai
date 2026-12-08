from mcp.server.fastmcp import FastMCP

import tools

mcp = FastMCP("student-helper")

for func in (tools.calculator, tools.date_helper, tools.search_notes):
    mcp.tool()(func)


@mcp.resource("notes://index")
def notes_index() -> str:
    """Список назв усіх доступних нотаток."""
    return tools.list_notes()


@mcp.resource("note://{name}")
def note(name: str) -> str:
    """Повний текст нотатки за її назвою, наприклад note://recursion."""
    return tools.read_note(name)


if __name__ == "__main__":
    mcp.run(transport="stdio")

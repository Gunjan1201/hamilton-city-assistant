# Define the tool in OpenAI's function-calling format.
SEARCH_CITY_WEBSITE = {
    "type": "function",
    "name": "search_city_website",
    "description": (
        "Search official City of Hamilton website content. "
        "Use this tool when a question requires information "
        "from the city's official website."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The information to search for.",
            }
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    "strict": True,
}


# Execute the requested tool.
def run_tool(name, args):
    if name == "search_city_website":
        args["query"]

        # Temporary simulated result.
        return {
            "status": "simulated",
            "message": (
                "This is a simulated search. "
                "No official City of Hamilton website was searched. "
                "No verified information was retrieved."
            ),
        }

    return {
        "status": "error",
        "message": f"No tool named {name}",
    }

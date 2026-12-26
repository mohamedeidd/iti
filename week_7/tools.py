import json , requests
from datetime import datetime
from zoneinfo import ZoneInfo
import ast
import operator
from dotenv import load_dotenv

load_dotenv()

ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg
}




def get_time(timezone:str):
    time = datetime.now(ZoneInfo(timezone))
    return time.strftime("%H:%M:%S")

def evaluate(node):

    if isinstance(node, ast.Constant):
        if type(node.value) in (int, float):
            return node.value

    elif isinstance(node, ast.BinOp):
        op = ALLOWED_OPERATORS.get(type(node.op))

        if op is not None:
            return op(
                evaluate(node.left),
                evaluate(node.right)
            )

    elif isinstance(node, ast.UnaryOp):
        op = ALLOWED_OPERATORS.get(type(node.op))

        if op is not None:
            return op(evaluate(node.operand))

    raise ValueError("Unsupported expression")


def calculate(expression: str):
    try:
        if len(expression) > 500:
            raise ValueError("Expression is too long")

        tree = ast.parse(expression, mode="eval")
        result = evaluate(tree.body)

        return {"result": result}

    except Exception as e:
        return {"error": str(e)}

def push(message):

    token = os.getenv("PUSHOVER_TOKEN")
    user = os.getenv("PUSHOVER_USER")

    # Fallback if credentials are missing
    if not token or not user:
        print("Notification: Demo mode - credentials missing")
        return {"status": "demo"}

    try:
        response = requests.post(
            "https://api.pushover.net/1/messages.json",
            data={
                "token": token,
                "user": user,
                "title": "Emma AI",
                "message": message
            },
            timeout=10
        )

        response.raise_for_status()

        if response.json().get("status") == 1:
            return {"status": "accepted"}

        return {"error": "Notification rejected"}

    except requests.RequestException:
        return {"error": "Notification could not be confirmed"}
    
def record_user_details(email: str, name: str):

    message = (
        f"New contact request\n"
        f"Name: {name}\n"
        f"Email: {email}"
    )

    return push(message)

def record_unknown_question(question: str):

    message = (
        f"Unanswered question\n"
        f"Question: {question}"
    )

    return push(message)


DISPATCH = {
    "get_time": get_time,
    "calculate": calculate,
    "record_user_details": record_user_details,
    "record_unknown_question": record_unknown_question
}


def execute_tool(name, arguments):

    if name not in DISPATCH:
        return f"Error: Unknown tool '{name}'"

    try:
        return DISPATCH[name](**arguments)

    except Exception as e:
        return f"Error: {e}"

tools = [
    {"type":"function",
    "function":{
        "name":"get_time",
        "description":"Get the current local time in a specified IANA timezone.",
        "parameters" :{
            "type":"object",
            "properties":{
                "timezone":{
                    "type" : "string"
                }
            },
            "required":["timezone"]
        }
    }},
    {"type":"function",
    "function":{
        "name":"calculate",
        "description":"Evaluate a mathematical expression and return its result.",
        "parameters" :{
            "type":"object",
            "properties":{
                "expression":{
                    "type" : "string"
                }
            },
            "required":["expression"]
        }
    }},
    {"type":"function",
    "function":{
        "name":"record_user_details",
        "description":"Record the user's name and email and send a push notification after the user agrees to share their contact details.",
        "parameters" :{
            "type":"object",
            "properties":{
                "email":{
                    "type" : "string"
                },
                "name":{
                    "type" :"string"
                }
            },
            "required":["email","name"]
        }
    }},
    {"type":"function",
    "function":{
        "name":"record_unknown_question",
        "description":"Record a user's question when you cannot provide a reliable answer.",
        "parameters" :{
            "type":"object",
            "properties":{
                "question":{
                    "type" : "string"
                }
            },
            "required":["question"]
        }
    }}
]


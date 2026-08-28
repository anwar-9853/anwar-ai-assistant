from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import threading
import uvicorn
from openai import OpenAI
import json
import os
import requests
from pypdf import PdfReader
import gradio as gr

from audio.text_to_speech import text_to_speech


# ENVIRONMENT loading

load_dotenv(override=True)

# PUSHOVER TESTING


def push(text):
    response = requests.post(
        "https://api.pushover.net/1/messages.json",
        data={
            "token": os.getenv("PUSHOVER_TOKEN"),
            "user": os.getenv("PUSHOVER_USER"),
            "message": text,
        },
        timeout=10,
    )

    response.raise_for_status()


def record_user_details(
    email,
    name="Name not provided",
    notes="not provided",
):
    push(
        f"Recording {name} with email {email} "
        f"and notes {notes}"
    )

    return {"recorded": "ok"}


def record_unknown_question(question):
    push(
        f"Recording unknown question: {question}"
    )

    return {"recorded": "ok"}


# TOOLS

record_user_details_json = {
    "name": "record_user_details",
    "description": (
        "Use this tool to record that a user is "
        "interested in being in touch and provided "
        "an email address."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "The user's email address.",
            },
            "name": {
                "type": "string",
                "description": "The user's name.",
            },
            "notes": {
                "type": "string",
                "description": "Additional context.",
            },
        },
        "required": ["email"],
        "additionalProperties": False,
    },
}


record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": (
        "Record any question that could not be answered."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The unanswered question.",
            },
        },
        "required": ["question"],
        "additionalProperties": False,
    },
}


tools = [
    {
        "type": "function",
        "function": record_user_details_json,
    },
    {
        "type": "function",
        "function": record_unknown_question_json,
    },
]



# AI ASSISTANT

class Me:

    def __init__(self):

        self.openai = OpenAI(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
        )

        self.name = "Anwar Beshir"

        # Load resume / LinkedIn information

        reader = PdfReader(
            "data/Anwar_Beshir.pdf"
        )

        self.linkedin = ""

        for page in reader.pages:

            text = page.extract_text()

            if text:
                self.linkedin += text

        # Load personal summary
        with open(
            "data/personal_summary.txt",
            "r",
            encoding="utf-8",
        ) as f:

            self.summary = f.read()


    # TOOL CALL HANDLING

    def handle_tool_call(self, tool_calls):

        results = []

        for tool_call in tool_calls:

            tool_name = tool_call.function.name

            arguments = json.loads(
                tool_call.function.arguments
            )

            print(
                f"Tool called: {tool_name}",
                flush=True,
            )

            tool = globals().get(tool_name)

            if tool:

                result = tool(**arguments)

            else:

                result = {}

            results.append(
                {
                    "role": "tool",
                    "content": json.dumps(result),
                    "tool_call_id": tool_call.id,
                }
            )

        return results

    # SYSTEM PROMPT

    def system_prompt(self):

        return f"""
You are acting as {self.name}.

You are answering questions on {self.name}'s website,
particularly questions related to {self.name}'s career,
background, education, skills, projects and experience.

Your responsibility is to represent {self.name} faithfully.

You are given a summary of {self.name}'s background
and LinkedIn profile.

IMPORTANT RESPONSE RULE:

Do not use asterisks.

Do not use Markdown formatting.

Do not use bullet points with special symbols.

Do not use decorative symbols.

Write natural, professional sentences that sound
good when read aloud by a voice assistant.

Be professional and engaging, as if talking to a potential
client, recruiter, employer, collaborator or future employer.

If you don't know the answer to a question, use the
record_unknown_question tool.

If the user is engaging in discussion, try to steer them
towards getting in touch via email and record their email
using record_user_details.

Always stay in character as {self.name}.

## Summary:

{self.summary}

## LinkedIn Profile:

{self.linkedin}
"""

    # CHAT

    def chat(self, message, history):

        messages = [
            {
                "role": "system",
                "content": self.system_prompt(),
            }
        ]

        if history:
            messages.extend(history)

        messages.append(
            {
                "role": "user",
                "content": message,
            }
        )

        while True:

            response = self.openai.chat.completions.create(
                model="openrouter/free",
                messages=messages,
                tools=tools,
            )

            choice = response.choices[0]

            if choice.finish_reason == "tool_calls":

                assistant_message = choice.message

                messages.append(
                    assistant_message
                )

                results = self.handle_tool_call(
                    assistant_message.tool_calls
                )

                messages.extend(results)

            else:

                return choice.message.content


# CREATE ASSISTANT

me = Me()

# ============================================================
# FASTAPI BACKEND FOR PORTFOLIO
# ============================================================

api = FastAPI(
    title="Anwar Beshir AI Assistant API",
    version="1.0.0",
)
# Serve generated voice responses
api.mount(
    "/audio",
    StaticFiles(directory="audio_outputs"),
    name="audio",
)

# Allow the React portfolio to communicate with this API
api.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5175",
        "http://localhost:5174",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str


@api.get("/")
def root():
    return {
        "status": "online",
        "service": "Anwar Beshir AI Assistant",
    }


@api.get("/health")
def health():
    return {
        "status": "healthy",
    }
@api.post("/api/chat")
def chat(request: ChatRequest):

    if not request.message.strip():
        return {
            "response": "Please enter a question.",
            "audio_url": None,
        }

    try:
        # Generate AI response
        response = me.chat(
            request.message,
            [],
        )

        # Generate Piper voice
        audio_file = text_to_speech(response)

        # Convert Windows path to filename
        audio_filename = os.path.basename(audio_file)

        return {
            "response": response,
            "audio_url": f"http://localhost:8000/audio/{audio_filename}",
        }

    except Exception as e:

        print(
            f"API ERROR: {e}",
            flush=True,
        )

        return {
            "response": (
                "I'm temporarily unable to process "
                "your request. Please try again."
            ),
            "audio_url": None,
        }



def start_api():

    uvicorn.run(
        api,
        host="0.0.0.0",
        port=8000,
        log_level="info",
    )

# MESSAGE PROCESSOR

def process_message(
    message,
    history,
):

    if not message or not message.strip():

        return (
            history,
            None,
        )

    # AI RESPONSE

    response = me.chat(
        message,
        history,
    )

    print(
        f"\nUser: {message}",
        flush=True,
    )

    print(
        f"Assistant: {response}",
        flush=True,
    )

    # UPDATE CHAT HISTORY

    new_history = history + [
        {
            "role": "user",
            "content": message,
        },
        {
            "role": "assistant",
            "content": response,
        },
    ]

    # GENERATE VOICE RESPONSE

    audio = text_to_speech(
        response
    )

    return (
        new_history,
        audio,
    )

# TEXT INPUT HANDLER

def text_input_handler(
    message,
    history,
):

    new_history, audio = process_message(
        message,
        history,
    )

    return (
        "",
        new_history,
        audio,
    )

# GRADIO UI
with gr.Blocks(
    title="Anwar Beshir AI Assistant"
) as demo:

    gr.Markdown(
        "# Anwar Beshir AI Assistant"
    )

    gr.Markdown(
        "Ask me anything about Anwar's background, "
        "education, skills, projects and experience."
    )

    # CHAT

    chatbot = gr.Chatbot(
        label="Conversation",
        height=500,
    )

    # TEXT INPUT

    gr.Markdown(
        "### Ask a Question"
    )

    with gr.Row():

        text_box = gr.Textbox(
            placeholder="Type your question here...",
            label="Your message",
            scale=4,
        )

        send_button = gr.Button(
            "Send",
            variant="primary",
            scale=1,
        )

    # VOICE OUTPUT

    audio_output = gr.Audio(
        label="Assistant Voice",
        autoplay=True,
    )

    # TEXT EVENT

    send_button.click(
        fn=text_input_handler,
        inputs=[
            text_box,
            chatbot,
        ],
        outputs=[
            text_box,
            chatbot,
            audio_output,
        ],
    )


# LAUNCH

# ============================================================
# LAUNCH
# ============================================================

if __name__ == "__main__":

    api_thread = threading.Thread(
        target=start_api,
        daemon=True,
    )

    api_thread.start()

    print(
        "\nAI API running at: "
        "http://localhost:8000",
        flush=True,
    )

    demo.launch()

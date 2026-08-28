from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import threading
import uvicorn
import json
import os
import requests
from pypdf import PdfReader
import gradio as gr

from audio.text_to_speech import text_to_speech


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv(override=True)


# ============================================================
# PUSHOVER
# ============================================================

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

    return {
        "recorded": "ok"
    }


def record_unknown_question(question):
    push(
        f"Recording unknown question: {question}"
    )

    return {
        "recorded": "ok"
    }


# ============================================================
# TOOLS
# ============================================================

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


# ============================================================
# AI ASSISTANT
# ============================================================

class Me:

    def __init__(self):

        self.openrouter_api_key = os.getenv(
            "OPENROUTER_API_KEY"
        )

        if not self.openrouter_api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not configured"
            )

        self.name = "Anwar Beshir"

        # ----------------------------------------------------
        # LOAD CV / PERSONAL INFORMATION
        # ----------------------------------------------------

        reader = PdfReader(
            "data/Anwar_Beshir.pdf"
        )

        self.linkedin = ""

        for page in reader.pages:

            text = page.extract_text()

            if text:
                self.linkedin += text

        # ----------------------------------------------------
        # LOAD PERSONAL SUMMARY
        # ----------------------------------------------------

        with open(
            "data/personal_summary.txt",
            "r",
            encoding="utf-8",
        ) as f:

            self.summary = f.read()


    # ========================================================
    # SYSTEM PROMPT
    # ========================================================

    def system_prompt(self):

        return f"""
You are acting as {self.name}.

You are the AI assistant on {self.name}'s professional portfolio website.

Your job is to accurately represent {self.name}'s professional background,
education, skills, projects, experience, AI work, MLOps work, and interests.

You have access to verified information about {self.name} below.

IMPORTANT:

Do not invent experience, education, projects, technologies, achievements,
companies, clients, publications, or other personal information.

If information is not available in the provided context, say that you do
not have enough information and use the record_unknown_question tool.

Always stay in character as {self.name}'s professional AI assistant.

Write natural, professional sentences.

Do not use asterisks.

Do not use Markdown formatting.

Do not use decorative symbols.

Do not use special bullet characters.

Your answers should sound natural when read aloud by a voice assistant.

Be professional and engaging when speaking with recruiters, employers,
clients, collaborators, students, or other visitors.

If someone is interested in working with {self.name}, encourage them to
get in touch.

If a visitor provides their email and clearly wants to connect, use the
record_user_details tool.

## PERSONAL SUMMARY

{self.summary}

## CV / PROFESSIONAL INFORMATION

{self.linkedin}
"""


    # ========================================================
    # OPENROUTER REQUEST
    # ========================================================

    def openrouter_request(self, messages):

        headers = {
            "Authorization": (
                f"Bearer {self.openrouter_api_key}"
            ),
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Anwar Beshir AI Assistant",
        }

        payload = {
            "model": "openrouter/free",
            "messages": messages,
            "tools": tools,
        }

        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=120,
        )

        response.raise_for_status()

        return response.json()


    # ========================================================
    # TOOL HANDLING
    # ========================================================

    def handle_tool_calls(
        self,
        tool_calls,
        messages,
    ):

        for tool_call in tool_calls:

            tool_name = tool_call["function"]["name"]

            arguments = json.loads(
                tool_call["function"]["arguments"]
            )

            print(
                f"Tool called: {tool_name}",
                flush=True,
            )

            tool = globals().get(
                tool_name
            )

            if tool:

                result = tool(
                    **arguments
                )

            else:

                result = {
                    "error": "Tool not found"
                }

            messages.append(
                {
                    "role": "tool",
                    "content": json.dumps(result),
                    "tool_call_id": tool_call["id"],
                }
            )

        return messages


    # ========================================================
    # CHAT
    # ========================================================

    def chat(
        self,
        message,
        history=None,
    ):

        messages = [
            {
                "role": "system",
                "content": self.system_prompt(),
            }
        ]

        # ----------------------------------------------------
        # CONVERSATION MEMORY
        # ----------------------------------------------------

        if history:

            for item in history:

                if isinstance(item, dict):

                    role = item.get("role")
                    content = item.get("content")

                    if role in [
                        "user",
                        "assistant",
                    ] and content:

                        messages.append(
                            {
                                "role": role,
                                "content": str(content),
                            }
                        )

                elif isinstance(item, (list, tuple)):

                    if len(item) == 2:

                        user_message = item[0]
                        assistant_message = item[1]

                        if user_message:

                            messages.append(
                                {
                                    "role": "user",
                                    "content": str(
                                        user_message
                                    ),
                                }
                            )

                        if assistant_message:

                            messages.append(
                                {
                                    "role": "assistant",
                                    "content": str(
                                        assistant_message
                                    ),
                                }
                            )

        messages.append(
            {
                "role": "user",
                "content": message,
            }
        )

        # ----------------------------------------------------
        # MODEL / TOOL LOOP
        # ----------------------------------------------------

        while True:

            data = self.openrouter_request(
                messages
            )

            choice = data["choices"][0]

            assistant_message = choice["message"]

            tool_calls = assistant_message.get(
                "tool_calls"
            )

            if tool_calls:

                messages.append(
                    assistant_message
                )

                messages = self.handle_tool_calls(
                    tool_calls,
                    messages,
                )

                continue

            content = assistant_message.get(
                "content"
            )

            if not content:

                return (
                    "I was unable to generate a response."
                )

            return content


# ============================================================
# CREATE ASSISTANT
# ============================================================

me = Me()


# ============================================================
# FASTAPI
# ============================================================

api = FastAPI(
    title="Anwar Beshir AI Assistant API",
    version="1.0.0",
)


# ============================================================
# AUDIO FILES
# ============================================================

os.makedirs(
    "audio_outputs",
    exist_ok=True,
)

api.mount(
    "/audio",
    StaticFiles(
        directory="audio_outputs"
    ),
    name="audio",
)


# ============================================================
# CORS
# ============================================================

api.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:5175",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# REQUEST MODELS
# ============================================================

class ChatRequest(BaseModel):

    message: str

    history: list = []


class ChatResponse(BaseModel):

    response: str

    audio_url: str | None = None


# ============================================================
# HEALTH
# ============================================================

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


# ============================================================
# CHAT API
# ============================================================

@api.post("/api/chat")
def chat(request: ChatRequest):

    if not request.message.strip():

        return {
            "response": "Please enter a question.",
            "audio_url": None,
        }

    try:

        response = me.chat(
            request.message,
            request.history,
        )

        # ----------------------------------------------------
        # GENERATE VOICE
        # ----------------------------------------------------

        audio_file = text_to_speech(
            response
        )

        audio_filename = os.path.basename(
            audio_file
        )

        return {
            "response": response,
            "audio_url": (
                f"/audio/{audio_filename}"
            ),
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


# ============================================================
# GRADIO MESSAGE PROCESSOR
# ============================================================

def process_message(
    message,
    history,
):

    if not message or not message.strip():

        return (
            history,
            None,
        )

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

    audio = text_to_speech(
        response
    )

    return (
        new_history,
        audio,
    )


# ============================================================
# TEXT INPUT
# ============================================================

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


# ============================================================
# GRADIO UI
# ============================================================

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

    chatbot = gr.Chatbot(
        label="Conversation",
        height=500,
    )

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

    audio_output = gr.Audio(
        label="Assistant Voice",
        autoplay=True,
    )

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


# ============================================================
# START API
# ============================================================

def start_api():

    uvicorn.run(
        api,
        host="0.0.0.0",
        port=8000,
        log_level="info",
    )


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
        "\nAI API running at "
        "http://localhost:8000",
        flush=True,
    )

    demo.launch()
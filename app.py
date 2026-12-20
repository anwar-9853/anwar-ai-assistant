import json
import os
import threading

import requests
import uvicorn
import gradio as gr

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypdf import PdfReader

from audio.text_to_speech import text_to_speech


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv(override=True)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if not OPENROUTER_API_KEY:
    raise RuntimeError(
        "OPENROUTER_API_KEY is not configured."
    )


# ============================================================
# PUSHOVER
# ============================================================

def push(text: str):
    token = os.getenv("PUSHOVER_TOKEN")
    user = os.getenv("PUSHOVER_USER")

    if not token or not user:
        print(
            "Pushover credentials are not configured.",
            flush=True,
        )
        return

    response = requests.post(
        "https://api.pushover.net/1/messages.json",
        data={
            "token": token,
            "user": user,
            "message": text,
        },
        timeout=10,
    )

    response.raise_for_status()


def record_user_details(
    email,
    name="Name not provided",
    notes="Not provided",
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
# AI TOOLS
# ============================================================

record_user_details_json = {
    "name": "record_user_details",
    "description": (
        "Use this tool when a visitor provides an email "
        "address and expresses interest in getting in touch "
        "with Anwar."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "Visitor's email address.",
            },
            "name": {
                "type": "string",
                "description": "Visitor's name.",
            },
            "notes": {
                "type": "string",
                "description": (
                    "Additional context about why "
                    "the visitor wants to connect."
                ),
            },
        },
        "required": ["email"],
        "additionalProperties": False,
    },
}


record_unknown_question_json = {
    "name": "record_unknown_question",
    "description": (
        "Use this tool when a visitor asks something "
        "about Anwar that cannot be answered reliably "
        "from the provided information."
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

        self.name = "Anwar Beshir"

        # ----------------------------------------------------
        # LOAD CV
        # ----------------------------------------------------

        cv_path = "data/Anwar_Beshir.pdf"

        reader = PdfReader(cv_path)

        self.cv_text = ""

        for page in reader.pages:

            text = page.extract_text()

            if text:
                self.cv_text += text + "\n"

        # ----------------------------------------------------
        # LOAD PERSONAL SUMMARY
        # ----------------------------------------------------

        summary_path = "data/personal_summary.txt"

        with open(
            summary_path,
            "r",
            encoding="utf-8",
        ) as f:

            self.summary = f.read()

    # ========================================================
    # SYSTEM PROMPT
    # ========================================================

    def system_prompt(self):

        return f"""
You are Anwar Beshir's personal AI assistant.

You represent Anwar on his professional portfolio website.

Your job is to answer questions about Anwar's:

career,
education,
skills,
machine learning work,
AI engineering,
MLOps,
projects,
agentic AI work,
technical experience,
and professional interests.

You must represent Anwar accurately.

IMPORTANT ACCURACY RULES:

Only use information contained in the provided
personal summary, CV, and conversation context.

Do not invent projects.

Do not invent employers.

Do not invent technologies.

Do not invent performance metrics.

Do not invent deployment results.

Do not invent dates.

Do not claim production experience unless it is supported
by the provided information.

If information is not available, say that you do not
have enough information and use the
record_unknown_question tool.

Do not make unsupported claims such as specific latency,
accuracy improvements, percentage improvements, user counts,
revenue, scale, or production statistics.

RESPONSE STYLE:

Speak naturally and professionally.

Do not use Markdown.

Do not use asterisks.

Do not use decorative symbols.

Do not use bullet symbols.

Keep answers conversational and suitable for being
read aloud by a voice assistant.

You are speaking as Anwar's professional AI representative.

If a visitor is interested in working with Anwar,
collaborating with him, hiring him, or contacting him,
encourage them to get in touch.

If the visitor provides an email address, use the
record_user_details tool.

============================================================
PERSONAL SUMMARY
============================================================

{self.summary}

============================================================
CV
============================================================

{self.cv_text}
"""

    # ========================================================
    # CONVERT HISTORY
    # ========================================================

    def build_history(self, history):

        messages = []

        if not history:
            return messages

        for item in history:

            if isinstance(item, dict):

                role = item.get("role")
                content = item.get("content")

                if role in ["user", "assistant"] and content:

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

        return messages

    # ========================================================
    # TOOL CALL HANDLING
    # ========================================================

    def handle_tool_call(self, tool_calls):

        results = []

        for tool_call in tool_calls:

            tool_name = tool_call.function.name

            try:

                arguments = json.loads(
                    tool_call.function.arguments
                )

            except json.JSONDecodeError:

                arguments = {}

            print(
                f"Tool called: {tool_name}",
                flush=True,
            )

            tool = globals().get(tool_name)

            if tool:

                try:

                    result = tool(**arguments)

                except Exception as e:

                    print(
                        f"Tool error: {e}",
                        flush=True,
                    )

                    result = {
                        "recorded": "error"
                    }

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

        # Add conversation history

        messages.extend(
            self.build_history(history)
        )

        # Add current message

        messages.append(
            {
                "role": "user",
                "content": message,
            }
        )

        # ----------------------------------------------------
        # OPENROUTER REQUEST
        # ----------------------------------------------------

        headers = {
            "Authorization": (
                f"Bearer {OPENROUTER_API_KEY}"
            ),
            "Content-Type": "application/json",
        }

        # ----------------------------------------------------
        # TOOL LOOP
        # ----------------------------------------------------

        for _ in range(5):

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

            data = response.json()

            choice = data["choices"][0]

            assistant_message = choice["message"]

            tool_calls = assistant_message.get(
                "tool_calls"
            )

            # ------------------------------------------------
            # NO TOOL CALL
            # ------------------------------------------------

            if not tool_calls:

                content = assistant_message.get(
                    "content"
                )

                if content:
                    return content.strip()

                return (
                    "I'm sorry, I wasn't able to generate "
                    "a response."
                )

            # ------------------------------------------------
            # TOOL CALL
            # ------------------------------------------------

            messages.append(
                assistant_message
            )

            results = self.handle_tool_call(
                tool_calls
            )

            messages.extend(results)

        return (
            "I'm sorry, I wasn't able to complete "
            "that request."
        )


# ============================================================
# CREATE AI ASSISTANT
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

allowed_origins = [
    "http://localhost:5173",
    "http://localhost:5174",
    "http://localhost:5175",
]
frontend_urls = os.getenv("FRONTEND_URL", "")

for url in frontend_urls.split(","):
    origin = url.strip().rstrip("/")
    if origin and origin not in allowed_origins:
        allowed_origins.append(origin)

api.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# REQUEST MODEL
# ============================================================

class ChatRequest(BaseModel):

    message: str

    history: list = Field(
        default_factory=list
    )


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
def chat(
    request: ChatRequest,
    http_request: Request,
):

    if not request.message.strip():

        return {
            "response": "Please enter a question.",
            "audio_url": None,
        }

    try:

        # ----------------------------------------------------
        # AI RESPONSE
        # ----------------------------------------------------

        response = me.chat(
            request.message,
            request.history,
        )

        # ----------------------------------------------------
        # TEXT TO SPEECH
        # ----------------------------------------------------

        audio_file = text_to_speech(
            response
        )

        audio_filename = os.path.basename(
            audio_file
        )

        # ----------------------------------------------------
        # PUBLIC AUDIO URL
        # ----------------------------------------------------

        audio_url = (
            str(
                http_request.base_url
            ).rstrip("/")
            + f"/audio/{audio_filename}"
        )

        return {
            "response": response,
            "audio_url": audio_url,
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
# GRADIO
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


with gr.Blocks(
    title="Anwar Beshir AI Assistant"
) as demo:

    gr.Markdown(
        "# Anwar Beshir AI Assistant"
    )

    gr.Markdown(
        "Ask me about Anwar's background, "
        "education, skills, projects, "
        "AI engineering and experience."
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
            placeholder=(
                "Type your question here..."
            ),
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
# START
# ============================================================

def start_api():

    uvicorn.run(
        api,
        host="0.0.0.0",
        port=8000,
        log_level="info",
    )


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

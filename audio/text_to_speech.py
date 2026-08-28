import os
import subprocess
import uuid


# ============================================================
# PIPER MODEL
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "en_US-ryan-medium.onnx",
)


# ============================================================
# TEXT TO SPEECH
# ============================================================

def text_to_speech(text):

    if not text:
        return None

    # --------------------------------------------------------
    # Remove asterisks
    # --------------------------------------------------------

    text = text.replace("*", "")

    # --------------------------------------------------------
    # Normalize Unicode characters
    # --------------------------------------------------------

    replacements = {
        "\u2011": "-",    # non-breaking hyphen
        "\u2013": "-",    # en dash
        "\u2014": "-",    # em dash
        "\u2018": "'",    # left single quote
        "\u2019": "'",    # right single quote
        "\u201c": '"',    # left double quote
        "\u201d": '"',    # right double quote
        "\u2026": "...",  # ellipsis
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    output_directory = os.path.join(
        BASE_DIR,
        "audio_outputs",
    )

    os.makedirs(
        output_directory,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Output file
    # --------------------------------------------------------

    output_file = os.path.join(
        output_directory,
        f"response_{uuid.uuid4().hex}.wav",
    )

    # --------------------------------------------------------
    # Piper command
    # --------------------------------------------------------

    command = [
        "piper",
        "--model",
        MODEL_PATH,
        "--output_file",
        output_file,
    ]

    # --------------------------------------------------------
    # Run Piper
    # --------------------------------------------------------

    result = subprocess.run(
        command,
        input=text,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )

    # --------------------------------------------------------
    # Check for errors
    # --------------------------------------------------------

    if result.returncode != 0:

        print(
            "Piper error:",
            result.stderr,
            flush=True,
        )

        raise RuntimeError(
            "Piper text-to-speech failed."
        )

    return output_file
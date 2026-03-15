import base64
import os
import sys
import tempfile
import uuid
import webbrowser
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from openai import OpenAI


@dataclass
class GenerationResult:
    """Represents an image generation result."""

    image_bytes: bytes
    revised_prompt: Optional[str] = None
    image_extension: str = ".png"


class ImageGenerationApp:
    """Human-in-the-loop image generation CLI application."""

    FINAL_APPROVAL_TEXT = "Image is perfect"

    def __init__(self, api_key: str) -> None:
        """
        Initialize the application clients.

        Args:
            api_key: OpenAI API key from environment.

        Raises:
            ValueError: If the API key is empty.
        """
        if not api_key or not api_key.strip():
            raise ValueError("OPENAI_API_KEY is missing or empty.")

        self.api_key = api_key.strip()
        self.openai_client = OpenAI(api_key=self.api_key)
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            api_key=self.api_key,
            temperature=0,
        )
        self.project_root = Path.cwd()
        self.temp_files: List[Path] = []

    def build_generation_prompt(
        self,
        initial_prompt: str,
        feedback_history: List[str],
    ) -> str:
        """
        Build a refined image generation prompt using LangChain.

        Args:
            initial_prompt: The original user image description.
            feedback_history: Ordered list of user feedback strings.

        Returns:
            A prompt suitable for image generation.

        Raises:
            RuntimeError: If prompt refinement fails.
        """
        if not feedback_history:
            return initial_prompt.strip()

        history_text = "\n".join(
            f"{idx + 1}. {feedback}" for idx, feedback in enumerate(feedback_history)
        )

        instruction = (
            "You are helping refine a prompt for image generation.\n"
            "Create a single concise but specific image-generation prompt.\n"
            "Incorporate the original prompt and all feedback.\n"
            "Return only the final prompt text with no preamble or bullet points.\n\n"
            f"Original prompt:\n{initial_prompt.strip()}\n\n"
            f"Feedback history:\n{history_text}"
        )

        try:
            response = self.llm.invoke([HumanMessage(content=instruction)])
            content = response.content
            if isinstance(content, str):
                refined = content.strip()
            elif isinstance(content, list):
                refined = " ".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                ).strip()
            else:
                refined = str(content).strip()

            return refined or initial_prompt.strip()
        except Exception as exc:
            raise RuntimeError("Failed to refine the prompt for image generation.") from exc

    def _detect_image_extension(self, image_bytes: bytes) -> str:
        """
        Detect a likely file extension from raw image bytes.

        Args:
            image_bytes: Raw image bytes.

        Returns:
            A file extension beginning with a dot.
        """
        if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            return ".png"
        if image_bytes.startswith(b"\xff\xd8\xff"):
            return ".jpg"
        if image_bytes.startswith(b"GIF87a") or image_bytes.startswith(b"GIF89a"):
            return ".gif"
        if image_bytes.startswith(b"RIFF") and len(image_bytes) >= 12 and image_bytes[8:12] == b"WEBP":
            return ".webp"
        return ".png"

    def generate_image(self, prompt: str) -> GenerationResult:
        """
        Generate an image using the OpenAI Images API.

        Args:
            prompt: The prompt for image generation.

        Returns:
            A GenerationResult containing image bytes.

        Raises:
            RuntimeError: If image generation fails or response is invalid.
        """
        try:
            response = self.openai_client.images.generate(
                model="gpt-image-1",
                prompt=prompt,
                size="1024x1024",
            )
        except Exception as exc:
            raise RuntimeError(
                "Image generation failed. Please check your network connection, API access, and try again."
            ) from exc

        try:
            data = response.data[0]
            b64_json = getattr(data, "b64_json", None)
            revised_prompt = getattr(data, "revised_prompt", None)

            if not b64_json:
                raise RuntimeError("No image data returned by the API.")

            image_bytes = base64.b64decode(b64_json)
            if not image_bytes:
                raise RuntimeError("Decoded image data is empty.")

            image_extension = self._detect_image_extension(image_bytes)

            return GenerationResult(
                image_bytes=image_bytes,
                revised_prompt=revised_prompt,
                image_extension=image_extension,
            )
        except Exception as exc:
            raise RuntimeError("Received an invalid image response from the API.") from exc

    def write_temp_image(self, image_bytes: bytes, image_extension: str) -> Path:
        """
        Write image bytes to a temporary image file.

        Args:
            image_bytes: Raw image bytes.
            image_extension: File extension for the image.

        Returns:
            Path to the temporary file.

        Raises:
            RuntimeError: If writing the temp image fails.
        """
        try:
            temp_dir = Path(tempfile.gettempdir())
            file_path = temp_dir / f"openai_preview_{uuid.uuid4().hex}{image_extension}"
            file_path.write_bytes(image_bytes)
            self.temp_files.append(file_path)
            return file_path
        except Exception as exc:
            raise RuntimeError("Failed to create a temporary image preview file.") from exc

    def display_image(self, image_bytes: bytes, image_extension: str) -> Path:
        """
        Save and open the image for user review.

        Args:
            image_bytes: Raw image bytes.
            image_extension: File extension for the image.

        Returns:
            Path to the temporary preview image.

        Raises:
            RuntimeError: If the image cannot be displayed.
        """
        temp_path = self.write_temp_image(image_bytes, image_extension)
        try:
            opened = webbrowser.open(temp_path.as_uri())
            if not opened:
                print(
                    f"Preview image created but could not be opened automatically.\n"
                    f"Please open it manually: {temp_path}"
                )
            else:
                print(f"Preview image opened: {temp_path}")
            return temp_path
        except Exception as exc:
            raise RuntimeError("Failed to open the preview image automatically.") from exc

    def save_final_image(self, image_bytes: bytes, image_extension: str) -> Path:
        """
        Save the final image to the project root with a unique filename.

        Args:
            image_bytes: Raw image bytes.
            image_extension: File extension for the image.

        Returns:
            Path to the saved image.

        Raises:
            RuntimeError: If saving fails.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"final_image_{timestamp}_{uuid.uuid4().hex[:8]}{image_extension}"
        destination = self.project_root / filename

        try:
            destination.write_bytes(image_bytes)
            return destination
        except Exception as exc:
            raise RuntimeError("Failed to save the final image to disk.") from exc

    def cleanup_temp_files(self) -> None:
        """Best-effort cleanup of temporary preview files."""
        for file_path in self.temp_files:
            try:
                if file_path.exists():
                    file_path.unlink()
            except Exception:
                pass
        self.temp_files.clear()


def get_api_key() -> str:
    """
    Read the OpenAI API key from the environment.

    Returns:
        The API key string.

    Raises:
        RuntimeError: If the environment variable is missing or empty.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing OPENAI_API_KEY environment variable. "
            "Please set it before running this program."
        )
    return api_key


def prompt_non_empty_input(message: str) -> str:
    """
    Prompt the user until a non-empty input is provided.

    Args:
        message: Prompt text.

    Returns:
        A non-empty user input string.
    """
    while True:
        try:
            value = input(message)
        except EOFError:
            print("\nInput ended unexpectedly.")
            sys.exit(1)
        except KeyboardInterrupt:
            print("\nOperation cancelled by user.")
            sys.exit(1)

        if value.strip():
            return value.strip()

        print("Input cannot be empty. Please try again.")


def prompt_feedback() -> str:
    """
    Prompt the user for feedback or final approval.

    Returns:
        The user's feedback string.
    """
    while True:
        try:
            value = input(
                '\nEnter feedback for the next revision, or type exactly "Image is perfect": '
            )
        except EOFError:
            print("\nInput ended unexpectedly.")
            sys.exit(1)
        except KeyboardInterrupt:
            print("\nOperation cancelled by user.")
            sys.exit(1)

        if value == ImageGenerationApp.FINAL_APPROVAL_TEXT:
            return value

        if value.strip():
            return value.strip()

        print('Feedback cannot be empty unless you type exactly "Image is perfect".')


def prompt_retry_or_quit() -> str:
    """
    Prompt the user to retry after an error or quit gracefully.

    Returns:
        Lowercased user choice, where 'q' means quit and '' means retry.
    """
    try:
        return input("Press Enter to retry, or type q to quit: ").strip().lower()
    except EOFError:
        print("\nInput ended unexpectedly.")
        return "q"
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
        return "q"


def run_app() -> int:
    """
    Run the interactive image generation loop.

    Returns:
        Process exit code.
    """
    app: Optional[ImageGenerationApp] = None
    try:
        api_key = get_api_key()
        app = ImageGenerationApp(api_key=api_key)
    except Exception as exc:
        print(f"Startup error: {exc}")
        return 1

    try:
        initial_prompt = prompt_non_empty_input("Describe the image you want to generate: ")
        feedback_history: List[str] = []
        latest_result: Optional[GenerationResult] = None

        while True:
            try:
                generation_prompt = app.build_generation_prompt(
                    initial_prompt=initial_prompt,
                    feedback_history=feedback_history,
                )
                print("\nGenerating image...")
                latest_result = app.generate_image(generation_prompt)
                app.display_image(
                    latest_result.image_bytes,
                    latest_result.image_extension,
                )
                print("Image generated successfully.")
            except Exception as exc:
                print(f"Generation error: {exc}")
                retry = prompt_retry_or_quit()
                if retry == "q":
                    return 1
                continue

            feedback = prompt_feedback()
            if feedback == ImageGenerationApp.FINAL_APPROVAL_TEXT:
                if latest_result is None:
                    print("No image available to save.")
                    return 1
                try:
                    final_path = app.save_final_image(
                        latest_result.image_bytes,
                        latest_result.image_extension,
                    )
                    print(f"Final image saved to: {final_path}")
                    return 0
                except Exception as exc:
                    print(f"Save error: {exc}")
                    return 1

            feedback_history.append(feedback)
            print("Applying feedback and generating a revised image...")
    finally:
        if app is not None:
            app.cleanup_temp_files()


def main() -> None:
    """Program entry point."""
    exit_code = run_app()
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
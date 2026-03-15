import base64
import importlib
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def app_module(monkeypatch):
    module_name = os.environ.get("MODULE_UNDER_TEST", "app")

    fake_langchain_core = ModuleType("langchain_core")
    fake_langchain_core_messages = ModuleType("langchain_core.messages")

    class FakeHumanMessage:
        def __init__(self, content):
            self.content = content

    fake_langchain_core_messages.HumanMessage = FakeHumanMessage
    fake_langchain_core.messages = fake_langchain_core_messages

    fake_langchain_openai = ModuleType("langchain_openai")

    class FakeChatOpenAI:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def invoke(self, messages):
            return SimpleNamespace(content="stub refined prompt")

    fake_langchain_openai.ChatOpenAI = FakeChatOpenAI

    fake_openai = ModuleType("openai")

    class FakeOpenAI:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            self.images = SimpleNamespace(generate=lambda **kwargs: None)

    fake_openai.OpenAI = FakeOpenAI

    monkeypatch.setitem(sys.modules, "langchain_core", fake_langchain_core)
    monkeypatch.setitem(sys.modules, "langchain_core.messages", fake_langchain_core_messages)
    monkeypatch.setitem(sys.modules, "langchain_openai", fake_langchain_openai)
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    if module_name in sys.modules:
        del sys.modules[module_name]

    return importlib.import_module(module_name)


@pytest.fixture
def app_instance(app_module, tmp_path):
    app = app_module.ImageGenerationApp("test-api-key")
    app.project_root = tmp_path
    return app


def make_image_response(b64_json, revised_prompt=None):
    data_item = SimpleNamespace(b64_json=b64_json, revised_prompt=revised_prompt)
    return SimpleNamespace(data=[data_item])


def test_generation_result_defaults(app_module):
    result = app_module.GenerationResult(image_bytes=b"abc")
    assert result.image_bytes == b"abc"
    assert result.revised_prompt is None
    assert result.image_extension == ".png"


def test_init_raises_for_empty_api_key(app_module):
    with pytest.raises(ValueError, match="OPENAI_API_KEY is missing or empty"):
        app_module.ImageGenerationApp("")


def test_init_raises_for_whitespace_api_key(app_module):
    with pytest.raises(ValueError, match="OPENAI_API_KEY is missing or empty"):
        app_module.ImageGenerationApp("   ")


def test_init_strips_api_key_and_sets_project_root(app_module):
    app = app_module.ImageGenerationApp("  key-123  ")
    assert app.api_key == "key-123"
    assert isinstance(app.project_root, Path)
    assert app.temp_files == []


def test_build_generation_prompt_returns_initial_prompt_when_no_feedback(app_instance):
    result = app_instance.build_generation_prompt("  a mountain at sunset  ", [])
    assert result == "a mountain at sunset"


def test_build_generation_prompt_uses_llm_string_content(app_instance):
    captured = {}

    def fake_invoke(messages):
        captured["messages"] = messages
        return SimpleNamespace(content="  refined prompt text  ")

    app_instance.llm = SimpleNamespace(invoke=fake_invoke)

    result = app_instance.build_generation_prompt("orig prompt", ["make it brighter", "add birds"])

    assert result == "refined prompt text"
    assert len(captured["messages"]) == 1
    assert "Original prompt:\norig prompt" in captured["messages"][0].content
    assert "1. make it brighter" in captured["messages"][0].content
    assert "2. add birds" in captured["messages"][0].content


def test_build_generation_prompt_uses_llm_list_content(app_instance):
    app_instance.llm = SimpleNamespace(
        invoke=lambda messages: SimpleNamespace(content=[{"text": "hello"}, "world", {"text": "!"}])
    )

    result = app_instance.build_generation_prompt("orig", ["feedback"])
    assert result == "hello world !"


def test_build_generation_prompt_falls_back_to_initial_when_llm_returns_blank(app_instance):
    app_instance.llm = SimpleNamespace(invoke=lambda messages: SimpleNamespace(content="   "))
    result = app_instance.build_generation_prompt("  initial text  ", ["feedback"])
    assert result == "initial text"


def test_build_generation_prompt_raises_runtime_error_on_llm_failure(app_instance):
    def fake_invoke(messages):
        raise Exception("llm down")

    app_instance.llm = SimpleNamespace(invoke=fake_invoke)

    with pytest.raises(RuntimeError, match="Failed to refine the prompt for image generation"):
        app_instance.build_generation_prompt("orig", ["feedback"])


@pytest.mark.parametrize(
    "image_bytes,expected_ext",
    [
        (b"\x89PNG\r\n\x1a\nrest", ".png"),
        (b"\xff\xd8\xffrest", ".jpg"),
        (b"GIF87arest", ".gif"),
        (b"GIF89arest", ".gif"),
        (b"RIFF1234WEBPrest", ".webp"),
        (b"unknown", ".png"),
    ],
)
def test_detect_image_extension(app_instance, image_bytes, expected_ext):
    assert app_instance._detect_image_extension(image_bytes) == expected_ext


def test_generate_image_success_png(app_instance):
    image_bytes = b"\x89PNG\r\n\x1a\nPNGDATA"
    b64 = base64.b64encode(image_bytes).decode("ascii")
    app_instance.openai_client = SimpleNamespace(
        images=SimpleNamespace(generate=lambda **kwargs: make_image_response(b64, "revised"))
    )

    result = app_instance.generate_image("a cat")

    assert result.image_bytes == image_bytes
    assert result.revised_prompt == "revised"
    assert result.image_extension == ".png"


def test_generate_image_success_jpg(app_instance):
    image_bytes = b"\xff\xd8\xffJPEGDATA"
    b64 = base64.b64encode(image_bytes).decode("ascii")
    app_instance.openai_client = SimpleNamespace(
        images=SimpleNamespace(generate=lambda **kwargs: make_image_response(b64))
    )

    result = app_instance.generate_image("a dog")
    assert result.image_extension == ".jpg"


def test_generate_image_passes_expected_parameters(app_instance):
    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)
        image_bytes = b"\x89PNG\r\n\x1a\nDATA"
        return make_image_response(base64.b64encode(image_bytes).decode("ascii"))

    app_instance.openai_client = SimpleNamespace(images=SimpleNamespace(generate=fake_generate))

    app_instance.generate_image("test prompt")

    assert captured["model"] == "gpt-image-1"
    assert captured["prompt"] == "test prompt"
    assert captured["size"] == "1024x1024"


def test_generate_image_raises_runtime_error_on_api_failure(app_instance):
    def fake_generate(**kwargs):
        raise Exception("network issue")

    app_instance.openai_client = SimpleNamespace(images=SimpleNamespace(generate=fake_generate))

    with pytest.raises(RuntimeError, match="Image generation failed"):
        app_instance.generate_image("prompt")


def test_generate_image_raises_runtime_error_when_no_b64_json(app_instance):
    response = SimpleNamespace(data=[SimpleNamespace(b64_json=None, revised_prompt=None)])
    app_instance.openai_client = SimpleNamespace(images=SimpleNamespace(generate=lambda **kwargs: response))

    with pytest.raises(RuntimeError, match="Received an invalid image response from the API"):
        app_instance.generate_image("prompt")


def test_generate_image_raises_runtime_error_when_decoded_bytes_empty(app_instance):
    empty_b64 = base64.b64encode(b"").decode("ascii")
    app_instance.openai_client = SimpleNamespace(
        images=SimpleNamespace(generate=lambda **kwargs: make_image_response(empty_b64))
    )

    with pytest.raises(RuntimeError, match="Received an invalid image response from the API"):
        app_instance.generate_image("prompt")


def test_generate_image_raises_runtime_error_for_invalid_base64(app_instance):
    app_instance.openai_client = SimpleNamespace(
        images=SimpleNamespace(generate=lambda **kwargs: make_image_response("%%%not-base64%%%"))
    )

    with pytest.raises(RuntimeError, match="Received an invalid image response from the API"):
        app_instance.generate_image("prompt")


def test_write_temp_image_creates_file_and_tracks_it(app_instance, monkeypatch, tmp_path):
    monkeypatch.setattr(app_instance.tempfile if hasattr(app_instance, "tempfile") else __import__("tempfile"), "gettempdir", lambda: str(tmp_path), raising=False)
    monkeypatch.setattr(app_module := type(app_instance).__module__, "__class__", str, raising=False)


def test_write_temp_image_creates_file_and_tracks_it_real(app_module, app_instance, monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.tempfile, "gettempdir", lambda: str(tmp_path))
    image_bytes = b"abc123"

    path = app_instance.write_temp_image(image_bytes, ".png")

    assert path.exists()
    assert path.read_bytes() == image_bytes
    assert path.suffix == ".png"
    assert path in app_instance.temp_files
    assert path.parent == tmp_path


def test_write_temp_image_raises_runtime_error_on_failure(app_module, app_instance, monkeypatch):
    monkeypatch.setattr(app_module.tempfile, "gettempdir", lambda: "/nonexistent-temp-dir")

    class BrokenPath(type(Path())):
        pass

    def fake_write_bytes(self, data):
        raise OSError("disk issue")

    monkeypatch.setattr(Path, "write_bytes", fake_write_bytes, raising=True)

    with pytest.raises(RuntimeError, match="Failed to create a temporary image preview file"):
        app_instance.write_temp_image(b"data", ".png")


def test_display_image_opens_browser_and_returns_temp_path(app_instance, monkeypatch, capsys, tmp_path):
    preview_path = tmp_path / "preview.png"
    monkeypatch.setattr(app_instance, "write_temp_image", lambda image_bytes, image_extension: preview_path)
    monkeypatch.setattr("webbrowser.open", lambda uri: True)

    result = app_instance.display_image(b"img", ".png")

    assert result == preview_path
    captured = capsys.readouterr()
    assert "Preview image opened" in captured.out


def test_display_image_prints_manual_open_message_when_browser_not_opened(app_instance, monkeypatch, capsys, tmp_path):
    preview_path = tmp_path / "preview.png"
    monkeypatch.setattr(app_instance, "write_temp_image", lambda image_bytes, image_extension: preview_path)
    monkeypatch.setattr("webbrowser.open", lambda uri: False)

    result = app_instance.display_image(b"img", ".png")

    assert result == preview_path
    captured = capsys.readouterr()
    assert "could not be opened automatically" in captured.out
    assert str(preview_path) in captured.out


def test_display_image_raises_runtime_error_when_browser_open_fails(app_instance, monkeypatch, tmp_path):
    preview_path = tmp_path / "preview.png"
    monkeypatch.setattr(app_instance, "write_temp_image", lambda image_bytes, image_extension: preview_path)

    def fake_open(uri):
        raise RuntimeError("browser error")

    monkeypatch.setattr("webbrowser.open", fake_open)

    with pytest.raises(RuntimeError, match="Failed to open the preview image automatically"):
        app_instance.display_image(b"img", ".png")


def test_save_final_image_writes_file_with_unique_name(app_module, app_instance, monkeypatch, tmp_path):
    fixed_now = SimpleNamespace(strftime=lambda fmt: "20240102_030405")
    monkeypatch.setattr(app_module, "datetime", SimpleNamespace(now=lambda: fixed_now))
    monkeypatch.setattr(app_module.uuid, "uuid4", lambda: SimpleNamespace(hex="abcdef1234567890"))

    result = app_instance.save_final_image(b"final-bytes", ".png")

    assert result.exists()
    assert result.read_bytes() == b"final-bytes"
    assert result.parent == tmp_path
    assert result.name == "final_image_20240102_030405_abcdef12.png"


def test_save_final_image_raises_runtime_error_on_failure(app_instance, monkeypatch):
    def fake_write_bytes(self, data):
        raise OSError("cannot write")

    monkeypatch.setattr(Path, "write_bytes", fake_write_bytes, raising=True)

    with pytest.raises(RuntimeError, match="Failed to save the final image to disk"):
        app_instance.save_final_image(b"data", ".png")


def test_cleanup_temp_files_removes_existing_files_and_clears_list(app_instance, tmp_path):
    file1 = tmp_path / "one.png"
    file2 = tmp_path / "two.png"
    file1.write_bytes(b"1")
    file2.write_bytes(b"2")
    app_instance.temp_files = [file1, file2]

    app_instance.cleanup_temp_files()

    assert not file1.exists()
    assert not file2.exists()
    assert app_instance.temp_files == []


def test_cleanup_temp_files_ignores_unlink_errors_and_clears_list(app_instance, monkeypatch, tmp_path):
    file1 = tmp_path / "one.png"
    file2 = tmp_path / "two.png"
    file1.write_bytes(b"1")
    file2.write_bytes(b"2")
    app_instance.temp_files = [file1, file2]

    original_unlink = Path.unlink

    def fake_unlink(self, *args, **kwargs):
        if self == file1:
            raise OSError("busy")
        return original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fake_unlink, raising=True)

    app_instance.cleanup_temp_files()

    assert app_instance.temp_files == []


def test_get_api_key_returns_stripped_value(app_module, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "  abc123  ")
    assert app_module.get_api_key() == "abc123"


def test_get_api_key_raises_when_missing(app_module, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="Missing OPENAI_API_KEY environment variable"):
        app_module.get_api_key()


def test_get_api_key_raises_when_empty(app_module, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    with pytest.raises(RuntimeError, match="Missing OPENAI_API_KEY environment variable"):
        app_module.get_api_key()


def test_prompt_non_empty_input_retries_until_non_empty(app_module, monkeypatch, capsys):
    inputs = iter(["", "   ", "hello world"])
    monkeypatch.setattr("builtins.input", lambda message: next(inputs))

    result = app_module.prompt_non_empty_input("Prompt: ")

    assert result == "hello world"
    captured = capsys.readouterr()
    assert captured.out.count("Input cannot be empty") == 2


def test_prompt_non_empty_input_exits_on_eof(app_module, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda message: (_ for _ in ()).throw(EOFError()))

    with pytest.raises(SystemExit) as exc:
        app_module.prompt_non_empty_input("Prompt: ")

    assert exc.value.code == 1
    assert "Input ended unexpectedly" in capsys.readouterr().out


def test_prompt_non_empty_input_exits_on_keyboard_interrupt(app_module, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda message: (_ for _ in ()).throw(KeyboardInterrupt()))

    with pytest.raises(SystemExit) as exc:
        app_module.prompt_non_empty_input("Prompt: ")

    assert exc.value.code == 1
    assert "Operation cancelled by user" in capsys.readouterr().out


def test_prompt_feedback_accepts_exact_final_approval(app_module, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda message: "Image is perfect")
    assert app_module.prompt_feedback() == "Image is perfect"


def test_prompt_feedback_returns_stripped_feedback(app_module, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda message: "  make it brighter  ")
    assert app_module.prompt_feedback() == "make it brighter"


def test_prompt_feedback_retries_on_empty_feedback(app_module, monkeypatch, capsys):
    inputs = iter(["", "   ", "add more detail"])
    monkeypatch.setattr("builtins.input", lambda message: next(inputs))

    result = app_module.prompt_feedback()

    assert result == "add more detail"
    captured = capsys.readouterr()
    assert captured.out.count("Feedback cannot be empty") == 2


def test_prompt_feedback_exits_on_eof(app_module, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda message: (_ for _ in ()).throw(EOFError()))

    with pytest.raises(SystemExit) as exc:
        app_module.prompt_feedback()

    assert exc.value.code == 1
    assert "Input ended unexpectedly" in capsys.readouterr().out


def test_prompt_feedback_exits_on_keyboard_interrupt(app_module, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda message: (_ for _ in ()).throw(KeyboardInterrupt()))

    with pytest.raises(SystemExit) as exc:
        app_module.prompt_feedback()

    assert exc.value.code == 1
    assert "Operation cancelled by user" in capsys.readouterr().out


def test_prompt_retry_or_quit_returns_lowercased_choice(app_module, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda message: "  Q ")
    assert app_module.prompt_retry_or_quit() == "q"


def test_prompt_retry_or_quit_returns_q_on_eof(app_module, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda message: (_ for _ in ()).throw(EOFError()))
    assert app_module.prompt_retry_or_quit() == "q"
    assert "Input ended unexpectedly" in capsys.readouterr().out


def test_prompt_retry_or_quit_returns_q_on_keyboard_interrupt(app_module, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda message: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert app_module.prompt_retry_or_quit() == "q"
    assert "Operation cancelled by user" in capsys.readouterr().out


def test_run_app_returns_1_on_startup_error(app_module, monkeypatch, capsys):
    monkeypatch.setattr(app_module, "get_api_key", lambda: (_ for _ in ()).throw(RuntimeError("missing key")))

    result = app_module.run_app()

    assert result == 1
    assert "Startup error: missing key" in capsys.readouterr().out


def test_run_app_successful_flow_with_immediate_approval(app_module, monkeypatch, tmp_path, capsys):
    events = []

    class FakeApp:
        FINAL_APPROVAL_TEXT = "Image is perfect"

        def __init__(self, api_key):
            events.append(("init", api_key))
            self.cleanup_called = False

        def build_generation_prompt(self, initial_prompt, feedback_history):
            events.append(("build", initial_prompt, list(feedback_history)))
            return "generated prompt"

        def generate_image(self, prompt):
            events.append(("generate", prompt))
            return app_module.GenerationResult(image_bytes=b"img", image_extension=".png")

        def display_image(self, image_bytes, image_extension):
            events.append(("display", image_bytes, image_extension))
            return tmp_path / "preview.png"

        def save_final_image(self, image_bytes, image_extension):
            events.append(("save", image_bytes, image_extension))
            return tmp_path / "final.png"

        def cleanup_temp_files(self):
            events.append(("cleanup",))

    monkeypatch.setattr(app_module, "ImageGenerationApp", FakeApp)
    monkeypatch.setattr(app_module, "get_api_key", lambda: "api-key")
    monkeypatch.setattr(app_module, "prompt_non_empty_input", lambda message: "a scenic lake")
    monkeypatch.setattr(app_module, "prompt_feedback", lambda: "Image is perfect")

    result = app_module.run_app()

    assert result == 0
    assert ("init", "api-key") in events
    assert ("build", "a scenic lake", []) in events
    assert ("generate", "generated prompt") in events
    assert ("display", b"img", ".png") in events
    assert ("save", b"img", ".png") in events
    assert ("cleanup",) in events
    output = capsys.readouterr().out
    assert "Generating image..." in output
    assert "Image generated successfully." in output
    assert "Final image saved to:" in output


def test_run_app_retries_after_generation_error_then_succeeds(app_module, monkeypatch, tmp_path, capsys):
    state = {"generate_calls": 0, "feedback_calls": 0}

    class FakeApp:
        FINAL_APPROVAL_TEXT = "Image is perfect"

        def __init__(self, api_key):
            self.api_key = api_key

        def build_generation_prompt(self, initial_prompt, feedback_history):
            return f"{initial_prompt}|{','.join(feedback_history)}"

        def generate_image(self, prompt):
            state["generate_calls"] += 1
            if state["generate_calls"] == 1:
                raise RuntimeError("temporary failure")
            return app_module.GenerationResult(image_bytes=b"img2", image_extension=".png")

        def display_image(self, image_bytes, image_extension):
            return tmp_path / "preview.png"

        def save_final_image(self, image_bytes, image_extension):
            return tmp_path / "final.png"

        def cleanup_temp_files(self):
            pass

    monkeypatch.setattr(app_module, "ImageGenerationApp", FakeApp)
    monkeypatch.setattr(app_module, "get_api_key", lambda: "api-key")
    monkeypatch.setattr(app_module, "prompt_non_empty_input", lambda message: "castle")
    monkeypatch.setattr(app_module, "prompt_retry_or_quit", lambda: "")
    monkeypatch.setattr(app_module, "prompt_feedback", lambda: "Image is perfect")

    result = app_module.run_app()

    assert result == 0
    assert state["generate_calls"] == 2
    assert "Generation error: temporary failure" in capsys.readouterr().out


def test_run_app_returns_1_when_user_quits_after_generation_error(app_module, monkeypatch, capsys):
    class FakeApp:
        FINAL_APPROVAL_TEXT = "Image is perfect"

        def __init__(self, api_key):
            pass

        def build_generation_prompt(self, initial_prompt, feedback_history):
            return "prompt"

        def generate_image(self, prompt):
            raise RuntimeError("api down")

        def cleanup_temp_files(self):
            self.cleaned = True

    fake_app_instances = []

    class FakeAppFactory(FakeApp):
        def __init__(self, api_key):
            super().__init__(api_key)
            fake_app_instances.append(self)

    monkeypatch.setattr(app_module, "ImageGenerationApp", FakeAppFactory)
    monkeypatch.setattr(app_module, "get_api_key", lambda: "api-key")
    monkeypatch.setattr(app_module, "prompt_non_empty_input", lambda message: "house")
    monkeypatch.setattr(app_module, "prompt_retry_or_quit", lambda: "q")

    result = app_module.run_app()

    assert result == 1
    assert "Generation error: api down" in capsys.readouterr().out


def test_run_app_applies_feedback_and_generates_revised_image(app_module, monkeypatch, tmp_path, capsys):
    build_calls = []
    feedbacks = iter(["make it brighter", "Image is perfect"])

    class FakeApp:
        FINAL_APPROVAL_TEXT = "Image is perfect"

        def __init__(self, api_key):
            pass

        def build_generation_prompt(self, initial_prompt, feedback_history):
            build_calls.append((initial_prompt, list(feedback_history)))
            return f"prompt-{len(feedback_history)}"

        def generate_image(self, prompt):
            return app_module.GenerationResult(
                image_bytes=f"bytes-{prompt}".encode(),
                image_extension=".png",
            )

        def display_image(self, image_bytes, image_extension):
            return tmp_path / "preview.png"

        def save_final_image(self, image_bytes, image_extension):
            assert image_bytes == b"bytes-prompt-1"
            assert image_extension == ".png"
            return tmp_path / "final.png"

        def cleanup_temp_files(self):
            pass

    monkeypatch.setattr(app_module, "ImageGenerationApp", FakeApp)
    monkeypatch.setattr(app_module, "get_api_key", lambda: "api-key")
    monkeypatch.setattr(app_module, "prompt_non_empty_input", lambda message: "forest")
    monkeypatch.setattr(app_module, "prompt_feedback", lambda: next(feedbacks))

    result = app_module.run_app()

    assert result == 0
    assert build_calls == [
        ("forest", []),
        ("forest", ["make it brighter"]),
    ]
    output = capsys.readouterr().out
    assert "Applying feedback and generating a revised image..." in output


def test_run_app_returns_1_if_no_latest_result_when_approved(app_module, monkeypatch, capsys):
    class FakeApp:
        FINAL_APPROVAL_TEXT = "Image is perfect"

        def __init__(self, api_key):
            pass

        def build_generation_prompt(self, initial_prompt, feedback_history):
            return "prompt"

        def generate_image(self, prompt):
            raise RuntimeError("always fails")

        def cleanup_temp_files(self):
            pass

    retries = iter(["", "q"])

    monkeypatch.setattr(app_module, "ImageGenerationApp", FakeApp)
    monkeypatch.setattr(app_module, "get_api_key", lambda: "api-key")
    monkeypatch.setattr(app_module, "prompt_non_empty_input", lambda message: "tree")
    monkeypatch.setattr(app_module, "prompt_retry_or_quit", lambda: next(retries))

    result = app_module.run_app()

    assert result == 1
    assert "Generation error: always fails" in capsys.readouterr().out


def test_run_app_returns_1_on_save_error(app_module, monkeypatch, capsys):
    class FakeApp:
        FINAL_APPROVAL_TEXT = "Image is perfect"

        def __init__(self, api_key):
            pass

        def build_generation_prompt(self, initial_prompt, feedback_history):
            return "prompt"

        def generate_image(self, prompt):
            return app_module.GenerationResult(image_bytes=b"img", image_extension=".png")

        def display_image(self, image_bytes, image_extension):
            return Path("preview.png")

        def save_final_image(self, image_bytes, image_extension):
            raise RuntimeError("disk full")

        def cleanup_temp_files(self):
            pass

    monkeypatch.setattr(app_module, "ImageGenerationApp", FakeApp)
    monkeypatch.setattr(app_module, "get_api_key", lambda: "api-key")
    monkeypatch.setattr(app_module, "prompt_non_empty_input", lambda message: "river")
    monkeypatch.setattr(app_module, "prompt_feedback", lambda: "Image is perfect")

    result = app_module.run_app()

    assert result == 1
    assert "Save error: disk full" in capsys.readouterr().out


def test_main_raises_system_exit_with_run_app_code(app_module, monkeypatch):
    monkeypatch.setattr(app_module, "run_app", lambda: 7)

    with pytest.raises(SystemExit) as exc:
        app_module.main()

    assert exc.value.code == 7
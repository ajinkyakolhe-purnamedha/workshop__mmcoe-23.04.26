"""Shared fixtures for workshop smoke tests.

Session-scoped fixtures load heavy models once per `pytest` invocation —
downloading Qwen/BART/Whisper takes minutes, so sharing them across
lecture+lab tests saves significant time.
"""
import os, pathlib, warnings
import pytest

warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT      = pathlib.Path(__file__).parent.parent
AUDIO     = ROOT / "01-huggingface-pipelines" / "assets" / "sample_meeting.wav"
DATASET   = ROOT / "04-finetuning-lora"       / "assets" / "pride_prejudice_ift.json"

QWEN      = "Qwen/Qwen2-0.5B-Instruct"
WHISPER   = "openai/whisper-small"
BART      = "facebook/bart-large-cnn"
DISTILBART= "sshleifer/distilbart-cnn-12-6"


# ---------- paths ----------

@pytest.fixture(scope="session")
def audio_path():
    if not AUDIO.exists():
        pytest.skip(f"audio asset missing: {AUDIO}")
    return str(AUDIO)


@pytest.fixture(scope="session")
def dataset_path():
    if not DATASET.exists():
        pytest.skip(f"dataset missing: {DATASET}")
    return str(DATASET)


# ---------- tokenizer / model (Qwen) ----------

@pytest.fixture(scope="session")
def qwen_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(QWEN)


@pytest.fixture(scope="session")
def qwen_model():
    """Read-only Qwen model. Do NOT mutate (e.g. with peft) — use fresh_qwen for that."""
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(QWEN, torch_dtype=torch.float32)


@pytest.fixture
def fresh_qwen():
    """Freshly-loaded Qwen tokenizer+model pair. Use when the test mutates the model."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(QWEN)
    model = AutoModelForCausalLM.from_pretrained(QWEN, torch_dtype=torch.float32)
    return tok, model


# ---------- pipelines (shared) ----------

@pytest.fixture(scope="session")
def asr_pipeline():
    from transformers import pipeline
    return pipeline("automatic-speech-recognition", model=WHISPER)


@pytest.fixture(scope="session")
def summarizer_bart():
    from transformers import pipeline
    return pipeline("summarization", model=BART)


@pytest.fixture(scope="session")
def summarizer_distilbart():
    from transformers import pipeline
    return pipeline("summarization", model=DISTILBART)


# ---------- capability flags ----------

def openai_key_available():
    return bool(os.environ.get("OPENAI_API_KEY"))


needs_openai = pytest.mark.skipif(
    not openai_key_available(),
    reason="requires OPENAI_API_KEY env var"
)

"""
ai_service.py
=============
Dịch vụ AI duy nhất — Singleton thread-safe cho LLM (essay_assistant_adapter).

Chỉ load model MỘT LẦN DUY NHẤT, dùng chung cho tất cả chức năng.
Sau khi load, LoRA được merge vào base model (merge_and_unload) để tăng tốc inference.

Cung cấp các hàm công khai:
    - classify_category(essay_text)                  → Phân loại danh mục (dùng sklearn pkl, rất nhanh)
    - score_essay_structured(essay_text, category)   → Chấm điểm, trả về dict {score, feedback, suggestions}
    - score_essay(essay_text)                        → Chấm điểm, trả về chuỗi text (dùng cho api_grade_essay)
    - chat_about_essay(user_message, chat_history)   → Chat tư vấn viết luận
"""

import gc
import json
import logging
import os
import pickle
import re
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Đường dẫn
# ---------------------------------------------------------------------------

_APP_DIR = Path(__file__).resolve().parent
_BASE_DIR = _APP_DIR.parent

# Model duy nhất được dùng
DEFAULT_ADAPTER_PATH = _APP_DIR / "essay_assistant_adapter"

# Sklearn models (nhỏ, load nhanh, không tốn RAM)
_CLASSIFIER_PATH = _BASE_DIR / "essay_classifier_model.pkl"
_VECTORIZER_PATH  = _BASE_DIR / "essay_vectorizer.pkl"

BASE_MODEL_NAME = os.getenv(
    "ESSAY_LLM_BASE_MODEL",
    "NousResearch/Meta-Llama-3-8B-Instruct"
)

CATEGORY_LABELS = {
    "Cong_nghe": "Công nghệ",
    "Kinh_te":   "Kinh tế",
    "Giao_duc":  "Giáo dục",
}

# ---------------------------------------------------------------------------
# Singleton LLM — Thread-safe
# ---------------------------------------------------------------------------

_lock      = threading.Lock()
_model     = None
_tokenizer = None
_load_error: str | None = None
_is_loaded: bool        = False

# Sklearn classifier (load lazy, chỉ 1 lần)
_sk_lock       = threading.Lock()
_sk_classifier = None
_sk_vectorizer = None
_sk_loaded     = False


# ---------------------------------------------------------------------------
# Load sklearn model (phân loại danh mục)
# ---------------------------------------------------------------------------

def _load_sklearn_once() -> None:
    global _sk_classifier, _sk_vectorizer, _sk_loaded
    try:
        import joblib
        _sk_vectorizer = joblib.load(str(_VECTORIZER_PATH))
        _sk_classifier = joblib.load(str(_CLASSIFIER_PATH))
        _sk_loaded = True
        logger.info("[AI-Service] Sklearn classifier đã load bằng joblib thành công.")
    except Exception as exc:
        logger.warning("[AI-Service] Không load được sklearn classifier: %s", exc)


def _get_sklearn():
    global _sk_loaded
    if not _sk_loaded:
        with _sk_lock:
            if not _sk_loaded:
                _load_sklearn_once()
    return _sk_classifier, _sk_vectorizer


# ---------------------------------------------------------------------------
# Load LLM (chỉ 1 lần)
# ---------------------------------------------------------------------------

def _load_model_once() -> None:
    global _model, _tokenizer, _load_error, _is_loaded

    adapter_path = Path(os.getenv("ESSAY_ADAPTER_PATH", str(DEFAULT_ADAPTER_PATH)))
    if not adapter_path.exists():
        _load_error = (
            f"Không tìm thấy thư mục adapter: {adapter_path}\n"
            "Hãy giải nén 'essay_assistant_adapter_final.zip' vào "
            f"'{DEFAULT_ADAPTER_PATH}' rồi khởi động lại server."
        )
        logger.error(_load_error)
        return

    logger.info("🚀 [AI-Service] Bắt đầu load LLM (chỉ 1 lần)...")
    logger.info("   Base model : %s", BASE_MODEL_NAME)
    logger.info("   Adapter    : %s", adapter_path)

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        _load_error = (
            f"Thiếu thư viện ML: {exc}. "
            "Chạy: pip install torch transformers peft accelerate"
        )
        logger.error(_load_error)
        return

    # Tối ưu bộ nhớ và số thread CPU
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        # Giới hạn thread PyTorch trên CPU để tránh thread thrashing và tranh chấp tài nguyên.
        # CPU 12 threads có 6 cores vật lý. Cấu hình 6 threads là điểm ngọt tối ưu nhất.
        torch.set_num_threads(6)
        logger.info("   ⚙️ Đã cấu hình tối ưu số thread PyTorch CPU về: %d", torch.get_num_threads())
    except Exception as t_err:
        logger.warning("   ⚠️ Không thể cấu hình thread PyTorch: %s", t_err)

    # 1. Load tokenizer
    try:
        # Patch tokenizer_config.json nếu tokenizer_class không hợp lệ (TokenizersBackend không tồn tại)
        _tc_path = adapter_path / "tokenizer_config.json"
        if _tc_path.exists():
            import json as _json
            with open(_tc_path, "r", encoding="utf-8") as _f:
                _tc = _json.load(_f)
            if _tc.get("tokenizer_class") == "TokenizersBackend":
                _tc["tokenizer_class"] = "PreTrainedTokenizerFast"
                with open(_tc_path, "w", encoding="utf-8") as _f:
                    _json.dump(_tc, _f, ensure_ascii=False, indent=2)
                logger.info("   🔧 Đã vá tokenizer_config.json: TokenizersBackend → PreTrainedTokenizerFast")

        tokenizer = AutoTokenizer.from_pretrained(str(adapter_path), use_fast=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        logger.info("   ✅ Tokenizer OK.")
    except Exception as exc:
        _load_error = f"Không thể load tokenizer: {exc}"
        logger.error(_load_error)
        return

    # 2. Load base model
    has_gpu = False
    try:
        import torch
        has_gpu = torch.cuda.is_available()
    except Exception:
        pass

    base_model     = None
    _is_quantized  = False   # Theo dõi để quyết định có merge LoRA không

    try:
        if has_gpu:
            # Ưu tiên GPU 4-bit (tiết kiệm VRAM nhất)
            try:
                from transformers import BitsAndBytesConfig
                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                base_model = AutoModelForCausalLM.from_pretrained(
                    BASE_MODEL_NAME,
                    quantization_config=bnb_cfg,
                    torch_dtype=torch.float16,
                    device_map={"": 0},
                    low_cpu_mem_usage=True,
                )
                _is_quantized = True
                logger.info("   ✅ Base model: GPU 4-bit NF4 (quantized — LoRA sẽ KHÔNG merge).")
            except (ImportError, ModuleNotFoundError):
                base_model = AutoModelForCausalLM.from_pretrained(
                    BASE_MODEL_NAME,
                    torch_dtype=torch.float16,
                    device_map={"": 0},
                    low_cpu_mem_usage=True,
                )
                logger.info("   ✅ Base model: GPU float16.")
            except Exception as exc_gpu:
                logger.warning("   ⚠️ GPU thất bại (%s), thử CPU...", exc_gpu)
                gc.collect()
                torch.cuda.empty_cache()
                base_model = None  # fall through CPU

        if base_model is None:
            raise RuntimeError("Chuyển sang CPU")

    except Exception:
        # Fallback CPU: INT8 → bfloat16 → float32
        logger.info("   🔄 Load model CPU (INT8 → bf16 → fp32)...")
        cpu_strategies = []
        try:
            from transformers import BitsAndBytesConfig as _BnB
            # INT8 quantize — KHÔNG merge LoRA (gây rounding errors)
            cpu_strategies.append((_BnB(load_in_8bit=True), None, "CPU INT8", True))
        except (ImportError, ModuleNotFoundError):
            pass
        import torch
        cpu_strategies += [
            (None, torch.bfloat16, "CPU bfloat16", False),
            (None, torch.float32,  "CPU float32",  False),
        ]
        loaded_cpu = False
        for bnb, dtype, label, is_quant in cpu_strategies:
            try:
                kw = dict(device_map="cpu", low_cpu_mem_usage=True)
                if bnb is not None:
                    kw["quantization_config"] = bnb
                else:
                    kw["torch_dtype"] = dtype
                base_model    = AutoModelForCausalLM.from_pretrained(BASE_MODEL_NAME, **kw)
                _is_quantized = is_quant
                logger.info("   ✅ Base model: %s%s.", label,
                            " (quantized — LoRA KHÔNG merge)" if is_quant else "")
                loaded_cpu = True
                break
            except Exception as exc_c:
                gc.collect()
                logger.warning("   ⚠️ %s thất bại: %s", label, exc_c)
                if label == "CPU float32":
                    _load_error = f"Không thể load model: {exc_c}"
                    logger.error(_load_error)
                    return
        if not loaded_cpu:
            return

    # 3. Áp dụng LoRA adapter
    try:
        peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))

        # merge_and_unload() chỉ an toàn với model KHÔNG quantize (float16/bf16/fp32)
        # Với quantized (INT4/INT8): merge gây rounding errors → bỏ qua
        if not _is_quantized:
            try:
                peft_model = peft_model.merge_and_unload()
                logger.info("   ✅ LoRA merged into base model (inference ~20-30%% nhanh hơn).")
            except Exception as merge_err:
                logger.warning("   ⚠️ merge_and_unload thất bại (%s), dùng PeftModel thường.", merge_err)
        else:
            logger.info("   ℹ️  LoRA giữ nguyên dạng PeftModel (model đang quantize — tránh rounding errors).")

        peft_model.eval()
        gc.collect()
        try:
            import torch as _t
            if _t.cuda.is_available():
                _t.cuda.empty_cache()
        except Exception:
            pass
        logger.info("   ✅ Adapter áp dụng thành công.")
    except Exception as exc:
        _load_error = f"Không thể load LoRA adapter: {exc}"
        logger.error(_load_error)
        return

    _tokenizer = tokenizer
    _model     = peft_model
    _is_loaded = True
    logger.info("🎉 [AI-Service] Model sẵn sàng!")


def _get_model_and_tokenizer():
    """Thread-safe double-checked locking."""
    global _is_loaded
    if not _is_loaded:
        with _lock:
            if not _is_loaded:
                _load_model_once()
    if not _is_loaded:
        raise RuntimeError(f"LLM chưa sẵn sàng. Nguyên nhân: {_load_error or 'Không rõ.'}")
    return _model, _tokenizer


# ---------------------------------------------------------------------------
# Động cơ tăng tốc GGUF qua Ollama (C++ Engine)
# ---------------------------------------------------------------------------

def _generate_via_ollama(prompt: str, max_new_tokens: int = 256, temperature: float = 0.7) -> str | None:
    """
    Gọi trực tiếp local API của Ollama để sinh từ cực nhanh bằng C++ (chạy trên CPU/GPU).
    Sử dụng /api/chat (Messages API) để Llama3 chat template được áp dụng đúng, tránh phản hồi rỗng.
    Trả về câu trả lời nếu thành công, None nếu Ollama offline hoặc mô hình chưa được tạo.
    """
    import urllib.request
    import urllib.error
    import json

    # Chuyển prompt text sang Messages API format (định dạng chat template Llama3 đúng)
    # Phân tích prompt có dạng "System: ...\nUser: ...\nAssistant:" thành messages array
    messages = []
    current_role = None
    current_content = []
    
    lines = prompt.split('\n')
    for line in lines:
        if line.startswith('System:'):
            if current_role:
                messages.append({'role': current_role, 'content': '\n'.join(current_content).strip()})
            current_role = 'system'
            current_content = [line[7:].strip()]
        elif line.startswith('User:'):
            if current_role:
                messages.append({'role': current_role, 'content': '\n'.join(current_content).strip()})
            current_role = 'user'
            current_content = [line[5:].strip()]
        elif line.startswith('Assistant:'):
            if current_role:
                messages.append({'role': current_role, 'content': '\n'.join(current_content).strip()})
            current_role = 'assistant'
            current_content = [line[10:].strip()]
        else:
            current_content.append(line)
    
    # Thêm phần nội dung cuối cùng
    if current_role and current_role != 'assistant':
        messages.append({'role': current_role, 'content': '\n'.join(current_content).strip()})
    
    # Nếu không parse được messages, gửi prompt thô vào như 1 user message
    if not messages:
        messages = [{'role': 'user', 'content': prompt}]
    
    url = "http://localhost:11434/api/chat"
    payload = {
        "model": "essay-assistant",
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": 0.9,
            "num_predict": max_new_tokens,
        }
    }

    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST'
        )
        # Timeout 180 giây để lần nạp mô hình đầu tiên vào RAM của Ollama có đủ thời gian chạy
        with urllib.request.urlopen(req, timeout=180) as response:
            res_body = response.read().decode('utf-8')
            data = json.loads(res_body)
            # /api/chat trả về message.content thay vì response
            reply = data.get("message", {}).get("content", "").strip()
            import re as _re
            reply = _re.sub(r'^\["|"\]$', '', reply)
            reply = _re.sub(r'\\n', '\n', reply)
            if reply:
                # Làm sạch nếu Ollama trả về JSON array ["..."]
                if reply.startswith('[') and reply.endswith(']'):
                    try:
                        parsed = json.loads(reply)
                        if isinstance(parsed, list) and parsed:
                            reply = ' '.join(str(x) for x in parsed)
                    except Exception:
                        pass
                return reply
    except Exception as exc:
        logger.debug("[_generate_via_ollama] Ollama chưa chạy hoặc chưa tạo model 'essay-assistant': %s", exc)
    return None


# ---------------------------------------------------------------------------
# Hàm generate nội bộ (Động cơ Lai / Hybrid Engine)
# ---------------------------------------------------------------------------

def _generate_text(prompt: str, max_new_tokens: int = 256, temperature: float = 0.7) -> str:
    # 1. Thử gọi qua Ollama trước để đạt tốc độ tối đa (10x-15x nhanh hơn) và tiết kiệm RAM tuyệt đối
    ollama_reply = _generate_via_ollama(prompt, max_new_tokens, temperature)
    if ollama_reply is not None:
        logger.info("[AI-Service] Phản hồi siêu tốc bằng Ollama (GGUF C++ Engine) ✅")
        return ollama_reply

    # 2. Dự phòng: Chuyển sang cơ chế nạp PyTorch truyền thống (Lazy load mô hình cục bộ)
    logger.info("[AI-Service] Ollama offline hoặc chưa nạp mô hình. Sử dụng cơ chế PyTorch dự phòng...")
    import torch

    model, tokenizer = _get_model_and_tokenizer()

    try:
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=1024,   # Giới hạn chặt để tránh OOM trên máy RAM thấp
        )
        device = next(model.parameters()).device
        input_ids      = inputs["input_ids"].to(device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
    except Exception as exc:
        raise RuntimeError(f"Lỗi tokenize: {exc}") from exc

    try:
        # inference_mode nhanh hơn no_grad (không lưu ctx cho autograd)
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                top_p=0.9 if temperature > 0 else None,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,  # Sử dụng KV Cache để tăng tốc độ sinh từ trên CPU
            )
    except Exception as exc:
        raise RuntimeError(f"Lỗi model.generate(): {exc}") from exc

    new_ids        = output_ids[0][input_ids.shape[-1]:]
    generated_text = tokenizer.decode(new_ids, skip_special_tokens=True)

    # Giải phóng bộ nhớ ngay sau generate
    del input_ids, output_ids, new_ids
    if attention_mask is not None:
        del attention_mask
    gc.collect()
    try:
        import torch as _t
        if _t.cuda.is_available():
            _t.cuda.empty_cache()
    except Exception:
        pass

    result = generated_text.strip()
    if not result:
        raise RuntimeError("Model trả về output rỗng — thử lại sau.")
    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_json_like(text: str):
    """Trích xuất JSON từ output thô của LLM."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    candidate = match.group(0)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        candidate = re.sub(r",\s*\}", "}", candidate)
        candidate = re.sub(r",\s*\]", "]", candidate)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            return None


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp_score(score: float) -> float:
    return max(0.0, min(10.0, float(score)))


# ---------------------------------------------------------------------------
# API 1: PHÂN LOẠI DANH MỤC (sklearn — nhanh, không tốn RAM GPU)
# ---------------------------------------------------------------------------

def classify_category(essay_text: str) -> str:
    """
    Phân loại bài luận vào một trong 3 danh mục: Cong_nghe, Kinh_te, Giao_duc.
    Dùng sklearn model pkl — rất nhanh, không cần GPU.

    Returns:
        str: Mã danh mục (Cong_nghe | Kinh_te | Giao_duc)
    """
    essay_text = str(essay_text).strip()[:3000]  # Giới hạn đầu vào

    clf, vec = _get_sklearn()
    if clf is not None and vec is not None:
        try:
            X = vec.transform([essay_text])
            pred = clf.predict(X)[0]
            return str(pred)
        except Exception as exc:
            logger.warning("[classify_category] sklearn thất bại: %s. Dùng LLM fallback.", exc)

    # Fallback: Dùng LLM nếu sklearn không có
    prompt = (
        "Phân loại bài luận tiếng Việt dưới đây vào đúng một trong 3 mã danh mục: "
        "Cong_nghe, Kinh_te, Giao_duc. "
        'Chỉ trả về JSON: {"category": "Giao_duc"}\n\n'
        f"Bài luận:\n{essay_text[:2000]}\n\nJSON:"
    )
    try:
        raw = _generate_text(prompt, max_new_tokens=40, temperature=0.0)
        parsed = _parse_json_like(raw)
        if parsed and parsed.get("category"):
            cat = str(parsed["category"]).strip()
            if cat in CATEGORY_LABELS:
                return cat
    except Exception as exc:
        logger.warning("[classify_category] LLM fallback thất bại: %s", exc)

    return "Giao_duc"  # Default cuối cùng


# ---------------------------------------------------------------------------
# API 2: CHẤM ĐIỂM CÓ CẤU TRÚC (dùng khi upload bài)
# ---------------------------------------------------------------------------

def score_essay_structured(essay_text: str, category_label: str = "") -> dict:
    """
    Chấm điểm bài luận, trả về dict {score, feedback, suggestions}.
    Dùng cho upload_essay view.
    """
    essay_text = str(essay_text).strip()
    if not essay_text:
        raise ValueError("Nội dung bài luận không được để trống.")

    essay_trimmed = essay_text[:3000]

    prompt = (
        "Bạn là giám khảo chấm bài luận học sinh tiếng Việt. "
        "Đọc bài luận và trả về JSON hợp lệ với đúng 2 khóa:\n"
        '  "score": số thực từ 0.0 đến 10.0,\n'
        '  "feedback": đoạn nhận xét ngắn bằng tiếng Việt (tối đa 3 câu).\n'
        "Chỉ trả về JSON, không giải thích thêm.\n\n"
        f"{'Danh mục: ' + category_label + chr(10) if category_label else ''}"
        f"Bài luận:\n{essay_trimmed}\n\n"
        "JSON:"
    )

    logger.info("[score_essay_structured] Chấm điểm (%d ký tự)...", len(essay_trimmed))
    # Không còn suggestions, JSON cực kỳ ngắn nên giảm max_new_tokens xuống 100 để tăng tốc tối đa
    raw = _generate_text(prompt, max_new_tokens=100, temperature=0.2)
    parsed = _parse_json_like(raw)

    if parsed:
        score    = _clamp_score(_safe_float(parsed.get("score"), default=5.0))
        feedback = str(parsed.get("feedback", "")).strip()
        return {"score": score, "feedback": feedback, "suggestions": []}

    # Fallback: parse thủ công bằng regex để trích xuất feedback sạch sẽ khỏi JSON bị lỗi
    score_m = re.search(r"(10(?:\.0+)?)|([0-9](?:\.\d+)?)", raw)
    score   = _clamp_score(_safe_float(score_m.group(0), default=5.0)) if score_m else 5.0
    
    feedback_m = re.search(r'"feedback"\s*:\s*"([^"]+)"', raw)
    if feedback_m:
        feedback = feedback_m.group(1).strip()
    else:
        # Nếu không tìm thấy key "feedback", làm sạch thô chuỗi JSON để hiển thị dễ nhìn hơn
        feedback = re.sub(r'[{}["\'\\]]', '', raw).strip()
        feedback = re.sub(r'\s+', ' ', feedback)[:400] or "Không thể phân tích nhận xét."

    return {
        "score":       score,
        "feedback":    feedback,
        "suggestions": [],
    }


# ---------------------------------------------------------------------------
# API 3: CHẤM ĐIỂM TEXT (dùng cho api_grade_essay endpoint)
# ---------------------------------------------------------------------------

def score_essay(essay_text: str) -> str:
    """
    Chấm điểm bài luận, trả về chuỗi text nhận xét của AI.
    Dùng cho POST /api/grade-essay/
    """
    essay_text = str(essay_text).strip()
    if not essay_text:
        raise ValueError("Nội dung bài luận không được để trống.")
    if len(essay_text) < 30:
        raise ValueError("Bài luận quá ngắn (tối thiểu 30 ký tự).")

    essay_trimmed = essay_text[:3000]
    prompt = (
        "System: Bạn là một trợ lý chấm bài luận chuyên nghiệp.\n"
        "User: Hãy chấm điểm và nhận xét bài luận sau đây:\n"
        f"{essay_trimmed}\n"
        "Assistant:"
    )

    logger.info("[score_essay] Chấm điểm (%d ký tự)...", len(essay_trimmed))
    # Tối ưu max_new_tokens từ 256 xuống 192 giúp giảm 25% thời gian tạo chữ trên CPU
    result = _generate_text(prompt, max_new_tokens=192, temperature=0.7)
    logger.info("[score_essay] Xong. Output: %d ký tự.", len(result))
    return result


# ---------------------------------------------------------------------------
# API 4: CHATBOX TƯ VẤN VIẾT LUẬN
# ---------------------------------------------------------------------------

def chat_about_essay(user_message: str, chat_history: list) -> str:
    """
    Trò chuyện tư vấn viết luận, nhớ ngữ cảnh từ lịch sử hội thoại.
    Dùng cho POST /api/chatbox/
    """
    user_message = str(user_message).strip()
    if not user_message:
        raise ValueError("Tin nhắn không được để trống.")

    if not isinstance(chat_history, list):
        chat_history = []

    system_prompt = (
        "Bạn là chuyên gia tư vấn viết luận học thuật với hơn 10 năm kinh nghiệm. "
        "Bạn am hiểu cấu trúc luận văn, phương pháp nghiên cứu, và kỹ năng trình bày tiếng Việt. "
        "Tư vấn chi tiết, rõ ràng, thực tiễn. "
        "Nếu người dùng cung cấp nội dung, hãy nhận xét cụ thể từng phần."
    )

    # Giới hạn 6 cặp (12 phần tử) gần nhất để tránh OOM
    recent_history = chat_history[-12:] if len(chat_history) > 12 else chat_history

    parts = [f"System: {system_prompt}"]
    for turn in recent_history:
        role    = str(turn.get("role", "")).strip().lower()
        content = str(turn.get("content", "")).strip()
        if not content:
            continue
        if role == "user":
            parts.append(f"User: {content}")
        elif role == "assistant":
            parts.append(f"Assistant: {content}")

    parts.append(f"User: {user_message}")
    parts.append("Assistant:")
    prompt = "\n".join(parts)

    logger.info("[chat_about_essay] message='%s...' history=%d", user_message[:60], len(chat_history))
    # Tối ưu max_new_tokens từ 256 xuống 192 để tăng tốc độ phản hồi chat đáng kể trên CPU
    response = _generate_text(prompt, max_new_tokens=192, temperature=0.7)
    logger.info("[chat_about_essay] Xong. Response: %d ký tự.", len(response))
    return response

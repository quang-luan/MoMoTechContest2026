import os
import modal

app = modal.App("moneymind-nf4-server")

# Cache weights của Qwen2.5-7B + LoRA vào Volume để cold start nhanh
hf_cache_vol = modal.Volume.from_name("hf-model-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi>=0.115.0",
        "uvicorn[standard]>=0.32.0",
        "torch>=2.4.0",
        "transformers>=4.45.0",
        "peft>=0.13.0",
        "bitsandbytes>=0.44.0",
        "accelerate>=1.0.0",
        "pydantic>=2.9.0",
        "huggingface_hub>=0.25.0",
    )
    .env({"HF_HOME": "/root/.cache/huggingface"})
)

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
NLU_ADAPTER = "YOUR_HF_USERNAME/moneymind-nlu-parser-qlora"
GUIDE_ADAPTER = "YOUR_HF_USERNAME/moneymind-guide-qlora"


@app.cls(
    image=image,
    gpu="T4",
    volumes={"/root/.cache/huggingface": hf_cache_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],  # Bỏ dòng này nếu repo Public
    scaledown_window=300,  # Giữ GPU sống 5 phút sau request cuối để tránh cold start liên tục
    timeout=600,
)
@modal.concurrent(max_inputs=10)
class NF4Server:
    @modal.enter()
    def load_models(self):
        import threading
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        hf_token = os.getenv("HF_TOKEN")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            BASE_MODEL, trust_remote_code=True, token=hf_token
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            device_map="auto",
            quantization_config=bnb_config,
            torch_dtype=torch.float16,
            token=hf_token,
        )
        self.model = PeftModel.from_pretrained(
            base_model, NLU_ADAPTER, adapter_name="nlu_parser", token=hf_token
        )
        self.model.load_adapter(GUIDE_ADAPTER, adapter_name="guide", token=hf_token)
        self.model.eval()
        self.gen_lock = threading.Lock()
        self.adapters = {"nlu_parser", "guide"}

    @modal.asgi_app()
    def fastapi_app(self):
        import json
        import threading
        import time
        import uuid
        from typing import Any
        import torch
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import StreamingResponse
        from pydantic import BaseModel
        from transformers import TextIteratorStreamer

        web_app = FastAPI(title="MoneyMind NF4 Multi-LoRA Server")

        class ChatRequest(BaseModel):
            model: str
            messages: list[dict[str, str]]
            max_tokens: int = 4096
            temperature: float = 0.1
            top_p: float = 0.5
            repetition_penalty: float = 1.0
            stream: bool = False
            structured_outputs: dict[str, Any] | None = None

        def _build_inputs(messages: list[dict[str, str]]):
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            return self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        def _gen_kwargs(req: ChatRequest, inputs: dict[str, Any], streamer=None):
            do_sample = req.temperature > 0.0
            kwargs: dict[str, Any] = {
                **inputs,
                "max_new_tokens": req.max_tokens,
                "do_sample": do_sample,
                "repetition_penalty": req.repetition_penalty,
                "pad_token_id": self.tokenizer.eos_token_id,
            }
            if do_sample:
                kwargs["temperature"] = req.temperature
                kwargs["top_p"] = req.top_p
            if streamer is not None:
                kwargs["streamer"] = streamer
            return kwargs

        @web_app.get("/v1/models")
        def list_models():
            return {
                "object": "list",
                "data": [{"id": name, "object": "model"} for name in sorted(self.adapters)],
            }

        @web_app.post("/v1/chat/completions")
        def chat_completions(req: ChatRequest):
            if req.model not in self.adapters:
                raise HTTPException(status_code=404, detail=f"Unknown adapter: {req.model}")

            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if req.stream:
                def sse_stream():
                    with self.gen_lock:
                        self.model.set_adapter(req.model)
                        inputs = _build_inputs(req.messages)
                        streamer = TextIteratorStreamer(
                            self.tokenizer, skip_prompt=True, skip_special_tokens=True
                        )
                        kwargs = _gen_kwargs(req, inputs, streamer=streamer)
                        thread = threading.Thread(target=self.model.generate, kwargs=kwargs)
                        thread.start()
                        for token in streamer:
                            if not token:
                                continue
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        thread.join()
                    yield "data: [DONE]\n\n"

                return StreamingResponse(sse_stream(), media_type="text/event-stream")

            with self.gen_lock:
                self.model.set_adapter(req.model)
                inputs = _build_inputs(req.messages)
                kwargs = _gen_kwargs(req, inputs)
                with torch.no_grad():
                    out_ids = self.model.generate(**kwargs)
            new_tokens = out_ids[0][inputs["input_ids"].shape[1]:]
            content = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            return {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            }

        return web_app
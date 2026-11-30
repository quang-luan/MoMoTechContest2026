# MoneyMind — Dev Run & Postman Testing Guide

This guide covers starting both servers (the Colab T4 multi-LoRA vLLM server and the local FastAPI orchestrator) and testing the full Layer 1 → Layer 2 → Layer 3 pipeline in Postman.

---

## 1. Start the vLLM Server (Google Colab T4)

1. Upload or open `finance_simulator/src/colab/serve_vllm.ipynb` in Google Colab.
2. Set the runtime to **GPU (T4)** (`Runtime -> Change runtime type -> T4 GPU`).
3. Run all cells in order:
   - Mounts Google Drive and installs `requirements.txt` + `cloudflared`.
   - Starts one `vllm.entrypoints.openai.api_server` instance with `Qwen/Qwen2.5-7B-Instruct-AWQ` (`--max-model-len 8192`, `--enable-lora --max-lora-rank 16`) and loads both LoRA adapters:
     - `nlu_parser` (Layer 1)
     - `guide` (Layer 3)
   - Starts `cloudflared tunnel --url http://127.0.0.1:8000` and prints a public URL:
     ```text
     VLLM_BASE_URL=https://<random-subdomain>.trycloudflare.com/v1
     ```
4. Copy the printed `VLLM_BASE_URL` (keep the Colab cell running).

> **Note**: If `vllm` fails to start, inspect `/content/vllm.log` in Colab.

---

## 2. Start the FastAPI Backend (Local Machine)

From `finance_simulator/`:

```powershell
cd c:\Users\LENOVO\Documents\MoMoTechday2026\finance_simulator
pip install -r requirements-api.txt
```

Set environment variables (PowerShell) and start `uvicorn`:

```powershell
$env:VLLM_BASE_URL="https://<your-tunnel-url>.trycloudflare.com/v1"
$env:VLLM_API_KEY="EMPTY"
$env:VLLM_NLU_MODEL="nlu_parser"
$env:VLLM_GUIDE_MODEL="guide"
$env:CORS_ORIGINS="http://localhost:5173,http://localhost:3000"

uvicorn src.api.main:app --reload --port 8080
```

> Every time you restart the Colab tunnel, update `$env:VLLM_BASE_URL` and restart `uvicorn`.

---

## 3. Test the Pipeline in Postman

### Step 1: Health Check
- **Method & URL**: `GET http://127.0.0.1:8080/health`
- **Expected Response (`200 OK`)**:
  ```json
  { "status": "ok" }
  ```

---

### Step 2: Start a Session (Layer 1 — Turn 1)
- **Method & URL**: `POST http://127.0.0.1:8080/api/v1/sessions`
- **Headers**: `Content-Type: application/json`
- **Body (`raw` → `JSON`)**:
  ```json
  {
    "user_context": {
      "baseline_cashflow": {
        "required_income_monthly": 30000000,
        "required_income_type": "gross",
        "required_initial_reserve": 20000000,
        "system_variable_inflation_annual": 0.038
      },
      "existing_debts": [
        {
          "required_name": "Vay tiêu dùng tín chấp",
          "required_monthly": 2500000,
          "system_variable_start_month": 1,
          "required_end_month": 3,
          "required_monthly_interest_rate": 0.014
        }
      ]
    },
    "initial_message": "Mình dự định mua điện thoại giá 60000000. Trả trước 10000000. Trả góp 5000000 1 tháng trong vòng 10 tháng với lãi suất 1% 1 tháng.",
    "auto_generate_guide": false
  }
  ```
- **What to check**:
  - Save `session_id` from the JSON response.
  - `status` is `"collecting_info"` and `reply` contains Layer 1's follow-up question.

---

### Step 3: Answer Follow-up Questions (Layer 1 → Layer 2)
Repeat this request until `status` changes from `"collecting_info"` to `"ready_for_guide"`:
- **Method & URL**: `POST http://127.0.0.1:8080/api/v1/sessions/<session_id>/message`
- **Headers**: `Content-Type: application/json`
- **Body (`raw` → `JSON`)**:
  ```json
  {
    "message": "Mình ở trọ tại TP.HCM, thuê nhà 2 triệu/tháng, đi lại 1 triệu/tháng, ăn uống 4 triệu/tháng, chưa có gia đình hay con nhỏ, không có sự kiện chi tiêu đột xuất nào.",
    "auto_generate_guide": false
  }
  ```
- **What to check**:
  - If Layer 1 asks another follow-up: `status` stays `"collecting_info"` and `reply` has the next question → send another `/message`.
  - Once Layer 1 emits valid JSON: `status` becomes `"ready_for_guide"`, `reply` is `null`, and `layer1_output` + `layer2_output` (12-month `timeline`, `summary`, `what_if_scenarios`) are returned automatically.

> **Tip**: Setting `"auto_generate_guide": true` on this request will also run Layer 3 in the same call and return `status: "completed"` with `layer3_markdown`.

---

### Step 4: Generate Layer 3 Coaching Report
Once `status === "ready_for_guide"`:

- **Option A — Standard JSON (easiest in Postman)**:
  - **Method & URL**: `POST http://127.0.0.1:8080/api/v1/sessions/<session_id>/guide`
  - **Body**: None
  - **Expected Response (`200 OK`)**: `status: "completed"`, `layer2_output`, and the 5-section Markdown report in `layer3_markdown`.

- **Option B — SSE Stream (used by React)**:
  - **Method & URL**: `GET http://127.0.0.1:8080/api/v1/sessions/<session_id>/guide/stream`
  - Streams `data: {"token": "..."}` events followed by `data: {"done": true}`.

---

### Step 5: Inspect Session Anytime (Optional)
- **Method & URL**: `GET http://127.0.0.1:8080/api/v1/sessions/<session_id>`
- Optional query param: `?include_layer1=false` to omit `layer1_output`.

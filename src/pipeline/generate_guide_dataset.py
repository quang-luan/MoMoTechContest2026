"""Generate and validate synthetic fine-tuning dataset for the Layer 3 Financial Coach LLM."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from pipeline.layer_2 import run_layer_2

OUT_PATH = _SRC_DIR / "data" / "guide" / "guide_train.jsonl"
EVAL_OUT_PATH = _SRC_DIR / "data" / "guide" / "guide_eval.jsonl"

SYSTEM_PROMPT = (
    "Bạn là chuyên gia phân tích và tư vấn tài chính cá nhân tại Việt Nam. "
    "Nhiệm vụ của bạn là đọc dữ liệu mô phỏng tài chính 12 tháng (JSON từ Layer 2) và viết báo cáo tư vấn chuẩn xác gồm đúng 5 phần:\n"
    "1. ### 1. Giải thích ngắn gọn các chỉ số (Metrics) được sử dụng\n"
    "2. ### 2. Tổng quan tình trạng tài chính hiện tại\n"
    "3. ### 3. Mô phỏng hồ sơ tài chính cá nhân 12 tháng tới (bảng đủ 12 hàng T+1 đến T+12, không gộp hàng)\n"
    "4. ### 4. Phân tích kịch bản giả định (What-if Scenario) và tác động\n"
    "5. ### 5. Hướng dẫn hành động cá nhân hóa (Coaching)\n\n"
    "Bộ Metrics & Coach Rules bắt buộc áp dụng:\n"
    "- Housing: 25–39% gross income (vượt ngưỡng -> khuyên chuyển sang nhà nhỏ hơn/giá thuê thấp hơn).\n"
    "- Transportation: 10–15% gross income (tính đủ bảo hiểm, bảo dưỡng, trả góp xe, gửi xe; vượt ngưỡng -> đi phương tiện công cộng, đi chung xe, dùng thẻ hoàn tiền xăng dầu).\n"
    "- Healthcare: 2–5% gross income.\n"
    "- Food: 8–15% gross income hoặc ~12% tổng chi tiêu (vượt ngưỡng -> lập danh sách mua sắm, săn sale/coupon điện tử).\n"
    "- Childcare: 7–10% gross income.\n"
    "- Savings Rate: mục tiêu 15–20% (Net Cashflow / Net Income).\n"
    "- Restaurants & Entertainment: thuộc nhóm Wants; Restaurants -> hạn chế ăn ngoài/đặt đồ, xem menu & giá trước; Entertainment -> kiểm kê và hủy gói đăng ký không dùng.\n"
    "- DTI (trên Net Income): <30% Safe, 30%–40% Watch, >40% High Risk.\n"
    "- Runway: mục tiêu 3–6 tháng; <3 tháng -> ưu tiên tăng quỹ khẩn cấp/hoãn chi đột xuất; quá dư (>6–12 tháng) -> phân bổ đầu tư.\n"
    "- 50/30/20: Needs <=50%, Wants <=30%, Savings & Debt >=20%."
)


def fmt_vnd(val: int | float) -> str:
    return f"{int(round(val)):,}".replace(",", ".")


def fmt_pct(ratio: float) -> str:
    return f"{ratio * 100:.1f}".replace(".", ",") + "%"


def fmt_runway(val: float) -> str:
    return f"{val:.2f}".replace(".", ",")


def _make_layer1(
    income_monthly: int,
    income_type: str,
    initial_reserve: int,
    inflation_annual: float = 0.038,
    confidence_level: str = "high",
    is_estimated: bool = False,
    housing: int | None = 0,
    transport_total: int | None = 0,
    healthcare: int | None = None,
    food: int | None = None,
    restaurants: int | None = None,
    entertainment: int | None = None,
    childcare_num: int = 0,
    childcare_exp: int | None = 0,
    savings: int | None = None,
    existing_debts: list[dict[str, Any]] | None = None,
    purchase_name: str = "Laptop",
    total_price: int = 30_000_000,
    down_payment: int = 5_000_000,
    monthly_inst: int = 2_500_000,
    inst_months: int = 10,
    inst_rate: float = 0.0,
    can_delay: bool | None = True,
    min_budget: int | None = None,
    one_off_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    housing_status = "renting" if (housing or 0) > 0 else "with_family"
    return {
        "user_intent": "evaluate_purchase",
        "baseline_cashflow": {
            "required_income_monthly": income_monthly,
            "required_income_type": income_type,
            "required_initial_reserve": initial_reserve,
            "system_variable_inflation_annual": inflation_annual,
        },
        "expense_breakdown": {
            "tier_used": 1,
            "data_source": "estimated" if is_estimated else "user_input",
            "is_estimated": is_estimated,
            "fixed_expenses_total": None,
            "variable_expenses_total": None,
            "housing_status": housing_status,
            "housing": housing,
            "transportation": {
                "required_transport_mode": "personal" if (transport_total or 0) > 0 else "public",
                "required_total": transport_total,
                "required_car_payment": 0,
                "required_insurance": 100_000 if (transport_total or 0) > 0 else 0,
                "required_maintenance": 200_000 if (transport_total or 0) > 0 else 0,
                "required_parking_fee": 200_000 if (transport_total or 0) > 0 else 0,
                "required_fuel": max(0, (transport_total or 0) - 500_000) if (transport_total or 0) > 0 else 0,
                "is_estimated": is_estimated,
            },
            "healthcare": healthcare,
            "food": food,
            "restaurants": restaurants,
            "entertainment": entertainment,
            "childcare": {
                "number_of_child": childcare_num,
                "childcare_expense": childcare_exp,
            },
            "savings": savings,
        },
        "existing_debts": existing_debts or [],
        "new_purchase": {
            "name": purchase_name,
            "required_total_price": total_price,
            "required_down_payment": down_payment,
            "required_monthly_installment": monthly_inst,
            "required_installment_months": inst_months,
            "required_monthly_interest_rate": inst_rate,
            "system_variable_start_month": 1,
            "purpose": "work_efficiency",
            "purpose_detail": f"Phục vụ công việc và sinh hoạt ({purchase_name})",
            "expected_extra_income": 0,
            "flexibility": {
                "is_essential": not bool(can_delay),
                "can_delay": can_delay,
                "min_budget": min_budget,
            },
        },
        "one_off_events": one_off_events or [],
        "household_context": {
            "city": "TP.HCM",
            "has_partner": childcare_num > 0,
            "dependents_count": childcare_num,
        },
        "confidence_metadata": {
            "confidence_level": confidence_level,
            "estimated_fields": ["food", "restaurants"] if is_estimated else [],
            "missing_high_impact_fields": [],
        },
    }


def build_20_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 diverse scenarios covering Safe, Watch, and High Risk profiles."""
    return [
        # --- SAFE (7 scenarios: no triggered_flags, no category_flags, DTI < 30%, Runway >= 3, Food <= 12% expense, Savings >= 15% gross) ---
        _make_layer1(50_000_000, "gross", 100_000_000, 0.035, "high", False, 10_000_000, 3_000_000, 1_000_000, 2_000_000, 2_000_000, 1_500_000, 0, 0, 8_000_000, [], "MacBook Pro 14", 32_000_000, 8_000_000, 2_000_000, 12, 0.0, True, 22_000_000, []),
        _make_layer1(60_000_000, "gross", 130_000_000, 0.038, "high", False, 12_000_000, 4_000_000, 1_500_000, 2_500_000, 2_500_000, 2_000_000, 1, 4_000_000, 10_000_000, [], "Xe máy SH Mode", 50_000_000, 10_000_000, 4_000_000, 10, 0.0, True, 35_000_000, []),
        _make_layer1(100_000_000, "gross", 250_000_000, 0.036, "high", False, 20_000_000, 6_000_000, 2_500_000, 4_000_000, 4_000_000, 3_000_000, 2, 7_000_000, 16_000_000, [], "Cải tạo phòng khách", 90_000_000, 30_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(40_000_000, "net", 95_000_000, 0.038, "high", False, 8_000_000, 2_500_000, 800_000, 1_500_000, 1_500_000, 1_000_000, 0, 0, 7_500_000, [], "iPad Pro M4", 28_000_000, 10_000_000, 2_000_000, 9, 0.0, True, 18_000_000, []),
        _make_layer1(55_000_000, "net", 120_000_000, 0.032, "high", False, 11_000_000, 3_500_000, 1_200_000, 2_200_000, 2_000_000, 1_500_000, 0, 0, 10_000_000, [], "Máy ảnh Sony A7 IV", 52_000_000, 16_000_000, 3_000_000, 12, 0.0, True, 35_000_000, []),
        _make_layer1(80_000_000, "net", 190_000_000, 0.04, "high", False, 16_000_000, 5_000_000, 2_000_000, 3_000_000, 3_000_000, 2_000_000, 1, 5_000_000, 15_000_000, [], "Khóa học MBA", 84_000_000, 24_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(36_000_000, "gross", 80_000_000, 0.035, "high", False, 7_000_000, 2_000_000, 700_000, 1_200_000, 1_200_000, 800_000, 0, 0, 6_000_000, [], "Laptop Dell XPS", 28_000_000, 8_000_000, 2_000_000, 10, 0.0, True, 20_000_000, []),

        # --- WATCH / CAN_LUU_Y (7 scenarios) ---
        _make_layer1(30_000_000, "gross", 20_000_000, 0.038, "medium", False, 2_000_000, 1_000_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp điện thoại", "required_monthly": 2_500_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Laptop Gaming", 60_000_000, 10_000_000, 5_000_000, 10, 0.0, True, 35_000_000, [{"name": "Du lịch", "month": 1, "amount": 10_000_000}]),
        _make_layer1(25_000_000, "net", 22_000_000, 0.038, "medium", True, 5_500_000, 2_000_000, 500_000, 3_000_000, 1_500_000, 1_000_000, 0, 0, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_000_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.011}], "iPhone 16 Pro Max", 34_000_000, 4_000_000, 5_000_000, 6, 0.0, True, 22_000_000, []),
        _make_layer1(32_000_000, "net", 30_000_000, 0.04, "high", False, 7_000_000, 2_500_000, 800_000, 3_500_000, 2_000_000, 1_500_000, 0, 0, 3_000_000, [{"required_name": "Vay tín chấp", "required_monthly": 4_000_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.012}], "PC Workstation", 42_000_000, 6_000_000, 6_000_000, 6, 0.0, True, 28_000_000, [{"name": "Khám sức khỏe", "month": 3, "amount": 6_000_000}]),
        _make_layer1(22_000_000, "net", 18_000_000, 0.035, "medium", False, 4_500_000, 1_500_000, None, 2_500_000, None, None, 0, 0, None, [], "Xe máy điện Klara S", 36_000_000, 6_000_000, 3_000_000, 10, 0.0, True, 24_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 5_500_000}]),
        _make_layer1(40_000_000, "gross", 35_000_000, 0.038, "high", False, 8_000_000, 3_000_000, 1_000_000, 4_000_000, 2_000_000, 1_500_000, 1, 3_500_000, 3_000_000, [{"required_name": "Trả góp nội thất", "required_monthly": 3_500_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Tủ lạnh & Máy giặt", 34_000_000, 4_000_000, 5_000_000, 6, 0.0, True, 22_000_000, []),
        _make_layer1(20_000_000, "net", 25_000_000, 0.038, "medium", True, 4_000_000, 1_500_000, 400_000, 2_500_000, 1_000_000, 800_000, 0, 0, 2_000_000, [], "Khóa học Data", 24_000_000, 4_000_000, 2_000_000, 10, 0.0, False, None, [{"name": "Bảo hiểm nhân thọ", "month": 4, "amount": 8_000_000}]),
        _make_layer1(36_000_000, "net", 28_000_000, 0.042, "high", False, 7_500_000, 2_500_000, 700_000, 3_500_000, 2_500_000, 2_000_000, 0, 0, 4_000_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 3_000_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "Xe máy Vespa", 68_000_000, 8_000_000, 5_000_000, 12, 0.0, True, 40_000_000, [{"name": "Du lịch", "month": 5, "amount": 7_000_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(15_000_000, "net", 8_000_000, 0.04, "high", False, 6_500_000, 2_500_000, 500_000, 3_000_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 3_000_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro Max", 35_000_000, 5_000_000, 5_000_000, 6, 0.0, True, 20_000_000, [{"name": "Đám cưới", "month": 2, "amount": 4_000_000}]),
        _make_layer1(12_000_000, "net", 6_000_000, 0.038, "high", False, 5_500_000, 2_200_000, 400_000, 2_500_000, 1_000_000, 800_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 2_500_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop Gaming", 28_000_000, 4_000_000, 4_000_000, 6, 0.0, True, 18_000_000, [{"name": "Về quê", "month": 3, "amount": 3_500_000}]),
        _make_layer1(22_000_000, "gross", 10_000_000, 0.045, "high", False, 9_000_000, 3_500_000, 800_000, 3_800_000, 1_500_000, 1_200_000, 1, 2_500_000, 0, [{"required_name": "Vay tín chấp", "required_monthly": 4_000_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.014}], "Xe máy SH Mode", 60_000_000, 10_000_000, 5_000_000, 10, 0.0, True, 35_000_000, [{"name": "Học phí", "month": 2, "amount": 5_000_000}]),
        _make_layer1(18_000_000, "net", 7_000_000, 0.038, "medium", False, 7_500_000, 3_000_000, 600_000, 3_200_000, 1_200_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 5_000_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.008}], "Máy ảnh Sony", 40_000_000, 4_000_000, 3_000_000, 12, 0.0, False, None, []),
        _make_layer1(10_000_000, "net", 4_500_000, 0.04, "high", False, 4_500_000, 1_800_000, 300_000, 2_000_000, 800_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 1_500_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Vision", 36_000_000, 4_000_000, 3_200_000, 10, 0.0, True, 22_000_000, [{"name": "Sửa xe", "month": 1, "amount": 2_500_000}]),
        _make_layer1(26_000_000, "net", 9_000_000, 0.048, "high", False, 11_000_000, 4_200_000, 900_000, 4_500_000, 2_000_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 6_000_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo nội thất", 58_000_000, 8_000_000, 5_000_000, 10, 0.0, True, 30_000_000, [{"name": "Du lịch", "month": 4, "amount": 6_000_000}]),
    ]


def _risk_label(risk_level: str) -> str:
    return {
        "AN_TOAN": "An toàn (SAFE)",
        "SAFE": "An toàn (SAFE)",
        "CAN_LUU_Y": "Cần lưu ý (CAN_LUU_Y)",
        "CAN_DIEU_CHINH": "Rủi ro cao / Cần điều chỉnh (CAN_DIEU_CHINH)",
        "RUI_RO_CAO": "Rủi ro cao (HIGH_RISK)",
        "HIGH_RISK": "Rủi ro cao (HIGH_RISK)",
    }.get(risk_level, risk_level)


def generate_assistant_report(data: dict[str, Any]) -> str:
    """Render the exact 5-section Vietnamese coaching report from Layer 2 output."""
    a = data["assumptions"]
    s = data["summary"]
    e = data["expense_health_ratios"]
    alloc = data["allocation_50_30_20"]
    tl = data["timeline"]
    wif = data["what_if_scenarios"]

    net_inc = tl[0]["income"]
    gross_note = (
        f"Thu nhập gross **{fmt_vnd(a['income_monthly'])}đ/tháng** (quy đổi ròng ~**{fmt_vnd(net_inc)}đ/tháng**)"
        if a["income_type"] == "gross"
        else f"Thu nhập ròng **{fmt_vnd(a['income_monthly'])}đ/tháng** (ước tính gross ~**{fmt_vnd(a['estimated_gross_income'] or a['income_monthly'])}đ/tháng**)"
    )

    # Section 1
    s1 = (
        "### 1. Giải thích ngắn gọn các chỉ số (Metrics) được sử dụng\n\n"
        f"Báo cáo dưới đây đánh giá sức khỏe tài chính dựa trên {gross_note}, quỹ dự phòng ban đầu **{fmt_vnd(a['initial_reserve'])}đ** và lạm phát dự kiến **{fmt_pct(a['inflation_annual'])}/năm**:\n"
        "* **Expense Health Ratios (Tỷ lệ chi tiêu chuẩn trên thu nhập):** Nhà ở (Housing) chuẩn **25–39%** gross; Đi lại (Transportation) **10–15%** gross; Y tế (Healthcare) **2–5%** gross; Thực phẩm (Food) **8–15%** gross (hoặc **~12%** tổng chi tiêu); Nuôi con (Childcare) **7–10%** gross.\n"
        "* **DTI (Debt-to-Income trên thu nhập ròng):** Tổng nghĩa vụ trả nợ hàng tháng / thu nhập ròng. Ngưỡng chuẩn: **<30%** An toàn, **30%–40%** Cần lưu ý, **>40%** Rủi ro cao.\n"
        "* **Net Cashflow & Savings Rate:** Dòng tiền ròng hàng tháng và tỷ lệ tiết kiệm (`Dòng tiền ròng / Thu nhập ròng`), mục tiêu **15–20%** trở lên.\n"
        "* **Emergency Fund Coverage (Runway):** Số tháng quỹ dự phòng cuối kỳ đủ trang trải chi phí thiết yếu + trả nợ của tháng đó, mục tiêu **3–6 tháng**.\n"
        "* **Quy tắc 50/30/20:** Needs (thiết yếu) **≤ 50%**, Wants (mong muốn & chi đột xuất) **≤ 30%**, Savings & Debt (tích lũy & trả nợ) **≥ 20%**."
    )

    # Section 2
    flags_txt = (
        "Không có cờ cảnh báo nào được kích hoạt."
        if not s["triggered_flags"]
        else "\n".join(
            f"  * `{fl['code']}` ({fl['severity']}): giá trị thực tế **{fl['actual_value']}** so với ngưỡng **{fl['threshold']}** tại {', '.join(fl['months'])}."
            for fl in s["triggered_flags"]
        )
    )
    cat_flags = e.get("category_flags", [])
    cat_txt = (
        "Không có hạng mục chi tiêu nào vượt ngưỡng cảnh báo."
        if not cat_flags
        else ", ".join(f"`{cf}`" for cf in cat_flags)
    )
    null_fields = [k for k in ("housing_pct", "transportation_pct", "healthcare_pct", "food_pct", "restaurants_pct", "entertainment_pct", "planned_savings_pct") if e.get(k) is None]
    conf_note = (
        f"Độ tin cậy dữ liệu: **{a['confidence_level']}** (`is_expense_estimated = {str(a['is_estimated'] if 'is_estimated' in a else a['is_expense_estimated']).lower()}`)."
        + (f" Các chỉ số chưa có dữ liệu chi tiết (`null`): {', '.join(f'`{nf}`' for nf in null_fields)}." if null_fields else " Dữ liệu chi tiêu đã được khai báo đầy đủ.")
    )

    neg_txt = (
        "Không có tháng nào âm dòng tiền."
        if not s["negative_cashflow_months"]
        else f"Có tháng âm dòng tiền: **{', '.join(s['negative_cashflow_months'])}**."
    )

    s2 = (
        "### 2. Tổng quan tình trạng tài chính hiện tại\n\n"
        f"* **Xếp hạng rủi ro tổng thể:** **{_risk_label(s['risk_level'])}**.\n"
        f"* **Điểm nổi bật:** Đỉnh DTI đạt **{fmt_pct(s['peak_dti'])}** (tại {s['peak_dti_months']}, trạng thái `{s['dti_status']}`); "
        f"Runway khởi điểm **{fmt_runway(s['initial_runway_months'])} tháng**, thấp nhất **{fmt_runway(s['lowest_runway_months'])} tháng** tại **{s['lowest_reserve_month']}** (quỹ thấp nhất **{fmt_vnd(s['lowest_reserve'])}đ**, trạng thái `{s['runway_status']}`); "
        f"Tỷ lệ tiết kiệm trung bình **{fmt_pct(s['avg_savings_rate'])}** (`{s['savings_rate_status']}`). {neg_txt}\n"
        f"* **Phân bổ 50/30/20:** Giai đoạn cơ sở đạt Needs **{fmt_pct(alloc['baseline']['needs_pct'])}** / Wants **{fmt_pct(alloc['baseline']['wants_pct'])}** / Savings & Debt **{fmt_pct(alloc['baseline']['savings_and_debt_pct'])}**; "
        f"tháng căng nhất (**{alloc['worst_month']['month']}**) là **{fmt_pct(alloc['worst_month']['needs_pct'])}** / **{fmt_pct(alloc['worst_month']['wants_pct'])}** / **{fmt_pct(alloc['worst_month']['savings_and_debt_pct'])}**.\n"
        f"* **Cảnh báo kích hoạt (`triggered_flags`):**\n{flags_txt}\n"
        f"* **Cảnh báo hạng mục (`category_flags`):** {cat_txt}\n"
        f"* **Lưu ý độ tin cậy:** {conf_note}"
    )

    # Section 3
    header = (
        "| Tháng | Thu nhập ròng | Chi cố định (có lạm phát) | Chi biến đổi | Nợ hiện tại | Trả góp mới | Chi đột xuất | Dòng tiền ròng | Tỷ lệ tiết kiệm | Dự phòng đầu kỳ | Dự phòng cuối kỳ | DTI | Runway (tháng) |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    t_rows = []
    for row in tl:
        t_rows.append(
            f"| {row['month']} | {fmt_vnd(row['income'])} | {fmt_vnd(row['fixed_cost_inflated'])} | "
            f"{fmt_vnd(row['variable_cost_inflated'])} | {fmt_vnd(row['existing_debt'])} | "
            f"{fmt_vnd(row['new_installment'])} | {fmt_vnd(row['one_off_outflow'])} | "
            f"{fmt_vnd(row['net_cashflow'])} | {fmt_pct(row['savings_rate'])} | "
            f"{fmt_vnd(row['opening_reserve'])} | {fmt_vnd(row['closing_reserve'])} | "
            f"{fmt_pct(row['dti'])} | {fmt_runway(row['emergency_fund_coverage_months'])} |"
        )
    s3 = (
        "### 3. Mô phỏng hồ sơ tài chính cá nhân 12 tháng tới\n\n"
        + header + "\n" + "\n".join(t_rows) + "\n\n"
        "**Diễn biến dòng tiền theo giai đoạn:**\n"
        f"* **Giai đoạn đầu (`T+1` đến `T+3`):** Áp lực nợ ở mức đỉnh **{fmt_pct(s['peak_dti'])}** ({s['peak_dti_months']}), quỹ dự phòng chạm đáy **{fmt_vnd(s['lowest_reserve'])}đ** tại **{s['lowest_reserve_month']}** (Runway **{fmt_runway(s['lowest_runway_months'])} tháng**).\n"
        f"* **Giai đoạn giữa & cuối (`T+4` đến `T+12`):** Khi các khoản trả góp dần tất toán, dòng tiền ròng cải thiện lên **{fmt_vnd(tl[-1]['net_cashflow'])}đ/tháng** tại `T+12`, đưa quỹ dự phòng cuối năm đạt **{fmt_vnd(tl[-1]['closing_reserve'])}đ** (Runway **{fmt_runway(tl[-1]['emergency_fund_coverage_months'])} tháng**)."
    )

    # Section 4
    if not wif:
        s4 = (
            "### 4. Phân tích kịch bản giả định (What-if Scenario) và tác động\n\n"
            "Không có kịch bản thay thế (`what_if_scenarios`) nào được đề xuất trong dữ liệu đầu vào (mảng rỗng `[]`), do đó mô phỏng chỉ đánh giá trên kịch bản cơ sở."
        )
    else:
        w_header = (
            "| Kịch bản | Mức rủi ro | Đỉnh DTI | Dòng tiền ròng thấp nhất | Quỹ thấp nhất | Runway thấp nhất |\n"
            "| --- | --- | ---: | ---: | ---: | ---: |"
        )
        min_base_cf = min(r["net_cashflow"] for r in tl)
        w_rows = [
            f"| Kịch bản gốc | {_risk_label(s['risk_level'])} | {fmt_pct(s['peak_dti'])} | {fmt_vnd(min_base_cf)} | {fmt_vnd(s['lowest_reserve'])} ({s['lowest_reserve_month']}) | {fmt_runway(s['lowest_runway_months'])} tháng |"
        ]
        for w in wif:
            w_rows.append(
                f"| {w['label']} | {_risk_label(w['risk_level'])} | {fmt_pct(w['peak_dti'])} | {fmt_vnd(w['min_net_cashflow'])} | {fmt_vnd(w['lowest_reserve'])} ({w['lowest_reserve_month']}) | {fmt_runway(w['lowest_runway_months'])} tháng |"
            )
        s4 = (
            "### 4. Phân tích kịch bản giả định (What-if Scenario) và tác động\n\n"
            + w_header + "\n" + "\n".join(w_rows) + "\n\n"
            "Nhìn chung, các kịch bản thay thế giúp cải thiện đáng kể dòng tiền ròng thấp nhất và giảm áp lực đỉnh DTI so với phương án gốc."
        )

    # Section 5: Coaching mapped directly to violated metrics & Coach Rules
    actions = []
    if e.get("housing_pct") is not None and e["housing_pct"] > 0.39:
        actions.append(f"* **Tối ưu chi phí nhà ở (Housing = {fmt_pct(e['housing_pct'])} > 39%):** Cân nhắc chuyển sang căn hộ nhỏ hơn hoặc khu vực có giá thuê thấp hơn để đưa tỷ lệ nhà ở về vùng chuẩn 25–39%.")
    if e.get("transportation_pct") is not None and e["transportation_pct"] > 0.15:
        actions.append(f"* **Cắt giảm chi phí đi lại (Transportation = {fmt_pct(e['transportation_pct'])} > 15%):** Rà soát đủ bảo hiểm, bảo dưỡng, gửi xe; chuyển sang phương tiện công cộng, đi chung xe nếu cùng lịch trình và dùng thẻ hoàn tiền/tích điểm xăng dầu.")
    if (e.get("food_pct") is not None and e["food_pct"] > 0.15) or (e.get("food_to_total_expense_pct") is not None and e["food_to_total_expense_pct"] > 0.12):
        actions.append("* **Kiểm soát ngân sách thực phẩm (Food vượt ngưỡng):** Lập danh sách mua sắm cố định trước khi đi chợ/siêu thị và tận dụng săn sale/coupon điện tử.")
    if alloc["worst_month"]["wants_pct"] > 0.30:
        actions.append(f"* **Hãm chi tiêu Wants tại {alloc['worst_month']['month']} ({fmt_pct(alloc['worst_month']['wants_pct'])} > 30%):** Hạn chế ăn ngoài/đặt đồ (xem menu & giá trước khi gọi món), kiểm kê và hủy bỏ các gói giải trí/đăng ký không còn dùng.")
    if s["lowest_runway_months"] < 3.0:
        actions.append(f"* **Củng cố quỹ dự phòng (Runway thấp nhất {fmt_runway(s['lowest_runway_months'])} tháng < 3 tháng):** Tạm hoãn hoặc chia nhỏ các khoản chi đột xuất chưa cấp bách để ưu tiên bồi đắp quỹ khẩn cấp lên tối thiểu 3 tháng chi phí thiết yếu.")
    if s["peak_dti"] >= 0.30:
        actions.append(f"* **Giảm áp lực nợ (Đỉnh DTI = {fmt_pct(s['peak_dti'])}):** Ưu tiên giãn kỳ hạn trả góp hoặc giảm ngân sách mua sắm mới để đưa DTI về dưới ngưỡng an toàn 30%.")
    if tl[-1]["emergency_fund_coverage_months"] > 6.0 and s["risk_level"] in ("AN_TOAN", "SAFE"):
        actions.append(f"* **Phân bổ vốn nhàn rỗi:** Quỹ dự phòng cuối năm đạt **{fmt_runway(tl[-1]['emergency_fund_coverage_months'])} tháng** (vượt mức 6 tháng); sau khi giữ lại 3–6 tháng dự phòng thanh khoản, nên trích phần dư sang kênh đầu tư sinh lời ổn định.")
    if not actions:
        actions.append("* **Duy trì kỷ luật hiện tại:** Tiếp tục trích tự động tối thiểu 15–20% thu nhập ròng vào quỹ tích lũy/đầu tư ngay khi nhận lương.")

    overall = (
        "Tình hình tài chính tổng thể **an toàn và lành mạnh**."
        if s["risk_level"] in ("AN_TOAN", "SAFE")
        else ("Tình hình tài chính **cần lưu ý kiểm soát** ở một số tháng cao điểm." if s["risk_level"] == "CAN_LUU_Y" else "Tình hình tài chính **đang ở mức rủi ro cao, cần điều chỉnh gấp** trước khi giải ngân.")
    )

    s5 = "### 5. Hướng dẫn hành động cá nhân hóa (Coaching)\n\n" + overall + "\n\n" + "\n".join(actions)
    return "\n\n".join([s1, s2, s3, s4, s5])


def build_batch2_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(48_000_000, "net", 115_000_000, 0.034, "high", False, 9_500_000, 3_000_000, 1_000_000, 2_000_000, 1_800_000, 1_200_000, 0, 0, 9_000_000, [], "Laptop ThinkPad X1", 36_000_000, 12_000_000, 2_000_000, 12, 0.0, True, 25_000_000, []),
        _make_layer1(70_000_000, "gross", 160_000_000, 0.038, "high", False, 14_000_000, 4_500_000, 1_500_000, 3_000_000, 2_500_000, 1_800_000, 1, 4_500_000, 12_000_000, [], "Xe máy Vespa Sprint", 72_000_000, 24_000_000, 4_000_000, 12, 0.0, True, 45_000_000, []),
        _make_layer1(95_000_000, "net", 240_000_000, 0.035, "high", False, 18_000_000, 5_500_000, 2_000_000, 3_500_000, 3_000_000, 2_000_000, 2, 7_500_000, 18_000_000, [], "Hệ thống điện mặt trời", 96_000_000, 36_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(42_000_000, "gross", 105_000_000, 0.036, "high", False, 8_000_000, 2_500_000, 900_000, 1_600_000, 1_400_000, 1_000_000, 0, 0, 7_000_000, [], "Máy lọc nước ion kiềm", 32_000_000, 8_000_000, 2_000_000, 12, 0.0, True, 20_000_000, []),
        _make_layer1(65_000_000, "net", 150_000_000, 0.033, "high", False, 13_000_000, 4_000_000, 1_400_000, 2_500_000, 2_200_000, 1_500_000, 1, 4_000_000, 12_000_000, [], "Gói niềng răng Invisalign", 64_000_000, 16_000_000, 4_000_000, 12, 0.0, True, 40_000_000, []),
        _make_layer1(52_000_000, "gross", 125_000_000, 0.037, "high", False, 10_500_000, 3_200_000, 1_100_000, 2_100_000, 1_800_000, 1_200_000, 0, 0, 9_000_000, [], "iMac M3 24 inch", 44_000_000, 14_000_000, 2_500_000, 12, 0.0, False, None, []),
        _make_layer1(88_000_000, "net", 210_000_000, 0.039, "high", False, 17_000_000, 5_000_000, 1_800_000, 3_200_000, 2_800_000, 2_000_000, 2, 7_000_000, 16_000_000, [], "Nâng cấp phòng bếp", 78_000_000, 18_000_000, 5_000_000, 12, 0.0, True, 50_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(28_000_000, "net", 24_000_000, 0.038, "medium", False, 5_000_000, 1_800_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp điện thoại", "required_monthly": 2_000_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Yamaha Grande", 48_000_000, 8_000_000, 4_000_000, 10, 0.0, True, 32_000_000, [{"name": "Du lịch Đà Nẵng", "month": 2, "amount": 7_500_000}]),
        _make_layer1(34_000_000, "gross", 30_000_000, 0.04, "medium", True, 6_500_000, 2_200_000, 700_000, 3_000_000, 1_500_000, 1_000_000, 0, 0, 3_000_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_500_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop MacBook Air M3", 36_000_000, 6_000_000, 5_000_000, 6, 0.0, True, 24_000_000, []),
        _make_layer1(24_000_000, "net", 20_000_000, 0.035, "high", False, 4_500_000, 1_500_000, 500_000, 2_800_000, 1_200_000, 800_000, 0, 0, 2_500_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_200_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Máy ảnh Fujifilm", 42_000_000, 6_000_000, 3_000_000, 12, 0.0, True, 26_000_000, [{"name": "Khám sức khỏe", "month": 3, "amount": 5_000_000}]),
        _make_layer1(38_000_000, "gross", 32_000_000, 0.038, "medium", False, 7_000_000, 2_500_000, None, 3_200_000, None, None, 1, 3_000_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_000_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Tủ lạnh Side-by-Side", 30_000_000, 6_000_000, 4_000_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 6_500_000}]),
        _make_layer1(21_000_000, "net", 22_000_000, 0.036, "high", False, 4_000_000, 1_200_000, 400_000, 2_400_000, 1_000_000, 700_000, 0, 0, 2_000_000, [], "Khóa học Data Science", 22_000_000, 4_000_000, 2_250_000, 8, 0.0, True, 14_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 6_000_000}]),
        _make_layer1(44_000_000, "net", 38_000_000, 0.041, "medium", True, 8_500_000, 3_000_000, 900_000, 4_000_000, 2_000_000, 1_500_000, 1, 4_000_000, 4_000_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_500_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy điện Dat Bike", 50_000_000, 10_000_000, 4_000_000, 10, 0.0, True, 32_000_000, []),
        _make_layer1(29_000_000, "gross", 26_000_000, 0.038, "high", False, 5_500_000, 1_800_000, 600_000, 2_800_000, 1_400_000, 900_000, 0, 0, 2_500_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_500_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Máy rửa bát Bosch", 24_000_000, 4_000_000, 2_500_000, 8, 0.0, True, 16_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 4_500_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(14_000_000, "net", 7_000_000, 0.042, "high", False, 6_000_000, 2_400_000, 400_000, 2_800_000, 1_200_000, 800_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_000_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro", 32_000_000, 4_000_000, 4_670_000, 6, 0.0, True, 20_000_000, [{"name": "Sửa xe", "month": 2, "amount": 3_000_000}]),
        _make_layer1(16_000_000, "net", 8_000_000, 0.038, "high", False, 7_000_000, 2_800_000, 500_000, 3_000_000, 1_200_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_200_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop Gaming", 34_000_000, 4_000_000, 5_000_000, 6, 0.0, True, 22_000_000, [{"name": "Du lịch", "month": 3, "amount": 4_000_000}]),
        _make_layer1(24_000_000, "gross", 9_000_000, 0.044, "high", False, 10_000_000, 3_800_000, 800_000, 4_000_000, 1_800_000, 1_200_000, 1, 3_000_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_500_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy Honda Air Blade", 56_000_000, 8_000_000, 4_800_000, 10, 0.0, True, 32_000_000, [{"name": "Đóng bảo hiểm", "month": 2, "amount": 6_000_000}]),
        _make_layer1(19_000_000, "net", 6_500_000, 0.038, "medium", False, 8_000_000, 3_200_000, 600_000, 3_500_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 5_500_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Bộ thiết bị quay phim", 38_000_000, 5_000_000, 3_300_000, 10, 0.0, False, None, []),
        _make_layer1(11_000_000, "net", 5_000_000, 0.04, "high", False, 5_000_000, 2_000_000, 300_000, 2_200_000, 900_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 1_800_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Wave RSX", 26_000_000, 4_000_000, 2_750_000, 8, 0.0, True, 18_000_000, [{"name": "Về quê", "month": 1, "amount": 3_000_000}]),
        _make_layer1(30_000_000, "net", 10_000_000, 0.045, "high", False, 12_500_000, 4_800_000, 1_000_000, 5_000_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 6_500_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Sửa sang phòng ngủ", 54_000_000, 6_000_000, 4_800_000, 10, 0.0, True, 30_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 5_500_000}]),
    ]


def build_batch3_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 3: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(50_000_000, "net", 140_000_000, 0.034, "high", False, 10_000_000, 3_000_000, 1_000_000, 1_800_000, 1_800_000, 1_200_000, 0, 0, 9_000_000, [], "Laptop Dell XPS 15", 40_000_000, 10_000_000, 2_500_000, 12, 0.0, True, 28_000_000, []),
        _make_layer1(75_000_000, "gross", 185_000_000, 0.036, "high", False, 15_000_000, 4_500_000, 1_500_000, 2_500_000, 2_500_000, 1_800_000, 1, 4_000_000, 13_000_000, [], "Xe máy Honda SH 160i", 92_000_000, 32_000_000, 5_000_000, 12, 0.0, True, 60_000_000, []),
        _make_layer1(90_000_000, "net", 230_000_000, 0.035, "high", False, 18_000_000, 5_000_000, 2_000_000, 3_000_000, 3_000_000, 2_000_000, 2, 7_000_000, 17_000_000, [], "Cải tạo nội thất phòng ngủ", 84_000_000, 24_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(45_000_000, "gross", 115_000_000, 0.033, "high", False, 9_000_000, 2_800_000, 900_000, 1_500_000, 1_500_000, 1_000_000, 0, 0, 7_500_000, [], "iPhone 16 Pro Max", 34_000_000, 10_000_000, 2_000_000, 12, 0.0, True, 24_000_000, []),
        _make_layer1(62_000_000, "net", 160_000_000, 0.037, "high", False, 12_000_000, 3_800_000, 1_300_000, 2_200_000, 2_000_000, 1_500_000, 1, 4_000_000, 12_000_000, [], "Máy ảnh Canon R6 II", 64_000_000, 16_000_000, 4_000_000, 12, 0.0, True, 42_000_000, []),
        _make_layer1(58_000_000, "gross", 145_000_000, 0.038, "high", False, 11_000_000, 3_500_000, 1_100_000, 2_000_000, 1_800_000, 1_200_000, 0, 0, 10_000_000, [], "Khóa học CFA & Tài chính", 44_000_000, 14_000_000, 2_500_000, 12, 0.0, False, None, []),
        _make_layer1(82_000_000, "net", 210_000_000, 0.036, "high", False, 16_000_000, 4_800_000, 1_800_000, 2_800_000, 2_500_000, 1_800_000, 2, 6_500_000, 16_000_000, [], "Hệ thống lọc tổng đầu nguồn", 60_000_000, 12_000_000, 4_000_000, 12, 0.0, True, 35_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(27_000_000, "net", 23_000_000, 0.038, "medium", False, 5_000_000, 1_600_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp laptop cũ", "required_monthly": 2_200_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy điện VinFast Theon", 58_000_000, 10_000_000, 4_000_000, 12, 0.0, True, 38_000_000, [{"name": "Du lịch Phú Quốc", "month": 2, "amount": 8_000_000}]),
        _make_layer1(33_000_000, "gross", 29_000_000, 0.04, "medium", True, 6_000_000, 2_000_000, 600_000, 2_800_000, 1_500_000, 1_000_000, 0, 0, 3_000_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_200_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "iPad Pro M4 13 inch", 38_000_000, 8_000_000, 5_000_000, 6, 0.0, True, 25_000_000, []),
        _make_layer1(23_000_000, "net", 19_000_000, 0.035, "high", False, 4_200_000, 1_400_000, 500_000, 2_600_000, 1_200_000, 800_000, 0, 0, 2_000_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_000_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "PC Gaming & Đồ họa", 38_000_000, 8_000_000, 3_000_000, 10, 0.0, True, 24_000_000, [{"name": "Khám tổng quát", "month": 3, "amount": 5_500_000}]),
        _make_layer1(39_000_000, "gross", 34_000_000, 0.038, "medium", False, 7_200_000, 2_400_000, None, 3_000_000, None, None, 1, 3_200_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_000_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy giặt sấy LG", 26_000_000, 5_000_000, 3_500_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 7_000_000}]),
        _make_layer1(20_000_000, "net", 21_000_000, 0.036, "high", False, 3_800_000, 1_200_000, 400_000, 2_200_000, 1_000_000, 700_000, 0, 0, 2_000_000, [], "Khóa học UI/UX", 20_000_000, 4_000_000, 2_000_000, 8, 0.0, True, 14_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 5_500_000}]),
        _make_layer1(43_000_000, "net", 36_000_000, 0.041, "medium", True, 8_200_000, 2_800_000, 900_000, 3_800_000, 2_000_000, 1_500_000, 1, 3_800_000, 4_000_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_200_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy Honda Vario", 54_000_000, 10_000_000, 4_400_000, 10, 0.0, True, 34_000_000, []),
        _make_layer1(31_000_000, "gross", 27_000_000, 0.038, "high", False, 5_800_000, 1_900_000, 600_000, 2_800_000, 1_400_000, 900_000, 0, 0, 2_500_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_600_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Tủ lạnh Hitachi", 28_000_000, 4_000_000, 3_000_000, 8, 0.0, True, 18_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 5_000_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(13_000_000, "net", 6_500_000, 0.042, "high", False, 5_800_000, 2_200_000, 400_000, 2_600_000, 1_000_000, 700_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 2_800_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16", 26_000_000, 4_000_000, 3_670_000, 6, 0.0, True, 16_000_000, [{"name": "Sửa xe", "month": 2, "amount": 2_500_000}]),
        _make_layer1(17_000_000, "net", 8_500_000, 0.038, "high", False, 7_200_000, 2_900_000, 500_000, 3_200_000, 1_300_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_400_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop MSI Gaming", 36_000_000, 6_000_000, 5_000_000, 6, 0.0, True, 24_000_000, [{"name": "Du lịch", "month": 3, "amount": 4_200_000}]),
        _make_layer1(25_000_000, "gross", 9_500_000, 0.044, "high", False, 10_500_000, 4_000_000, 800_000, 4_200_000, 1_800_000, 1_200_000, 1, 3_200_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_600_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy Vespa", 66_000_000, 10_000_000, 5_600_000, 10, 0.0, True, 38_000_000, [{"name": "Bảo hiểm", "month": 2, "amount": 6_500_000}]),
        _make_layer1(20_000_000, "net", 7_000_000, 0.038, "medium", False, 8_200_000, 3_300_000, 600_000, 3_600_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 5_800_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy quay Sony", 42_000_000, 6_000_000, 3_600_000, 10, 0.0, False, None, []),
        _make_layer1(12_500_000, "net", 5_500_000, 0.04, "high", False, 5_400_000, 2_100_000, 350_000, 2_400_000, 900_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 1_900_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Vision", 35_000_000, 5_000_000, 3_000_000, 10, 0.0, True, 22_000_000, [{"name": "Về quê", "month": 1, "amount": 3_200_000}]),
        _make_layer1(32_000_000, "net", 11_000_000, 0.045, "high", False, 13_000_000, 5_000_000, 1_000_000, 5_200_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 6_800_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo phòng khách", 58_000_000, 8_000_000, 5_000_000, 10, 0.0, True, 34_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 6_000_000}]),
    ]


def build_batch4_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 4: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(54_000_000, "net", 145_000_000, 0.033, "high", False, 10_500_000, 3_200_000, 1_100_000, 2_000_000, 1_800_000, 1_200_000, 0, 0, 9_500_000, [], "MacBook Pro 16", 48_000_000, 12_000_000, 3_000_000, 12, 0.0, True, 34_000_000, []),
        _make_layer1(78_000_000, "gross", 190_000_000, 0.036, "high", False, 15_000_000, 4_500_000, 1_600_000, 2_600_000, 2_400_000, 1_600_000, 1, 4_500_000, 13_500_000, [], "Xe máy Honda ADV 160", 88_000_000, 28_000_000, 5_000_000, 12, 0.0, True, 58_000_000, []),
        _make_layer1(98_000_000, "net", 260_000_000, 0.035, "high", False, 19_000_000, 5_500_000, 2_200_000, 3_200_000, 3_000_000, 2_000_000, 2, 7_500_000, 18_500_000, [], "Gói nội thất gỗ óc chó", 96_000_000, 36_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(46_000_000, "gross", 120_000_000, 0.034, "high", False, 9_000_000, 2_800_000, 900_000, 1_600_000, 1_500_000, 1_000_000, 0, 0, 8_000_000, [], "Galaxy Z Fold 6", 38_000_000, 14_000_000, 2_000_000, 12, 0.0, True, 24_000_000, []),
        _make_layer1(68_000_000, "net", 170_000_000, 0.037, "high", False, 13_000_000, 4_000_000, 1_400_000, 2_400_000, 2_000_000, 1_500_000, 1, 4_000_000, 13_000_000, [], "Bộ máy ảnh Leica Q2 cũ", 76_000_000, 28_000_000, 4_000_000, 12, 0.0, True, 48_000_000, []),
        _make_layer1(60_000_000, "gross", 150_000_000, 0.038, "high", False, 11_500_000, 3_500_000, 1_200_000, 2_100_000, 1_800_000, 1_200_000, 0, 0, 10_500_000, [], "Khóa học Quản trị dự án PMP", 36_000_000, 12_000_000, 2_000_000, 12, 0.0, False, None, []),
        _make_layer1(85_000_000, "net", 220_000_000, 0.036, "high", False, 16_500_000, 5_000_000, 1_800_000, 2_800_000, 2_500_000, 1_800_000, 2, 6_500_000, 16_500_000, [], "Máy rửa bát & Tủ lạnh 4 cửa", 58_000_000, 10_000_000, 4_000_000, 12, 0.0, True, 35_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(26_000_000, "net", 22_000_000, 0.038, "medium", False, 4_800_000, 1_600_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp điện thoại", "required_monthly": 2_000_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy điện VinFast Klara", 38_000_000, 8_000_000, 3_000_000, 10, 0.0, True, 24_000_000, [{"name": "Du lịch Thái Lan", "month": 2, "amount": 8_000_000}]),
        _make_layer1(35_000_000, "gross", 31_000_000, 0.04, "medium", True, 6_500_000, 2_100_000, 700_000, 2_900_000, 1_500_000, 1_000_000, 0, 0, 3_000_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_400_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop Dell XPS 14", 42_000_000, 12_000_000, 5_000_000, 6, 0.0, True, 28_000_000, []),
        _make_layer1(24_500_000, "net", 20_000_000, 0.035, "high", False, 4_500_000, 1_500_000, 500_000, 2_700_000, 1_200_000, 800_000, 0, 0, 2_000_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_100_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Màn hình Studio Display", 40_000_000, 10_000_000, 3_000_000, 10, 0.0, True, 25_000_000, [{"name": "Khám tổng quát", "month": 3, "amount": 5_000_000}]),
        _make_layer1(41_000_000, "gross", 35_000_000, 0.038, "medium", False, 7_500_000, 2_500_000, None, 3_200_000, None, None, 1, 3_400_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_200_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy sấy bơm nhiệt LG", 22_000_000, 4_000_000, 3_000_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 7_500_000}]),
        _make_layer1(21_500_000, "net", 22_000_000, 0.036, "high", False, 4_000_000, 1_300_000, 400_000, 2_300_000, 1_000_000, 700_000, 0, 0, 2_000_000, [], "Khóa học tiếng Nhật N2", 24_000_000, 6_000_000, 2_250_000, 8, 0.0, True, 15_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 5_800_000}]),
        _make_layer1(45_000_000, "net", 38_000_000, 0.041, "medium", True, 8_500_000, 3_000_000, 900_000, 4_000_000, 2_000_000, 1_500_000, 1, 4_000_000, 4_000_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_500_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy Honda Lead", 46_000_000, 10_000_000, 3_600_000, 10, 0.0, True, 32_000_000, []),
        _make_layer1(30_500_000, "gross", 26_000_000, 0.038, "high", False, 5_600_000, 1_800_000, 600_000, 2_700_000, 1_400_000, 900_000, 0, 0, 2_500_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_500_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Máy pha cà phê Breville", 27_000_000, 7_000_000, 2_500_000, 8, 0.0, True, 18_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 4_800_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(13_500_000, "net", 6_500_000, 0.042, "high", False, 6_000_000, 2_300_000, 400_000, 2_700_000, 1_100_000, 700_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 2_900_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro Max", 34_000_000, 4_000_000, 5_000_000, 6, 0.0, True, 20_000_000, [{"name": "Sửa xe", "month": 2, "amount": 2_800_000}]),
        _make_layer1(16_500_000, "net", 8_000_000, 0.038, "high", False, 7_100_000, 2_800_000, 500_000, 3_100_000, 1_300_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_300_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop Gaming ROG", 38_000_000, 8_000_000, 5_000_000, 6, 0.0, True, 24_000_000, [{"name": "Du lịch", "month": 3, "amount": 4_500_000}]),
        _make_layer1(24_500_000, "gross", 9_000_000, 0.044, "high", False, 10_200_000, 3_900_000, 800_000, 4_100_000, 1_800_000, 1_200_000, 1, 3_100_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_500_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy SH Mode", 64_000_000, 10_000_000, 5_400_000, 10, 0.0, True, 36_000_000, [{"name": "Bảo hiểm", "month": 2, "amount": 6_200_000}]),
        _make_layer1(19_500_000, "net", 7_000_000, 0.038, "medium", False, 8_100_000, 3_200_000, 600_000, 3_500_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 5_600_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy quay Sony FX30", 45_000_000, 9_000_000, 3_600_000, 10, 0.0, False, None, []),
        _make_layer1(11_500_000, "net", 5_200_000, 0.04, "high", False, 5_200_000, 2_000_000, 300_000, 2_300_000, 900_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 1_850_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Sirius", 24_000_000, 4_000_000, 2_500_000, 8, 0.0, True, 18_000_000, [{"name": "Về quê", "month": 1, "amount": 3_100_000}]),
        _make_layer1(31_000_000, "net", 10_500_000, 0.045, "high", False, 12_800_000, 4_900_000, 1_000_000, 5_100_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 6_600_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Sửa sang phòng khách", 56_000_000, 6_000_000, 5_000_000, 10, 0.0, True, 32_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 5_800_000}]),
    ]


def build_batch5_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 5: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(56_000_000, "net", 150_000_000, 0.032, "high", False, 11_000_000, 3_200_000, 1_100_000, 2_000_000, 1_800_000, 1_200_000, 0, 0, 10_000_000, [], "Laptop LG Gram 16", 42_000_000, 12_000_000, 2_500_000, 12, 0.0, True, 30_000_000, []),
        _make_layer1(84_000_000, "gross", 210_000_000, 0.035, "high", False, 16_000_000, 4_800_000, 1_700_000, 2_800_000, 2_500_000, 1_800_000, 1, 4_500_000, 14_500_000, [], "Xe máy Piaggio Liberty", 60_000_000, 12_000_000, 4_000_000, 12, 0.0, True, 42_000_000, []),
        _make_layer1(100_000_000, "net", 280_000_000, 0.036, "high", False, 19_500_000, 5_500_000, 2_200_000, 3_200_000, 3_000_000, 2_000_000, 2, 7_500_000, 19_000_000, [], "Cải tạo sân vườn & bếp", 92_000_000, 32_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(49_000_000, "gross", 130_000_000, 0.034, "high", False, 9_500_000, 3_000_000, 1_000_000, 1_700_000, 1_500_000, 1_000_000, 0, 0, 8_500_000, [], "iPhone 16 Pro Max 512GB", 40_000_000, 16_000_000, 2_000_000, 12, 0.0, True, 28_000_000, []),
        _make_layer1(72_000_000, "net", 180_000_000, 0.037, "high", False, 14_000_000, 4_200_000, 1_500_000, 2_500_000, 2_200_000, 1_500_000, 1, 4_200_000, 13_500_000, [], "Máy ảnh Nikon Z6 III", 68_000_000, 20_000_000, 4_000_000, 12, 0.0, True, 45_000_000, []),
        _make_layer1(64_000_000, "gross", 160_000_000, 0.038, "high", False, 12_000_000, 3_600_000, 1_200_000, 2_200_000, 1_900_000, 1_300_000, 0, 0, 11_000_000, [], "Khóa học AWS & Cloud", 34_000_000, 10_000_000, 2_000_000, 12, 0.0, False, None, []),
        _make_layer1(92_000_000, "net", 240_000_000, 0.036, "high", False, 17_500_000, 5_200_000, 1_900_000, 3_000_000, 2_600_000, 1_800_000, 2, 7_000_000, 17_500_000, [], "Ghế massage & Máy lọc nước", 64_000_000, 16_000_000, 4_000_000, 12, 0.0, True, 40_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(27_500_000, "net", 23_500_000, 0.038, "medium", False, 5_000_000, 1_700_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp điện thoại", "required_monthly": 2_100_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy điện Dat Bike", 46_000_000, 10_000_000, 3_600_000, 10, 0.0, True, 30_000_000, [{"name": "Du lịch Nhật Bản", "month": 2, "amount": 9_000_000}]),
        _make_layer1(36_000_000, "gross", 32_000_000, 0.04, "medium", True, 6_800_000, 2_200_000, 700_000, 3_000_000, 1_600_000, 1_000_000, 0, 0, 3_000_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_500_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop Asus Zenbook", 34_000_000, 4_000_000, 5_000_000, 6, 0.0, True, 24_000_000, []),
        _make_layer1(25_500_000, "net", 21_000_000, 0.035, "high", False, 4_600_000, 1_500_000, 500_000, 2_800_000, 1_300_000, 800_000, 0, 0, 2_200_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_200_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Màn hình LG OLED 32 inch", 32_000_000, 8_000_000, 3_000_000, 8, 0.0, True, 20_000_000, [{"name": "Khám tổng quát", "month": 3, "amount": 5_200_000}]),
        _make_layer1(42_000_000, "gross", 36_000_000, 0.038, "medium", False, 7_600_000, 2_500_000, None, 3_200_000, None, None, 1, 3_500_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_200_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Tủ lạnh Bosch", 28_000_000, 4_000_000, 4_000_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 7_800_000}]),
        _make_layer1(22_500_000, "net", 23_000_000, 0.036, "high", False, 4_100_000, 1_300_000, 400_000, 2_400_000, 1_000_000, 700_000, 0, 0, 2_000_000, [], "Khóa học IELTS 7.5", 26_000_000, 6_000_000, 2_500_000, 8, 0.0, True, 16_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 6_000_000}]),
        _make_layer1(46_000_000, "net", 39_000_000, 0.041, "medium", True, 8_600_000, 3_100_000, 900_000, 4_000_000, 2_100_000, 1_500_000, 1, 4_000_000, 4_000_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_600_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy Honda Air Blade", 52_000_000, 12_000_000, 4_000_000, 10, 0.0, True, 35_000_000, []),
        _make_layer1(31_500_000, "gross", 27_000_000, 0.038, "high", False, 5_800_000, 1_900_000, 600_000, 2_800_000, 1_400_000, 900_000, 0, 0, 2_500_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_600_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Robot hút bụi Dreame", 25_000_000, 5_000_000, 2_500_000, 8, 0.0, True, 17_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 5_000_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(14_500_000, "net", 7_000_000, 0.042, "high", False, 6_200_000, 2_400_000, 400_000, 2_800_000, 1_200_000, 800_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_100_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro Max", 35_000_000, 5_000_000, 5_000_000, 6, 0.0, True, 22_000_000, [{"name": "Sửa xe", "month": 2, "amount": 3_200_000}]),
        _make_layer1(17_500_000, "net", 8_500_000, 0.038, "high", False, 7_300_000, 2_900_000, 500_000, 3_200_000, 1_300_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_500_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop Lenovo Legion", 40_000_000, 10_000_000, 5_000_000, 6, 0.0, True, 25_000_000, [{"name": "Du lịch", "month": 3, "amount": 4_500_000}]),
        _make_layer1(25_500_000, "gross", 9_500_000, 0.044, "high", False, 10_500_000, 4_000_000, 800_000, 4_200_000, 1_800_000, 1_200_000, 1, 3_200_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_600_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy Vespa Sprint", 72_000_000, 12_000_000, 6_000_000, 10, 0.0, True, 40_000_000, [{"name": "Bảo hiểm", "month": 2, "amount": 6_500_000}]),
        _make_layer1(20_500_000, "net", 7_500_000, 0.038, "medium", False, 8_300_000, 3_300_000, 600_000, 3_600_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 5_800_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy ảnh Sony A7C II", 48_000_000, 8_000_000, 4_000_000, 10, 0.0, False, None, []),
        _make_layer1(12_000_000, "net", 5_500_000, 0.04, "high", False, 5_300_000, 2_100_000, 300_000, 2_400_000, 900_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 1_900_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Wave RSX", 26_000_000, 4_000_000, 2_750_000, 8, 0.0, True, 18_000_000, [{"name": "Về quê", "month": 1, "amount": 3_200_000}]),
        _make_layer1(33_000_000, "net", 11_000_000, 0.045, "high", False, 13_200_000, 5_000_000, 1_000_000, 5_200_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 6_800_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Sửa sang căn hộ", 60_000_000, 10_000_000, 5_000_000, 10, 0.0, True, 35_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 6_000_000}]),
    ]


def build_batch6_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 6: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(58_000_000, "net", 155_000_000, 0.032, "high", False, 11_000_000, 3_200_000, 1_100_000, 2_000_000, 1_800_000, 1_200_000, 0, 0, 10_000_000, [], "Laptop MacBook Air 15", 38_000_000, 8_000_000, 2_500_000, 12, 0.0, True, 26_000_000, []),
        _make_layer1(86_000_000, "gross", 215_000_000, 0.035, "high", False, 16_500_000, 4_800_000, 1_700_000, 2_800_000, 2_500_000, 1_800_000, 1, 4_500_000, 15_000_000, [], "Xe máy Honda PCX 160", 72_000_000, 24_000_000, 4_000_000, 12, 0.0, True, 48_000_000, []),
        _make_layer1(96_000_000, "net", 270_000_000, 0.036, "high", False, 19_000_000, 5_500_000, 2_100_000, 3_100_000, 2_900_000, 2_000_000, 2, 7_500_000, 18_500_000, [], "Nâng cấp phòng làm việc", 86_000_000, 26_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(47_000_000, "gross", 125_000_000, 0.034, "high", False, 9_200_000, 2_800_000, 950_000, 1_650_000, 1_500_000, 1_000_000, 0, 0, 8_200_000, [], "Samsung Galaxy Tab S9 Ultra", 32_000_000, 8_000_000, 2_000_000, 12, 0.0, True, 22_000_000, []),
        _make_layer1(74_000_000, "net", 185_000_000, 0.037, "high", False, 14_500_000, 4_200_000, 1_500_000, 2_500_000, 2_200_000, 1_500_000, 1, 4_200_000, 14_000_000, [], "Máy ảnh Fujifilm X-H2S", 66_000_000, 18_000_000, 4_000_000, 12, 0.0, True, 44_000_000, []),
        _make_layer1(66_000_000, "gross", 165_000_000, 0.038, "high", False, 12_500_000, 3_600_000, 1_200_000, 2_200_000, 1_900_000, 1_300_000, 0, 0, 11_500_000, [], "Khóa học Data Engineering", 32_000_000, 8_000_000, 2_000_000, 12, 0.0, False, None, []),
        _make_layer1(90_000_000, "net", 235_000_000, 0.036, "high", False, 17_000_000, 5_000_000, 1_800_000, 2_900_000, 2_500_000, 1_800_000, 2, 7_000_000, 17_000_000, [], "Máy lọc không khí & Rửa chén", 54_000_000, 14_000_000, 3_330_000, 12, 0.0, True, 35_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(28_500_000, "net", 24_500_000, 0.038, "medium", False, 5_100_000, 1_700_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp đồng hồ", "required_monthly": 2_000_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Yamaha Latte", 39_000_000, 9_000_000, 3_000_000, 10, 0.0, True, 26_000_000, [{"name": "Du lịch Đà Lạt", "month": 2, "amount": 7_500_000}]),
        _make_layer1(37_000_000, "gross", 33_000_000, 0.04, "medium", True, 6_900_000, 2_200_000, 700_000, 3_100_000, 1_600_000, 1_000_000, 0, 0, 3_200_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_600_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop HP Spectre", 38_000_000, 8_000_000, 5_000_000, 6, 0.0, True, 26_000_000, []),
        _make_layer1(26_500_000, "net", 21_500_000, 0.035, "high", False, 4_700_000, 1_600_000, 500_000, 2_800_000, 1_300_000, 800_000, 0, 0, 2_200_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_200_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Máy chiếu 4K Epson", 28_000_000, 4_000_000, 3_000_000, 8, 0.0, True, 18_000_000, [{"name": "Khám sức khỏe", "month": 3, "amount": 5_500_000}]),
        _make_layer1(43_000_000, "gross", 37_000_000, 0.038, "medium", False, 7_800_000, 2_600_000, None, 3_300_000, None, None, 1, 3_500_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_300_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy giặt sấy Toshiba", 22_000_000, 4_000_000, 3_000_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 8_000_000}]),
        _make_layer1(23_500_000, "net", 24_000_000, 0.036, "high", False, 4_200_000, 1_300_000, 400_000, 2_400_000, 1_000_000, 700_000, 0, 0, 2_200_000, [], "Khóa học tiếng Trung HSK5", 22_000_000, 6_000_000, 2_000_000, 8, 0.0, True, 14_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 6_200_000}]),
        _make_layer1(47_000_000, "net", 40_000_000, 0.041, "medium", True, 8_800_000, 3_100_000, 900_000, 4_100_000, 2_100_000, 1_500_000, 1, 4_000_000, 4_200_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_600_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy Honda Future", 36_000_000, 6_000_000, 3_000_000, 10, 0.0, True, 25_000_000, []),
        _make_layer1(32_500_000, "gross", 28_000_000, 0.038, "high", False, 5_900_000, 1_900_000, 600_000, 2_900_000, 1_400_000, 900_000, 0, 0, 2_600_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_700_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Ghế công thái học", 18_000_000, 3_000_000, 2_500_000, 6, 0.0, True, 12_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 5_200_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(15_500_000, "net", 7_500_000, 0.042, "high", False, 6_400_000, 2_500_000, 400_000, 2_900_000, 1_200_000, 800_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_200_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro", 32_000_000, 2_000_000, 5_000_000, 6, 0.0, True, 20_000_000, [{"name": "Sửa xe", "month": 2, "amount": 3_500_000}]),
        _make_layer1(18_500_000, "net", 9_000_000, 0.038, "high", False, 7_500_000, 3_000_000, 500_000, 3_300_000, 1_400_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_600_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop Asus ROG", 42_000_000, 6_000_000, 6_000_000, 6, 0.0, True, 26_000_000, [{"name": "Du lịch", "month": 3, "amount": 4_800_000}]),
        _make_layer1(26_500_000, "gross", 10_000_000, 0.044, "high", False, 10_800_000, 4_100_000, 800_000, 4_300_000, 1_800_000, 1_200_000, 1, 3_300_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_800_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy SH 125i", 78_000_000, 18_000_000, 6_000_000, 10, 0.0, True, 45_000_000, [{"name": "Bảo hiểm", "month": 2, "amount": 6_800_000}]),
        _make_layer1(21_500_000, "net", 8_000_000, 0.038, "medium", False, 8_500_000, 3_400_000, 600_000, 3_700_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 6_000_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy quay Blackmagic", 46_000_000, 6_000_000, 4_000_000, 10, 0.0, False, None, []),
        _make_layer1(13_000_000, "net", 5_800_000, 0.04, "high", False, 5_600_000, 2_200_000, 350_000, 2_500_000, 950_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 2_000_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Blade", 23_000_000, 3_000_000, 2_500_000, 8, 0.0, True, 16_000_000, [{"name": "Về quê", "month": 1, "amount": 3_400_000}]),
        _make_layer1(34_000_000, "net", 11_500_000, 0.045, "high", False, 13_500_000, 5_100_000, 1_000_000, 5_300_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 7_000_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo nhà bếp", 62_000_000, 12_000_000, 5_000_000, 10, 0.0, True, 35_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 6_200_000}]),
    ]


def build_batch7_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 7: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(52_000_000, "net", 145_000_000, 0.032, "high", False, 10_000_000, 3_000_000, 1_000_000, 1_900_000, 1_700_000, 1_100_000, 0, 0, 9_500_000, [], "Laptop Asus Zenbook Pro", 36_000_000, 12_000_000, 2_000_000, 12, 0.0, True, 25_000_000, []),
        _make_layer1(82_000_000, "gross", 205_000_000, 0.035, "high", False, 15_500_000, 4_600_000, 1_600_000, 2_700_000, 2_400_000, 1_700_000, 1, 4_200_000, 14_000_000, [], "Xe máy Yamaha NVX 155", 56_000_000, 16_000_000, 3_330_000, 12, 0.0, True, 38_000_000, []),
        _make_layer1(99_000_000, "net", 275_000_000, 0.036, "high", False, 19_200_000, 5_400_000, 2_100_000, 3_100_000, 2_900_000, 2_000_000, 2, 7_200_000, 18_800_000, [], "Hệ thống nội thất thông minh", 88_000_000, 28_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(44_000_000, "gross", 118_000_000, 0.034, "high", False, 8_600_000, 2_600_000, 900_000, 1_600_000, 1_400_000, 1_000_000, 0, 0, 7_800_000, [], "iPhone 16 Plus 256GB", 29_000_000, 9_000_000, 2_000_000, 10, 0.0, True, 20_000_000, []),
        _make_layer1(70_000_000, "net", 178_000_000, 0.037, "high", False, 13_800_000, 4_100_000, 1_400_000, 2_400_000, 2_100_000, 1_500_000, 1, 4_000_000, 13_200_000, [], "Máy ảnh Sony ZV-E1", 52_000_000, 16_000_000, 3_000_000, 12, 0.0, True, 36_000_000, []),
        _make_layer1(62_000_000, "gross", 158_000_000, 0.038, "high", False, 11_800_000, 3_400_000, 1_150_000, 2_100_000, 1_800_000, 1_200_000, 0, 0, 10_800_000, [], "Khóa học AI Engineering", 30_000_000, 10_000_000, 2_000_000, 10, 0.0, False, None, []),
        _make_layer1(88_000_000, "net", 230_000_000, 0.036, "high", False, 16_800_000, 4_900_000, 1_800_000, 2_800_000, 2_500_000, 1_800_000, 2, 6_800_000, 16_800_000, [], "Máy lọc nước điện giải", 48_000_000, 12_000_000, 3_000_000, 12, 0.0, True, 32_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(29_500_000, "net", 25_000_000, 0.038, "medium", False, 5_200_000, 1_700_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp đồng hồ", "required_monthly": 2_100_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Honda Vision", 37_000_000, 7_000_000, 3_000_000, 10, 0.0, True, 25_000_000, [{"name": "Du lịch Nha Trang", "month": 2, "amount": 7_800_000}]),
        _make_layer1(38_000_000, "gross", 34_000_000, 0.04, "medium", True, 7_000_000, 2_300_000, 700_000, 3_100_000, 1_600_000, 1_000_000, 0, 0, 3_200_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_700_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop LG Gram", 39_000_000, 9_000_000, 5_000_000, 6, 0.0, True, 26_000_000, []),
        _make_layer1(27_000_000, "net", 22_000_000, 0.035, "high", False, 4_800_000, 1_600_000, 500_000, 2_800_000, 1_300_000, 800_000, 0, 0, 2_300_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_200_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Màn hình Dell 34 inch", 22_000_000, 4_000_000, 3_000_000, 6, 0.0, True, 16_000_000, [{"name": "Khám sức khỏe", "month": 3, "amount": 5_600_000}]),
        _make_layer1(44_000_000, "gross", 38_000_000, 0.038, "medium", False, 8_000_000, 2_600_000, None, 3_300_000, None, None, 1, 3_600_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_400_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy giặt Electrolux", 20_000_000, 5_000_000, 2_500_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 8_200_000}]),
        _make_layer1(24_000_000, "net", 24_500_000, 0.036, "high", False, 4_300_000, 1_400_000, 400_000, 2_500_000, 1_000_000, 700_000, 0, 0, 2_200_000, [], "Khóa học PMP", 24_000_000, 6_000_000, 2_250_000, 8, 0.0, True, 16_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 6_400_000}]),
        _make_layer1(48_000_000, "net", 41_000_000, 0.041, "medium", True, 9_000_000, 3_200_000, 900_000, 4_200_000, 2_100_000, 1_500_000, 1, 4_100_000, 4_300_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_700_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy Yamaha Exciter", 51_000_000, 11_000_000, 4_000_000, 10, 0.0, True, 35_000_000, []),
        _make_layer1(33_500_000, "gross", 29_000_000, 0.038, "high", False, 6_000_000, 1_900_000, 600_000, 2_900_000, 1_400_000, 900_000, 0, 0, 2_700_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_800_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Bàn nâng hạ & Ghế", 16_000_000, 4_000_000, 2_000_000, 6, 0.0, True, 10_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 5_400_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(16_000_000, "net", 7_500_000, 0.042, "high", False, 6_600_000, 2_500_000, 400_000, 3_000_000, 1_200_000, 800_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_300_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro Max", 35_000_000, 5_000_000, 5_000_000, 6, 0.0, True, 22_000_000, [{"name": "Sửa xe", "month": 2, "amount": 3_600_000}]),
        _make_layer1(19_000_000, "net", 9_200_000, 0.038, "high", False, 7_700_000, 3_100_000, 500_000, 3_400_000, 1_400_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_700_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop Predator", 44_000_000, 8_000_000, 6_000_000, 6, 0.0, True, 28_000_000, [{"name": "Du lịch", "month": 3, "amount": 5_000_000}]),
        _make_layer1(27_000_000, "gross", 10_500_000, 0.044, "high", False, 11_000_000, 4_200_000, 800_000, 4_400_000, 1_800_000, 1_200_000, 1, 3_400_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_900_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy SH 150i", 85_000_000, 15_000_000, 7_000_000, 10, 0.0, True, 50_000_000, [{"name": "Bảo hiểm", "month": 2, "amount": 7_000_000}]),
        _make_layer1(22_000_000, "net", 8_200_000, 0.038, "medium", False, 8_700_000, 3_500_000, 600_000, 3_800_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 6_200_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy quay Sony A7S3", 52_000_000, 12_000_000, 4_000_000, 10, 0.0, False, None, []),
        _make_layer1(13_500_000, "net", 6_000_000, 0.04, "high", False, 5_800_000, 2_300_000, 350_000, 2_600_000, 950_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 2_100_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Wave Alpha", 22_000_000, 4_000_000, 2_250_000, 8, 0.0, True, 16_000_000, [{"name": "Về quê", "month": 1, "amount": 3_500_000}]),
        _make_layer1(35_000_000, "net", 12_000_000, 0.045, "high", False, 13_800_000, 5_200_000, 1_000_000, 5_400_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 7_200_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo phòng ngủ", 64_000_000, 14_000_000, 5_000_000, 10, 0.0, True, 36_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 6_400_000}]),
    ]


def build_batch8_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 8: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(55_000_000, "net", 150_000_000, 0.032, "high", False, 10_800_000, 3_200_000, 1_100_000, 2_000_000, 1_800_000, 1_200_000, 0, 0, 9_800_000, [], "Laptop MSI Prestige 16", 38_000_000, 14_000_000, 2_000_000, 12, 0.0, True, 26_000_000, []),
        _make_layer1(80_000_000, "gross", 200_000_000, 0.035, "high", False, 15_500_000, 4_600_000, 1_600_000, 2_700_000, 2_400_000, 1_600_000, 1, 4_200_000, 13_800_000, [], "Xe máy Yamaha Grande", 52_000_000, 16_000_000, 3_000_000, 12, 0.0, True, 36_000_000, []),
        _make_layer1(97_000_000, "net", 270_000_000, 0.036, "high", False, 19_000_000, 5_400_000, 2_100_000, 3_100_000, 2_900_000, 2_000_000, 2, 7_200_000, 18_500_000, [], "Cải tạo phòng khách & bếp", 90_000_000, 30_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(48_000_000, "gross", 128_000_000, 0.034, "high", False, 9_400_000, 2_900_000, 950_000, 1_700_000, 1_500_000, 1_000_000, 0, 0, 8_400_000, [], "iPad Pro 11 inch M4", 30_000_000, 10_000_000, 2_000_000, 10, 0.0, True, 20_000_000, []),
        _make_layer1(76_000_000, "net", 192_000_000, 0.037, "high", False, 14_800_000, 4_300_000, 1_500_000, 2_600_000, 2_200_000, 1_500_000, 1, 4_200_000, 14_200_000, [], "Máy ảnh Canon R5 cũ", 66_000_000, 18_000_000, 4_000_000, 12, 0.0, True, 44_000_000, []),
        _make_layer1(63_000_000, "gross", 162_000_000, 0.038, "high", False, 12_000_000, 3_500_000, 1_200_000, 2_100_000, 1_800_000, 1_200_000, 0, 0, 11_000_000, [], "Khóa học Product Design", 28_000_000, 8_000_000, 2_000_000, 10, 0.0, False, None, []),
        _make_layer1(91_000_000, "net", 238_000_000, 0.036, "high", False, 17_200_000, 5_000_000, 1_800_000, 2_900_000, 2_500_000, 1_800_000, 2, 7_000_000, 17_200_000, [], "Tủ lạnh 4 cửa & Máy giặt", 56_000_000, 16_000_000, 3_330_000, 12, 0.0, True, 36_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(28_000_000, "net", 24_000_000, 0.038, "medium", False, 5_000_000, 1_700_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp đồng hồ", "required_monthly": 2_000_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy điện VinFast Evo", 24_000_000, 4_000_000, 2_000_000, 10, 0.0, True, 16_000_000, [{"name": "Du lịch Đà Lạt", "month": 2, "amount": 7_500_000}]),
        _make_layer1(36_500_000, "gross", 33_000_000, 0.04, "medium", True, 6_800_000, 2_200_000, 700_000, 3_000_000, 1_600_000, 1_000_000, 0, 0, 3_200_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_500_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop Asus Vivobook", 34_000_000, 4_000_000, 5_000_000, 6, 0.0, True, 24_000_000, []),
        _make_layer1(25_000_000, "net", 21_000_000, 0.035, "high", False, 4_600_000, 1_500_000, 500_000, 2_800_000, 1_300_000, 800_000, 0, 0, 2_200_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_200_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Màn hình LG DualUp", 20_000_000, 5_000_000, 2_500_000, 6, 0.0, True, 14_000_000, [{"name": "Khám sức khỏe", "month": 3, "amount": 5_200_000}]),
        _make_layer1(42_500_000, "gross", 37_000_000, 0.038, "medium", False, 7_700_000, 2_500_000, None, 3_200_000, None, None, 1, 3_500_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_200_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy sấy LG", 22_000_000, 4_000_000, 3_000_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 7_800_000}]),
        _make_layer1(23_000_000, "net", 23_500_000, 0.036, "high", False, 4_100_000, 1_300_000, 400_000, 2_400_000, 1_000_000, 700_000, 0, 0, 2_100_000, [], "Khóa học tiếng Hàn TOPIK", 20_000_000, 4_000_000, 2_000_000, 8, 0.0, True, 14_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 6_000_000}]),
        _make_layer1(46_500_000, "net", 40_000_000, 0.041, "medium", True, 8_700_000, 3_100_000, 900_000, 4_100_000, 2_100_000, 1_500_000, 1, 4_000_000, 4_200_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_600_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy Honda Air Blade", 54_000_000, 14_000_000, 4_000_000, 10, 0.0, True, 35_000_000, []),
        _make_layer1(32_000_000, "gross", 28_000_000, 0.038, "high", False, 5_900_000, 1_900_000, 600_000, 2_900_000, 1_400_000, 900_000, 0, 0, 2_600_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_700_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Máy ép chậm Kuvings", 15_000_000, 3_000_000, 2_000_000, 6, 0.0, True, 10_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 5_100_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(15_000_000, "net", 7_200_000, 0.042, "high", False, 6_300_000, 2_400_000, 400_000, 2_800_000, 1_200_000, 800_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_100_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro", 30_000_000, 6_000_000, 4_000_000, 6, 0.0, True, 20_000_000, [{"name": "Sửa xe", "month": 2, "amount": 3_400_000}]),
        _make_layer1(18_000_000, "net", 8_800_000, 0.038, "high", False, 7_400_000, 2_900_000, 500_000, 3_200_000, 1_400_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_500_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop Gigabyte", 40_000_000, 10_000_000, 5_000_000, 6, 0.0, True, 25_000_000, [{"name": "Du lịch", "month": 3, "amount": 4_600_000}]),
        _make_layer1(26_000_000, "gross", 9_800_000, 0.044, "high", False, 10_600_000, 4_000_000, 800_000, 4_200_000, 1_800_000, 1_200_000, 1, 3_200_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_700_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy Vespa Primavera", 78_000_000, 18_000_000, 6_000_000, 10, 0.0, True, 45_000_000, [{"name": "Bảo hiểm", "month": 2, "amount": 6_600_000}]),
        _make_layer1(21_000_000, "net", 7_800_000, 0.038, "medium", False, 8_400_000, 3_300_000, 600_000, 3_600_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 5_900_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy quay Canon C70", 48_000_000, 8_000_000, 4_000_000, 10, 0.0, False, None, []),
        _make_layer1(12_500_000, "net", 5_600_000, 0.04, "high", False, 5_500_000, 2_100_000, 350_000, 2_400_000, 950_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 1_950_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Sirius", 24_000_000, 4_000_000, 2_500_000, 8, 0.0, True, 16_000_000, [{"name": "Về quê", "month": 1, "amount": 3_300_000}]),
        _make_layer1(33_500_000, "net", 11_200_000, 0.045, "high", False, 13_400_000, 5_000_000, 1_000_000, 5_200_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 6_900_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo phòng khách", 60_000_000, 10_000_000, 5_000_000, 10, 0.0, True, 34_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 6_100_000}]),
    ]


def build_batch9_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 9: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(57_000_000, "net", 152_000_000, 0.032, "high", False, 11_200_000, 3_200_000, 1_100_000, 2_000_000, 1_800_000, 1_200_000, 0, 0, 10_000_000, [], "Laptop Razer Blade 14", 46_000_000, 16_000_000, 2_500_000, 12, 0.0, True, 32_000_000, []),
        _make_layer1(83_000_000, "gross", 208_000_000, 0.035, "high", False, 16_000_000, 4_700_000, 1_650_000, 2_800_000, 2_500_000, 1_700_000, 1, 4_300_000, 14_200_000, [], "Xe máy Honda SH Mode", 62_000_000, 14_000_000, 4_000_000, 12, 0.0, True, 42_000_000, []),
        _make_layer1(94_000_000, "net", 265_000_000, 0.036, "high", False, 18_500_000, 5_300_000, 2_100_000, 3_000_000, 2_800_000, 1_900_000, 2, 7_200_000, 18_000_000, [], "Sửa chữa phòng khách", 80_000_000, 20_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(45_500_000, "gross", 122_000_000, 0.034, "high", False, 8_800_000, 2_700_000, 900_000, 1_600_000, 1_450_000, 1_000_000, 0, 0, 8_000_000, [], "iPhone 16 Pro 256GB", 31_000_000, 11_000_000, 2_000_000, 10, 0.0, True, 21_000_000, []),
        _make_layer1(73_000_000, "net", 184_000_000, 0.037, "high", False, 14_200_000, 4_200_000, 1_450_000, 2_500_000, 2_100_000, 1_500_000, 1, 4_100_000, 13_800_000, [], "Máy ảnh Sony A7 IV", 56_000_000, 16_000_000, 3_330_000, 12, 0.0, True, 38_000_000, []),
        _make_layer1(61_000_000, "gross", 156_000_000, 0.038, "high", False, 11_600_000, 3_400_000, 1_150_000, 2_100_000, 1_800_000, 1_200_000, 0, 0, 10_600_000, [], "Khóa học Data Science", 26_000_000, 6_000_000, 2_000_000, 10, 0.0, False, None, []),
        _make_layer1(89_000_000, "net", 232_000_000, 0.036, "high", False, 16_900_000, 4_900_000, 1_800_000, 2_800_000, 2_500_000, 1_800_000, 2, 6_900_000, 17_000_000, [], "Hệ thống điện mặt trời", 72_000_000, 24_000_000, 4_000_000, 12, 0.0, True, 45_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(29_000_000, "net", 24_800_000, 0.038, "medium", False, 5_100_000, 1_700_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp đồng hồ", "required_monthly": 2_050_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Yamaha Freego", 39_000_000, 9_000_000, 3_000_000, 10, 0.0, True, 26_000_000, [{"name": "Du lịch Phú Quốc", "month": 2, "amount": 7_600_000}]),
        _make_layer1(37_500_000, "gross", 33_500_000, 0.04, "medium", True, 6_900_000, 2_250_000, 700_000, 3_100_000, 1_600_000, 1_000_000, 0, 0, 3_200_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_600_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop Dell Inspiron", 33_000_000, 3_000_000, 5_000_000, 6, 0.0, True, 22_000_000, []),
        _make_layer1(26_000_000, "net", 21_500_000, 0.035, "high", False, 4_650_000, 1_550_000, 500_000, 2_800_000, 1_300_000, 800_000, 0, 0, 2_250_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_200_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Màn hình Samsung 32 inch", 21_000_000, 3_000_000, 3_000_000, 6, 0.0, True, 15_000_000, [{"name": "Khám sức khỏe", "month": 3, "amount": 5_400_000}]),
        _make_layer1(43_500_000, "gross", 37_500_000, 0.038, "medium", False, 7_900_000, 2_550_000, None, 3_300_000, None, None, 1, 3_550_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_350_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy rửa bát Hafele", 23_000_000, 5_000_000, 3_000_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 8_100_000}]),
        _make_layer1(23_800_000, "net", 24_200_000, 0.036, "high", False, 4_250_000, 1_350_000, 400_000, 2_450_000, 1_000_000, 700_000, 0, 0, 2_200_000, [], "Khóa học CFA Level 1", 25_000_000, 7_000_000, 2_250_000, 8, 0.0, True, 16_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 6_300_000}]),
        _make_layer1(47_500_000, "net", 40_500_000, 0.041, "medium", True, 8_900_000, 3_150_000, 900_000, 4_150_000, 2_100_000, 1_500_000, 1, 4_050_000, 4_250_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_650_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy điện Feliz S", 34_000_000, 4_000_000, 3_000_000, 10, 0.0, True, 24_000_000, []),
        _make_layer1(33_000_000, "gross", 28_500_000, 0.038, "high", False, 5_950_000, 1_900_000, 600_000, 2_900_000, 1_400_000, 900_000, 0, 0, 2_650_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_750_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Máy pha cà phê espresso", 20_000_000, 4_000_000, 2_000_000, 8, 0.0, True, 14_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 5_300_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(15_800_000, "net", 7_400_000, 0.042, "high", False, 6_500_000, 2_500_000, 400_000, 2_950_000, 1_200_000, 800_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_250_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro Max", 34_000_000, 4_000_000, 5_000_000, 6, 0.0, True, 22_000_000, [{"name": "Sửa xe", "month": 2, "amount": 3_550_000}]),
        _make_layer1(18_800_000, "net", 9_100_000, 0.038, "high", False, 7_600_000, 3_050_000, 500_000, 3_350_000, 1_400_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_650_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop Acer Predator", 42_000_000, 6_000_000, 6_000_000, 6, 0.0, True, 26_000_000, [{"name": "Du lịch", "month": 3, "amount": 4_900_000}]),
        _make_layer1(26_800_000, "gross", 10_200_000, 0.044, "high", False, 10_900_000, 4_150_000, 800_000, 4_350_000, 1_800_000, 1_200_000, 1, 3_350_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_850_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy SH 150i", 82_000_000, 12_000_000, 7_000_000, 10, 0.0, True, 48_000_000, [{"name": "Bảo hiểm", "month": 2, "amount": 6_900_000}]),
        _make_layer1(21_800_000, "net", 8_100_000, 0.038, "medium", False, 8_600_000, 3_450_000, 600_000, 3_750_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 6_100_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy quay Sony FX3", 50_000_000, 10_000_000, 4_000_000, 10, 0.0, False, None, []),
        _make_layer1(13_200_000, "net", 5_900_000, 0.04, "high", False, 5_700_000, 2_250_000, 350_000, 2_550_000, 950_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 2_050_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Future 125", 32_000_000, 8_000_000, 3_000_000, 8, 0.0, True, 22_000_000, [{"name": "Về quê", "month": 1, "amount": 3_450_000}]),
        _make_layer1(34_500_000, "net", 11_800_000, 0.045, "high", False, 13_600_000, 5_150_000, 1_000_000, 5_350_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 7_100_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo phòng bếp", 62_000_000, 12_000_000, 5_000_000, 10, 0.0, True, 35_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 6_300_000}]),
    ]


def build_batch10_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 10: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(59_000_000, "net", 158_000_000, 0.032, "high", False, 11_500_000, 3_300_000, 1_150_000, 2_050_000, 1_850_000, 1_250_000, 0, 0, 10_200_000, [], "MacBook Air M3 15 inch", 35_000_000, 11_000_000, 2_000_000, 12, 0.0, True, 25_000_000, []),
        _make_layer1(87_000_000, "gross", 218_000_000, 0.035, "high", False, 16_800_000, 4_900_000, 1_750_000, 2_900_000, 2_550_000, 1_800_000, 1, 4_500_000, 15_200_000, [], "Xe máy Honda ADV 160", 88_000_000, 28_000_000, 5_000_000, 12, 0.0, True, 58_000_000, []),
        _make_layer1(95_000_000, "net", 268_000_000, 0.036, "high", False, 18_800_000, 5_400_000, 2_100_000, 3_050_000, 2_850_000, 1_950_000, 2, 7_300_000, 18_200_000, [], "Cải tạo sân thượng", 82_000_000, 22_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(46_500_000, "gross", 124_000_000, 0.034, "high", False, 9_000_000, 2_750_000, 920_000, 1_620_000, 1_480_000, 1_000_000, 0, 0, 8_100_000, [], "iPad Pro 13 inch M4", 36_000_000, 12_000_000, 2_000_000, 12, 0.0, True, 24_000_000, []),
        _make_layer1(75_000_000, "net", 188_000_000, 0.037, "high", False, 14_600_000, 4_250_000, 1_480_000, 2_550_000, 2_150_000, 1_500_000, 1, 4_150_000, 14_000_000, [], "Máy ảnh Nikon Zf", 54_000_000, 18_000_000, 3_000_000, 12, 0.0, True, 38_000_000, []),
        _make_layer1(65_000_000, "gross", 164_000_000, 0.038, "high", False, 12_200_000, 3_550_000, 1_200_000, 2_150_000, 1_850_000, 1_250_000, 0, 0, 11_200_000, [], "Khóa học Machine Learning", 30_000_000, 10_000_000, 2_000_000, 10, 0.0, False, None, []),
        _make_layer1(93_000_000, "net", 242_000_000, 0.036, "high", False, 17_600_000, 5_100_000, 1_850_000, 2_950_000, 2_550_000, 1_850_000, 2, 7_100_000, 17_600_000, [], "Hệ thống lọc nước & Bếp từ", 52_000_000, 12_000_000, 3_330_000, 12, 0.0, True, 35_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(28_800_000, "net", 24_600_000, 0.038, "medium", False, 5_100_000, 1_700_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp đồng hồ", "required_monthly": 2_050_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Yamaha Janus", 33_000_000, 6_000_000, 2_700_000, 10, 0.0, True, 22_000_000, [{"name": "Du lịch Đà Lạt", "month": 2, "amount": 7_400_000}]),
        _make_layer1(37_200_000, "gross", 33_200_000, 0.04, "medium", True, 6_850_000, 2_220_000, 700_000, 3_050_000, 1_600_000, 1_000_000, 0, 0, 3_200_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_550_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop Lenovo ThinkPad", 36_000_000, 6_000_000, 5_000_000, 6, 0.0, True, 25_000_000, []),
        _make_layer1(26_200_000, "net", 21_400_000, 0.035, "high", False, 4_650_000, 1_550_000, 500_000, 2_800_000, 1_300_000, 800_000, 0, 0, 2_250_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_200_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Màn hình ASUS ProArt", 18_000_000, 3_000_000, 2_500_000, 6, 0.0, True, 13_000_000, [{"name": "Khám tổng quát", "month": 3, "amount": 5_300_000}]),
        _make_layer1(43_200_000, "gross", 37_200_000, 0.038, "medium", False, 7_850_000, 2_550_000, None, 3_250_000, None, None, 1, 3_500_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_300_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy giặt Bosch", 19_000_000, 4_000_000, 2_500_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 7_900_000}]),
        _make_layer1(23_600_000, "net", 24_100_000, 0.036, "high", False, 4_200_000, 1_350_000, 400_000, 2_420_000, 1_000_000, 700_000, 0, 0, 2_180_000, [], "Khóa học Business English", 22_000_000, 6_000_000, 2_000_000, 8, 0.0, True, 15_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 6_100_000}]),
        _make_layer1(47_200_000, "net", 40_200_000, 0.041, "medium", True, 8_850_000, 3_120_000, 900_000, 4_120_000, 2_100_000, 1_500_000, 1, 4_020_000, 4_220_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_620_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy điện Vento S", 49_000_000, 9_000_000, 4_000_000, 10, 0.0, True, 34_000_000, []),
        _make_layer1(32_800_000, "gross", 28_400_000, 0.038, "high", False, 5_920_000, 1_900_000, 600_000, 2_900_000, 1_400_000, 900_000, 0, 0, 2_620_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_720_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Máy hút bụi Dyson V12", 18_000_000, 2_000_000, 2_000_000, 8, 0.0, True, 12_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 5_200_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(15_600_000, "net", 7_300_000, 0.042, "high", False, 6_450_000, 2_480_000, 400_000, 2_920_000, 1_200_000, 800_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_220_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro", 32_000_000, 2_000_000, 5_000_000, 6, 0.0, True, 20_000_000, [{"name": "Sửa xe", "month": 2, "amount": 3_500_000}]),
        _make_layer1(18_600_000, "net", 9_000_000, 0.038, "high", False, 7_550_000, 3_020_000, 500_000, 3_320_000, 1_400_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_620_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop MSI Raider", 44_000_000, 8_000_000, 6_000_000, 6, 0.0, True, 28_000_000, [{"name": "Du lịch", "month": 3, "amount": 4_850_000}]),
        _make_layer1(26_600_000, "gross", 10_100_000, 0.044, "high", False, 10_850_000, 4_120_000, 800_000, 4_320_000, 1_800_000, 1_200_000, 1, 3_320_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_820_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy SH 160i", 92_000_000, 22_000_000, 7_000_000, 10, 0.0, True, 55_000_000, [{"name": "Bảo hiểm", "month": 2, "amount": 6_850_000}]),
        _make_layer1(21_600_000, "net", 8_050_000, 0.038, "medium", False, 8_550_000, 3_420_000, 600_000, 3_720_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 6_050_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy quay Sony FX6", 56_000_000, 16_000_000, 4_000_000, 10, 0.0, False, None, []),
        _make_layer1(13_100_000, "net", 5_850_000, 0.04, "high", False, 5_650_000, 2_220_000, 350_000, 2_520_000, 950_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 2_020_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Vario 125", 42_000_000, 10_000_000, 4_000_000, 8, 0.0, True, 28_000_000, [{"name": "Về quê", "month": 1, "amount": 3_420_000}]),
        _make_layer1(34_200_000, "net", 11_600_000, 0.045, "high", False, 13_550_000, 5_120_000, 1_000_000, 5_320_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 7_050_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo nội thất", 64_000_000, 14_000_000, 5_000_000, 10, 0.0, True, 36_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 6_250_000}]),
    ]


def build_batch11_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 11: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(53_000_000, "net", 148_000_000, 0.032, "high", False, 10_200_000, 3_100_000, 1_050_000, 1_950_000, 1_750_000, 1_150_000, 0, 0, 9_600_000, [], "Laptop ThinkPad X1 Carbon", 44_000_000, 14_000_000, 2_500_000, 12, 0.0, True, 30_000_000, []),
        _make_layer1(81_000_000, "gross", 204_000_000, 0.035, "high", False, 15_600_000, 4_650_000, 1_620_000, 2_750_000, 2_420_000, 1_650_000, 1, 4_250_000, 14_000_000, [], "Xe máy Yamaha Grande", 50_000_000, 14_000_000, 3_000_000, 12, 0.0, True, 35_000_000, []),
        _make_layer1(96_500_000, "net", 272_000_000, 0.036, "high", False, 18_900_000, 5_450_000, 2_120_000, 3_080_000, 2_880_000, 1_980_000, 2, 7_350_000, 18_400_000, [], "Nâng cấp phòng bếp", 84_000_000, 24_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(44_500_000, "gross", 120_000_000, 0.034, "high", False, 8_700_000, 2_650_000, 900_000, 1_600_000, 1_420_000, 1_000_000, 0, 0, 7_900_000, [], "iPhone 16 Pro 128GB", 28_000_000, 8_000_000, 2_000_000, 10, 0.0, True, 19_000_000, []),
        _make_layer1(71_000_000, "net", 180_000_000, 0.037, "high", False, 14_000_000, 4_150_000, 1_420_000, 2_450_000, 2_120_000, 1_500_000, 1, 4_050_000, 13_400_000, [], "Máy ảnh Sony A7C II", 50_000_000, 14_000_000, 3_000_000, 12, 0.0, True, 35_000_000, []),
        _make_layer1(62_500_000, "gross", 159_000_000, 0.038, "high", False, 11_900_000, 3_450_000, 1_180_000, 2_120_000, 1_820_000, 1_220_000, 0, 0, 10_900_000, [], "Khóa học Cloud Architect", 32_000_000, 12_000_000, 2_000_000, 10, 0.0, False, None, []),
        _make_layer1(88_500_000, "net", 234_000_000, 0.036, "high", False, 16_950_000, 4_950_000, 1_820_000, 2_850_000, 2_520_000, 1_820_000, 2, 6_850_000, 16_900_000, [], "Hệ thống lọc nước & Sấy", 50_000_000, 10_000_000, 3_330_000, 12, 0.0, True, 34_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(28_200_000, "net", 24_200_000, 0.038, "medium", False, 5_050_000, 1_680_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp đồng hồ", "required_monthly": 2_020_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Honda Vision", 36_000_000, 6_000_000, 3_000_000, 10, 0.0, True, 24_000_000, [{"name": "Du lịch Đà Nẵng", "month": 2, "amount": 7_450_000}]),
        _make_layer1(36_800_000, "gross", 33_100_000, 0.04, "medium", True, 6_820_000, 2_210_000, 700_000, 3_020_000, 1_600_000, 1_000_000, 0, 0, 3_200_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_520_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop Asus Zenbook", 35_000_000, 5_000_000, 5_000_000, 6, 0.0, True, 24_000_000, []),
        _make_layer1(25_200_000, "net", 21_100_000, 0.035, "high", False, 4_620_000, 1_520_000, 500_000, 2_780_000, 1_300_000, 800_000, 0, 0, 2_220_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_180_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Màn hình Dell 32 inch", 21_000_000, 6_000_000, 2_500_000, 6, 0.0, True, 14_000_000, [{"name": "Khám tổng quát", "month": 3, "amount": 5_250_000}]),
        _make_layer1(42_200_000, "gross", 36_800_000, 0.038, "medium", False, 7_750_000, 2_520_000, None, 3_220_000, None, None, 1, 3_480_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_250_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy giặt sấy Electrolux", 23_000_000, 5_000_000, 3_000_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 7_850_000}]),
        _make_layer1(23_200_000, "net", 23_800_000, 0.036, "high", False, 4_150_000, 1_320_000, 400_000, 2_410_000, 1_000_000, 700_000, 0, 0, 2_150_000, [], "Khóa học Data Analytics", 21_000_000, 5_000_000, 2_000_000, 8, 0.0, True, 14_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 6_050_000}]),
        _make_layer1(46_800_000, "net", 40_100_000, 0.041, "medium", True, 8_820_000, 3_110_000, 900_000, 4_110_000, 2_100_000, 1_500_000, 1, 4_010_000, 4_210_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_610_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy Honda Lead", 45_000_000, 5_000_000, 4_000_000, 10, 0.0, True, 32_000_000, []),
        _make_layer1(32_200_000, "gross", 28_100_000, 0.038, "high", False, 5_910_000, 1_900_000, 600_000, 2_900_000, 1_400_000, 900_000, 0, 0, 2_610_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_710_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Robot Dreame L10s", 17_000_000, 5_000_000, 2_000_000, 6, 0.0, True, 11_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 5_150_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(15_200_000, "net", 7_250_000, 0.042, "high", False, 6_350_000, 2_420_000, 400_000, 2_820_000, 1_200_000, 800_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_120_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro", 31_000_000, 7_000_000, 4_000_000, 6, 0.0, True, 20_000_000, [{"name": "Sửa xe", "month": 2, "amount": 3_420_000}]),
        _make_layer1(18_200_000, "net", 8_850_000, 0.038, "high", False, 7_450_000, 2_920_000, 500_000, 3_220_000, 1_400_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_520_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop Legion 5", 41_000_000, 11_000_000, 5_000_000, 6, 0.0, True, 26_000_000, [{"name": "Du lịch", "month": 3, "amount": 4_650_000}]),
        _make_layer1(26_200_000, "gross", 9_850_000, 0.044, "high", False, 10_650_000, 4_020_000, 800_000, 4_220_000, 1_800_000, 1_200_000, 1, 3_220_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_720_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy Vespa Sprint", 80_000_000, 20_000_000, 6_000_000, 10, 0.0, True, 48_000_000, [{"name": "Bảo hiểm", "month": 2, "amount": 6_650_000}]),
        _make_layer1(21_200_000, "net", 7_850_000, 0.038, "medium", False, 8_450_000, 3_320_000, 600_000, 3_620_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 5_950_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy quay Sony A7S3", 50_000_000, 10_000_000, 4_000_000, 10, 0.0, False, None, []),
        _make_layer1(12_700_000, "net", 5_650_000, 0.04, "high", False, 5_550_000, 2_120_000, 350_000, 2_420_000, 950_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 1_980_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Wave RSX", 25_000_000, 5_000_000, 2_500_000, 8, 0.0, True, 17_000_000, [{"name": "Về quê", "month": 1, "amount": 3_320_000}]),
        _make_layer1(33_800_000, "net", 11_300_000, 0.045, "high", False, 13_450_000, 5_020_000, 1_000_000, 5_220_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 6_950_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo phòng khách", 61_000_000, 11_000_000, 5_000_000, 10, 0.0, True, 35_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 6_150_000}]),
    ]


def build_batch12_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 12: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(51_000_000, "net", 142_000_000, 0.032, "high", False, 10_000_000, 3_000_000, 1_000_000, 1_900_000, 1_700_000, 1_100_000, 0, 0, 9_400_000, [], "Laptop Dell XPS 13", 38_000_000, 14_000_000, 2_000_000, 12, 0.0, True, 26_000_000, []),
        _make_layer1(79_000_000, "gross", 198_000_000, 0.035, "high", False, 15_200_000, 4_550_000, 1_580_000, 2_650_000, 2_380_000, 1_620_000, 1, 4_200_000, 13_600_000, [], "Xe máy Honda SH 125i", 78_000_000, 30_000_000, 4_000_000, 12, 0.0, True, 52_000_000, []),
        _make_layer1(97_500_000, "net", 274_000_000, 0.036, "high", False, 19_100_000, 5_480_000, 2_150_000, 3_120_000, 2_920_000, 2_000_000, 2, 7_400_000, 18_600_000, [], "Cải tạo phòng khách", 86_000_000, 26_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(43_500_000, "gross", 116_000_000, 0.034, "high", False, 8_500_000, 2_580_000, 880_000, 1_580_000, 1_400_000, 980_000, 0, 0, 7_700_000, [], "Samsung Galaxy S25 Ultra", 32_000_000, 12_000_000, 2_000_000, 10, 0.0, True, 22_000_000, []),
        _make_layer1(69_000_000, "net", 174_000_000, 0.037, "high", False, 13_500_000, 4_050_000, 1_400_000, 2_400_000, 2_080_000, 1_480_000, 1, 4_000_000, 13_000_000, [], "Máy ảnh Fujifilm X-T5", 46_000_000, 10_000_000, 3_000_000, 12, 0.0, True, 32_000_000, []),
        _make_layer1(60_500_000, "gross", 154_000_000, 0.038, "high", False, 11_500_000, 3_380_000, 1_150_000, 2_080_000, 1_780_000, 1_200_000, 0, 0, 10_500_000, [], "Khóa học MBA Online", 44_000_000, 20_000_000, 2_000_000, 12, 0.0, False, None, []),
        _make_layer1(86_500_000, "net", 226_000_000, 0.036, "high", False, 16_600_000, 4_880_000, 1_800_000, 2_820_000, 2_480_000, 1_800_000, 2, 6_700_000, 16_600_000, [], "Bộ thiết bị nhà thông minh", 48_000_000, 8_000_000, 3_330_000, 12, 0.0, True, 32_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(27_800_000, "net", 23_800_000, 0.038, "medium", False, 5_020_000, 1_660_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp đồng hồ", "required_monthly": 2_010_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Yamaha Latte", 39_000_000, 9_000_000, 3_000_000, 10, 0.0, True, 26_000_000, [{"name": "Du lịch Phú Quốc", "month": 2, "amount": 7_400_000}]),
        _make_layer1(36_200_000, "gross", 32_600_000, 0.04, "medium", True, 6_780_000, 2_190_000, 700_000, 2_980_000, 1_600_000, 1_000_000, 0, 0, 3_150_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_480_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop MacBook Air M2", 32_000_000, 2_000_000, 5_000_000, 6, 0.0, True, 22_000_000, []),
        _make_layer1(24_800_000, "net", 20_800_000, 0.035, "high", False, 4_580_000, 1_510_000, 500_000, 2_760_000, 1_300_000, 800_000, 0, 0, 2_200_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_160_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Màn hình LG UltraWide", 19_000_000, 4_000_000, 2_500_000, 6, 0.0, True, 13_000_000, [{"name": "Khám sức khỏe", "month": 3, "amount": 5_200_000}]),
        _make_layer1(41_800_000, "gross", 36_400_000, 0.038, "medium", False, 7_680_000, 2_500_000, None, 3_200_000, None, None, 1, 3_450_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_220_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy giặt Samsung 11kg", 18_000_000, 3_000_000, 2_500_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 7_800_000}]),
        _make_layer1(22_800_000, "net", 23_400_000, 0.036, "high", False, 4_120_000, 1_310_000, 400_000, 2_390_000, 1_000_000, 700_000, 0, 0, 2_120_000, [], "Khóa học Python & SQL", 19_000_000, 3_000_000, 2_000_000, 8, 0.0, True, 13_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 6_000_000}]),
        _make_layer1(46_200_000, "net", 39_600_000, 0.041, "medium", True, 8_750_000, 3_080_000, 900_000, 4_080_000, 2_100_000, 1_500_000, 1, 4_000_000, 4_180_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_580_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy điện Klara S2", 38_000_000, 8_000_000, 3_000_000, 10, 0.0, True, 26_000_000, []),
        _make_layer1(31_800_000, "gross", 27_800_000, 0.038, "high", False, 5_880_000, 1_890_000, 600_000, 2_880_000, 1_400_000, 900_000, 0, 0, 2_580_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_680_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Máy lọc nước Karofi", 15_000_000, 3_000_000, 2_000_000, 6, 0.0, True, 10_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 5_100_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(14_800_000, "net", 7_150_000, 0.042, "high", False, 6_280_000, 2_380_000, 400_000, 2_780_000, 1_200_000, 800_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_080_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro Max", 34_000_000, 4_000_000, 5_000_000, 6, 0.0, True, 22_000_000, [{"name": "Sửa xe", "month": 2, "amount": 3_380_000}]),
        _make_layer1(17_800_000, "net", 8_750_000, 0.038, "high", False, 7_380_000, 2_880_000, 500_000, 3_180_000, 1_400_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_480_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop ROG Strix", 40_000_000, 10_000_000, 5_000_000, 6, 0.0, True, 25_000_000, [{"name": "Du lịch", "month": 3, "amount": 4_600_000}]),
        _make_layer1(25_800_000, "gross", 9_750_000, 0.044, "high", False, 10_580_000, 3_980_000, 800_000, 4_180_000, 1_800_000, 1_200_000, 1, 3_180_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_680_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy Honda Winner X", 50_000_000, 10_000_000, 4_000_000, 10, 0.0, True, 34_000_000, [{"name": "Bảo hiểm", "month": 2, "amount": 6_580_000}]),
        _make_layer1(20_800_000, "net", 7_750_000, 0.038, "medium", False, 8_380_000, 3_280_000, 600_000, 3_580_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 5_880_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy quay Sony FX30", 46_000_000, 6_000_000, 4_000_000, 10, 0.0, False, None, []),
        _make_layer1(12_300_000, "net", 5_550_000, 0.04, "high", False, 5_480_000, 2_080_000, 350_000, 2_380_000, 950_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 1_920_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Wave Blade", 22_000_000, 2_000_000, 2_500_000, 8, 0.0, True, 16_000_000, [{"name": "Về quê", "month": 1, "amount": 3_280_000}]),
        _make_layer1(33_200_000, "net", 11_100_000, 0.045, "high", False, 13_350_000, 4_980_000, 1_000_000, 5_180_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 6_880_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo phòng ngủ", 58_000_000, 8_000_000, 5_000_000, 10, 0.0, True, 34_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 6_080_000}]),
    ]


def build_batch13_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 13: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(54_500_000, "net", 149_000_000, 0.032, "high", False, 10_600_000, 3_150_000, 1_080_000, 1_980_000, 1_780_000, 1_180_000, 0, 0, 9_700_000, [], "Laptop HP Spectre x360", 39_000_000, 15_000_000, 2_000_000, 12, 0.0, True, 27_000_000, []),
        _make_layer1(82_500_000, "gross", 206_000_000, 0.035, "high", False, 15_800_000, 4_700_000, 1_640_000, 2_780_000, 2_450_000, 1_680_000, 1, 4_300_000, 14_100_000, [], "Xe máy Honda SH 160i", 90_000_000, 30_000_000, 5_000_000, 12, 0.0, True, 60_000_000, []),
        _make_layer1(98_500_000, "net", 276_000_000, 0.036, "high", False, 19_200_000, 5_500_000, 2_180_000, 3_150_000, 2_950_000, 2_000_000, 2, 7_450_000, 18_700_000, [], "Cải tạo căn hộ", 88_000_000, 28_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(46_000_000, "gross", 123_000_000, 0.034, "high", False, 8_900_000, 2_720_000, 910_000, 1_610_000, 1_460_000, 1_000_000, 0, 0, 8_050_000, [], "iPhone 16 Pro Max", 34_000_000, 10_000_000, 2_000_000, 12, 0.0, True, 24_000_000, []),
        _make_layer1(71_500_000, "net", 181_000_000, 0.037, "high", False, 14_100_000, 4_180_000, 1_440_000, 2_480_000, 2_140_000, 1_500_000, 1, 4_080_000, 13_500_000, [], "Máy ảnh Nikon Z6 II", 52_000_000, 16_000_000, 3_000_000, 12, 0.0, True, 36_000_000, []),
        _make_layer1(63_500_000, "gross", 161_000_000, 0.038, "high", False, 12_100_000, 3_520_000, 1_190_000, 2_140_000, 1_840_000, 1_240_000, 0, 0, 11_100_000, [], "Khóa học CFA Level 2", 34_000_000, 14_000_000, 2_000_000, 10, 0.0, False, None, []),
        _make_layer1(89_500_000, "net", 236_000_000, 0.036, "high", False, 17_050_000, 4_980_000, 1_840_000, 2_880_000, 2_540_000, 1_840_000, 2, 6_920_000, 17_100_000, [], "Hệ thống điện mặt trời", 68_000_000, 20_000_000, 4_000_000, 12, 0.0, True, 44_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(28_400_000, "net", 24_400_000, 0.038, "medium", False, 5_080_000, 1_690_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp đồng hồ", "required_monthly": 2_040_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Honda Vision", 37_000_000, 7_000_000, 3_000_000, 10, 0.0, True, 25_000_000, [{"name": "Du lịch Đà Lạt", "month": 2, "amount": 7_500_000}]),
        _make_layer1(36_900_000, "gross", 33_200_000, 0.04, "medium", True, 6_840_000, 2_220_000, 700_000, 3_040_000, 1_600_000, 1_000_000, 0, 0, 3_210_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_540_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop LG Gram 14", 35_000_000, 5_000_000, 5_000_000, 6, 0.0, True, 24_000_000, []),
        _make_layer1(25_400_000, "net", 21_200_000, 0.035, "high", False, 4_640_000, 1_540_000, 500_000, 2_790_000, 1_300_000, 800_000, 0, 0, 2_240_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_190_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Màn hình Samsung 32 inch", 21_000_000, 6_000_000, 2_500_000, 6, 0.0, True, 14_000_000, [{"name": "Khám tổng quát", "month": 3, "amount": 5_280_000}]),
        _make_layer1(42_400_000, "gross", 37_000_000, 0.038, "medium", False, 7_780_000, 2_540_000, None, 3_240_000, None, None, 1, 3_490_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_280_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy giặt sấy LG", 24_000_000, 6_000_000, 3_000_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 7_880_000}]),
        _make_layer1(23_400_000, "net", 23_900_000, 0.036, "high", False, 4_180_000, 1_340_000, 400_000, 2_420_000, 1_000_000, 700_000, 0, 0, 2_160_000, [], "Khóa học Data Science", 22_000_000, 6_000_000, 2_000_000, 8, 0.0, True, 14_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 6_080_000}]),
        _make_layer1(46_900_000, "net", 40_150_000, 0.041, "medium", True, 8_840_000, 3_120_000, 900_000, 4_120_000, 2_100_000, 1_500_000, 1, 4_020_000, 4_220_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_620_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy Honda Lead", 45_000_000, 5_000_000, 4_000_000, 10, 0.0, True, 32_000_000, []),
        _make_layer1(32_400_000, "gross", 28_200_000, 0.038, "high", False, 5_920_000, 1_900_000, 600_000, 2_900_000, 1_400_000, 900_000, 0, 0, 2_620_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_720_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Robot Roborock", 19_000_000, 4_000_000, 2_500_000, 6, 0.0, True, 13_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 5_180_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(15_400_000, "net", 7_280_000, 0.042, "high", False, 6_380_000, 2_440_000, 400_000, 2_840_000, 1_200_000, 800_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_140_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro", 31_000_000, 7_000_000, 4_000_000, 6, 0.0, True, 20_000_000, [{"name": "Sửa xe", "month": 2, "amount": 3_440_000}]),
        _make_layer1(18_400_000, "net", 8_900_000, 0.038, "high", False, 7_480_000, 2_940_000, 500_000, 3_240_000, 1_400_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_540_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop Legion 5", 41_000_000, 11_000_000, 5_000_000, 6, 0.0, True, 26_000_000, [{"name": "Du lịch", "month": 3, "amount": 4_680_000}]),
        _make_layer1(26_400_000, "gross", 9_900_000, 0.044, "high", False, 10_680_000, 4_040_000, 800_000, 4_240_000, 1_800_000, 1_200_000, 1, 3_240_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_740_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy Vespa Sprint", 80_000_000, 20_000_000, 6_000_000, 10, 0.0, True, 48_000_000, [{"name": "Bảo hiểm", "month": 2, "amount": 6_680_000}]),
        _make_layer1(21_400_000, "net", 7_900_000, 0.038, "medium", False, 8_480_000, 3_340_000, 600_000, 3_640_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 5_980_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy quay Sony FX30", 48_000_000, 8_000_000, 4_000_000, 10, 0.0, False, None, []),
        _make_layer1(12_900_000, "net", 5_700_000, 0.04, "high", False, 5_580_000, 2_140_000, 350_000, 2_440_000, 950_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 1_990_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Wave RSX", 25_000_000, 5_000_000, 2_500_000, 8, 0.0, True, 17_000_000, [{"name": "Về quê", "month": 1, "amount": 3_340_000}]),
        _make_layer1(33_900_000, "net", 11_400_000, 0.045, "high", False, 13_480_000, 5_040_000, 1_000_000, 5_240_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 6_980_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo phòng khách", 61_000_000, 11_000_000, 5_000_000, 10, 0.0, True, 35_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 6_180_000}]),
    ]


def build_batch14_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 14: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(56_500_000, "net", 154_000_000, 0.032, "high", False, 11_100_000, 3_250_000, 1_120_000, 2_020_000, 1_820_000, 1_220_000, 0, 0, 10_100_000, [], "Laptop Dell Latitude 7440", 36_000_000, 12_000_000, 2_000_000, 12, 0.0, True, 25_000_000, []),
        _make_layer1(84_500_000, "gross", 212_000_000, 0.035, "high", False, 16_200_000, 4_820_000, 1_700_000, 2_820_000, 2_500_000, 1_780_000, 1, 4_400_000, 14_600_000, [], "Xe máy Honda PCX 160", 72_000_000, 24_000_000, 4_000_000, 12, 0.0, True, 48_000_000, []),
        _make_layer1(99_500_000, "net", 278_000_000, 0.036, "high", False, 19_400_000, 5_520_000, 2_200_000, 3_180_000, 2_980_000, 2_000_000, 2, 7_480_000, 18_900_000, [], "Cải tạo phòng khách & bếp", 94_000_000, 34_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(48_500_000, "gross", 129_000_000, 0.034, "high", False, 9_450_000, 2_920_000, 960_000, 1_710_000, 1_510_000, 1_000_000, 0, 0, 8_450_000, [], "Galaxy Tab S9 Ultra", 32_000_000, 8_000_000, 2_000_000, 12, 0.0, True, 22_000_000, []),
        _make_layer1(74_500_000, "net", 186_000_000, 0.037, "high", False, 14_550_000, 4_220_000, 1_490_000, 2_520_000, 2_180_000, 1_500_000, 1, 4_180_000, 13_950_000, [], "Máy ảnh Sony A7C II", 58_000_000, 18_000_000, 3_330_000, 12, 0.0, True, 40_000_000, []),
        _make_layer1(64_500_000, "gross", 163_000_000, 0.038, "high", False, 12_150_000, 3_540_000, 1_200_000, 2_140_000, 1_840_000, 1_240_000, 0, 0, 11_150_000, [], "Khóa học AWS Solutions", 28_000_000, 8_000_000, 2_000_000, 10, 0.0, False, None, []),
        _make_layer1(91_500_000, "net", 239_000_000, 0.036, "high", False, 17_300_000, 5_020_000, 1_820_000, 2_920_000, 2_520_000, 1_820_000, 2, 7_020_000, 17_300_000, [], "Máy lọc nước & Máy rửa bát", 52_000_000, 12_000_000, 3_330_000, 12, 0.0, True, 35_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(29_200_000, "net", 24_900_000, 0.038, "medium", False, 5_120_000, 1_710_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp đồng hồ", "required_monthly": 2_060_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Yamaha Grande", 48_000_000, 8_000_000, 4_000_000, 10, 0.0, True, 32_000_000, [{"name": "Du lịch Đà Lạt", "month": 2, "amount": 7_650_000}]),
        _make_layer1(37_800_000, "gross", 33_800_000, 0.04, "medium", True, 6_950_000, 2_260_000, 700_000, 3_120_000, 1_600_000, 1_000_000, 0, 0, 3_220_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_620_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop MacBook Air 15", 34_000_000, 4_000_000, 5_000_000, 6, 0.0, True, 24_000_000, []),
        _make_layer1(26_400_000, "net", 21_600_000, 0.035, "high", False, 4_680_000, 1_560_000, 500_000, 2_820_000, 1_300_000, 800_000, 0, 0, 2_260_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_210_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Màn hình BenQ 27 inch", 17_000_000, 2_000_000, 2_500_000, 6, 0.0, True, 12_000_000, [{"name": "Khám tổng quát", "month": 3, "amount": 5_450_000}]),
        _make_layer1(43_800_000, "gross", 37_800_000, 0.038, "medium", False, 7_950_000, 2_560_000, None, 3_320_000, None, None, 1, 3_560_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_360_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy sấy bơm nhiệt Samsung", 18_000_000, 3_000_000, 2_500_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 8_150_000}]),
        _make_layer1(23_900_000, "net", 24_300_000, 0.036, "high", False, 4_280_000, 1_360_000, 400_000, 2_460_000, 1_000_000, 700_000, 0, 0, 2_210_000, [], "Khóa học Python & AI", 24_000_000, 6_000_000, 2_250_000, 8, 0.0, True, 16_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 6_350_000}]),
        _make_layer1(47_800_000, "net", 40_800_000, 0.041, "medium", True, 8_950_000, 3_160_000, 900_000, 4_160_000, 2_100_000, 1_500_000, 1, 4_060_000, 4_260_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_660_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy điện VinFast Klara", 36_000_000, 6_000_000, 3_000_000, 10, 0.0, True, 25_000_000, []),
        _make_layer1(33_200_000, "gross", 28_600_000, 0.038, "high", False, 5_980_000, 1_910_000, 600_000, 2_920_000, 1_400_000, 900_000, 0, 0, 2_660_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_760_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Máy pha cà phê Breville", 24_000_000, 4_000_000, 2_500_000, 8, 0.0, True, 16_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 5_350_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(15_900_000, "net", 7_450_000, 0.042, "high", False, 6_520_000, 2_510_000, 400_000, 2_960_000, 1_200_000, 800_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_260_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro Max", 34_000_000, 4_000_000, 5_000_000, 6, 0.0, True, 22_000_000, [{"name": "Sửa xe", "month": 2, "amount": 3_560_000}]),
        _make_layer1(18_900_000, "net", 9_150_000, 0.038, "high", False, 7_620_000, 3_060_000, 500_000, 3_360_000, 1_400_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_660_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop Predator Helios", 42_000_000, 6_000_000, 6_000_000, 6, 0.0, True, 26_000_000, [{"name": "Du lịch", "month": 3, "amount": 4_920_000}]),
        _make_layer1(26_900_000, "gross", 10_250_000, 0.044, "high", False, 10_920_000, 4_160_000, 800_000, 4_360_000, 1_800_000, 1_200_000, 1, 3_360_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_860_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy SH 150i", 82_000_000, 12_000_000, 7_000_000, 10, 0.0, True, 48_000_000, [{"name": "Bảo hiểm", "month": 2, "amount": 6_920_000}]),
        _make_layer1(21_900_000, "net", 8_150_000, 0.038, "medium", False, 8_620_000, 3_460_000, 600_000, 3_760_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 6_120_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy quay Sony FX3", 50_000_000, 10_000_000, 4_000_000, 10, 0.0, False, None, []),
        _make_layer1(13_300_000, "net", 5_950_000, 0.04, "high", False, 5_720_000, 2_260_000, 350_000, 2_560_000, 950_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 2_060_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Future 125", 32_000_000, 8_000_000, 3_000_000, 8, 0.0, True, 22_000_000, [{"name": "Về quê", "month": 1, "amount": 3_460_000}]),
        _make_layer1(34_600_000, "net", 11_850_000, 0.045, "high", False, 13_620_000, 5_160_000, 1_000_000, 5_360_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 7_120_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo phòng bếp", 62_000_000, 12_000_000, 5_000_000, 10, 0.0, True, 35_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 6_320_000}]),
    ]


def build_batch15_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 15: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(58_500_000, "net", 156_000_000, 0.032, "high", False, 11_300_000, 3_280_000, 1_140_000, 2_040_000, 1_840_000, 1_240_000, 0, 0, 10_150_000, [], "MacBook Air M3 15", 36_000_000, 12_000_000, 2_000_000, 12, 0.0, True, 25_000_000, []),
        _make_layer1(85_500_000, "gross", 214_000_000, 0.035, "high", False, 16_400_000, 4_850_000, 1_720_000, 2_850_000, 2_520_000, 1_780_000, 1, 4_420_000, 14_800_000, [], "Xe máy Honda ADV 160", 86_000_000, 26_000_000, 5_000_000, 12, 0.0, True, 56_000_000, []),
        _make_layer1(95_500_000, "net", 269_000_000, 0.036, "high", False, 18_850_000, 5_420_000, 2_120_000, 3_060_000, 2_860_000, 1_960_000, 2, 7_320_000, 18_300_000, [], "Cải tạo phòng ngủ", 80_000_000, 20_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(47_500_000, "gross", 126_000_000, 0.034, "high", False, 9_250_000, 2_820_000, 950_000, 1_660_000, 1_500_000, 1_000_000, 0, 0, 8_250_000, [], "iPad Pro M4 11 inch", 31_000_000, 11_000_000, 2_000_000, 10, 0.0, True, 21_000_000, []),
        _make_layer1(75_500_000, "net", 190_000_000, 0.037, "high", False, 14_700_000, 4_280_000, 1_500_000, 2_580_000, 2_180_000, 1_500_000, 1, 4_180_000, 14_100_000, [], "Máy ảnh Nikon Zf", 55_000_000, 19_000_000, 3_000_000, 12, 0.0, True, 38_000_000, []),
        _make_layer1(65_500_000, "gross", 165_000_000, 0.038, "high", False, 12_300_000, 3_580_000, 1_200_000, 2_160_000, 1_860_000, 1_260_000, 0, 0, 11_300_000, [], "Khóa học AI & LLM", 32_000_000, 12_000_000, 2_000_000, 10, 0.0, False, None, []),
        _make_layer1(92_500_000, "net", 241_000_000, 0.036, "high", False, 17_550_000, 5_080_000, 1_840_000, 2_940_000, 2_540_000, 1_840_000, 2, 7_080_000, 17_550_000, [], "Máy lọc nước & Bếp từ", 50_000_000, 10_000_000, 3_330_000, 12, 0.0, True, 34_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(28_600_000, "net", 24_500_000, 0.038, "medium", False, 5_090_000, 1_690_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp đồng hồ", "required_monthly": 2_030_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Yamaha Janus", 34_000_000, 7_000_000, 2_700_000, 10, 0.0, True, 23_000_000, [{"name": "Du lịch Đà Lạt", "month": 2, "amount": 7_420_000}]),
        _make_layer1(37_100_000, "gross", 33_300_000, 0.04, "medium", True, 6_840_000, 2_210_000, 700_000, 3_030_000, 1_600_000, 1_000_000, 0, 0, 3_200_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_530_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop ThinkPad T14s", 35_000_000, 5_000_000, 5_000_000, 6, 0.0, True, 24_000_000, []),
        _make_layer1(25_800_000, "net", 21_300_000, 0.035, "high", False, 4_630_000, 1_530_000, 500_000, 2_790_000, 1_300_000, 800_000, 0, 0, 2_230_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_190_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Màn hình ASUS ProArt", 19_000_000, 4_000_000, 2_500_000, 6, 0.0, True, 13_000_000, [{"name": "Khám tổng quát", "month": 3, "amount": 5_260_000}]),
        _make_layer1(42_800_000, "gross", 37_100_000, 0.038, "medium", False, 7_820_000, 2_530_000, None, 3_230_000, None, None, 1, 3_490_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_290_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy giặt Bosch", 20_000_000, 5_000_000, 2_500_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 7_860_000}]),
        _make_layer1(23_300_000, "net", 23_950_000, 0.036, "high", False, 4_190_000, 1_340_000, 400_000, 2_410_000, 1_000_000, 700_000, 0, 0, 2_170_000, [], "Khóa học Business English", 23_000_000, 7_000_000, 2_000_000, 8, 0.0, True, 15_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 6_060_000}]),
        _make_layer1(47_100_000, "net", 40_150_000, 0.041, "medium", True, 8_830_000, 3_110_000, 900_000, 4_110_000, 2_100_000, 1_500_000, 1, 4_010_000, 4_210_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_610_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy điện Vento S", 48_000_000, 8_000_000, 4_000_000, 10, 0.0, True, 33_000_000, []),
        _make_layer1(32_600_000, "gross", 28_300_000, 0.038, "high", False, 5_910_000, 1_900_000, 600_000, 2_890_000, 1_400_000, 900_000, 0, 0, 2_610_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_710_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Máy hút bụi Dyson V12", 18_000_000, 2_000_000, 2_000_000, 8, 0.0, True, 12_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 5_160_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(15_300_000, "net", 7_260_000, 0.042, "high", False, 6_420_000, 2_460_000, 400_000, 2_880_000, 1_200_000, 800_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_180_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro", 32_000_000, 2_000_000, 5_000_000, 6, 0.0, True, 20_000_000, [{"name": "Sửa xe", "month": 2, "amount": 3_460_000}]),
        _make_layer1(18_300_000, "net", 8_950_000, 0.038, "high", False, 7_520_000, 2_980_000, 500_000, 3_280_000, 1_400_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_580_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop MSI Raider", 44_000_000, 8_000_000, 6_000_000, 6, 0.0, True, 28_000_000, [{"name": "Du lịch", "month": 3, "amount": 4_750_000}]),
        _make_layer1(26_300_000, "gross", 9_950_000, 0.044, "high", False, 10_750_000, 4_080_000, 800_000, 4_280_000, 1_800_000, 1_200_000, 1, 3_280_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_780_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy SH 160i", 92_000_000, 22_000_000, 7_000_000, 10, 0.0, True, 55_000_000, [{"name": "Bảo hiểm", "month": 2, "amount": 6_750_000}]),
        _make_layer1(21_300_000, "net", 7_950_000, 0.038, "medium", False, 8_520_000, 3_380_000, 600_000, 3_680_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 6_000_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy quay Sony FX6", 56_000_000, 16_000_000, 4_000_000, 10, 0.0, False, None, []),
        _make_layer1(12_800_000, "net", 5_750_000, 0.04, "high", False, 5_600_000, 2_180_000, 350_000, 2_480_000, 950_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 2_000_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Vario 125", 42_000_000, 10_000_000, 4_000_000, 8, 0.0, True, 28_000_000, [{"name": "Về quê", "month": 1, "amount": 3_380_000}]),
        _make_layer1(34_100_000, "net", 11_500_000, 0.045, "high", False, 13_500_000, 5_080_000, 1_000_000, 5_280_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 7_000_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo nội thất", 64_000_000, 14_000_000, 5_000_000, 10, 0.0, True, 36_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 6_200_000}]),
    ]


def build_batch16_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 16: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(53_500_000, "net", 147_000_000, 0.032, "high", False, 10_300_000, 3_120_000, 1_060_000, 1_960_000, 1_760_000, 1_160_000, 0, 0, 9_650_000, [], "Laptop ThinkPad T14", 36_000_000, 12_000_000, 2_000_000, 12, 0.0, True, 25_000_000, []),
        _make_layer1(81_500_000, "gross", 205_000_000, 0.035, "high", False, 15_700_000, 4_680_000, 1_630_000, 2_760_000, 2_430_000, 1_660_000, 1, 4_280_000, 14_050_000, [], "Xe máy Honda Lead", 45_000_000, 9_000_000, 3_000_000, 12, 0.0, True, 32_000_000, []),
        _make_layer1(96_800_000, "net", 273_000_000, 0.036, "high", False, 18_950_000, 5_460_000, 2_130_000, 3_090_000, 2_890_000, 1_990_000, 2, 7_380_000, 18_450_000, [], "Nâng cấp phòng khách", 84_000_000, 24_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(44_800_000, "gross", 121_000_000, 0.034, "high", False, 8_750_000, 2_680_000, 905_000, 1_605_000, 1_430_000, 1_000_000, 0, 0, 7_950_000, [], "iPhone 16 Plus", 29_000_000, 9_000_000, 2_000_000, 10, 0.0, True, 20_000_000, []),
        _make_layer1(71_800_000, "net", 182_000_000, 0.037, "high", False, 14_150_000, 4_190_000, 1_445_000, 2_490_000, 2_150_000, 1_500_000, 1, 4_090_000, 13_550_000, [], "Máy ảnh Sony ZV-E1", 52_000_000, 16_000_000, 3_000_000, 12, 0.0, True, 36_000_000, []),
        _make_layer1(62_800_000, "gross", 160_000_000, 0.038, "high", False, 11_950_000, 3_480_000, 1_185_000, 2_130_000, 1_830_000, 1_230_000, 0, 0, 10_950_000, [], "Khóa học Cloud DevOps", 32_000_000, 12_000_000, 2_000_000, 10, 0.0, False, None, []),
        _make_layer1(88_800_000, "net", 235_000_000, 0.036, "high", False, 17_000_000, 4_960_000, 1_830_000, 2_860_000, 2_530_000, 1_830_000, 2, 6_880_000, 16_950_000, [], "Hệ thống lọc nước & Sấy", 50_000_000, 10_000_000, 3_330_000, 12, 0.0, True, 34_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(28_300_000, "net", 24_300_000, 0.038, "medium", False, 5_060_000, 1_685_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp đồng hồ", "required_monthly": 2_025_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Yamaha Janus", 33_000_000, 6_000_000, 2_700_000, 10, 0.0, True, 22_000_000, [{"name": "Du lịch Phú Quốc", "month": 2, "amount": 7_460_000}]),
        _make_layer1(36_700_000, "gross", 33_050_000, 0.04, "medium", True, 6_810_000, 2_205_000, 700_000, 3_015_000, 1_600_000, 1_000_000, 0, 0, 3_195_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_515_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop Dell XPS 14", 42_000_000, 12_000_000, 5_000_000, 6, 0.0, True, 28_000_000, []),
        _make_layer1(25_300_000, "net", 21_150_000, 0.035, "high", False, 4_625_000, 1_525_000, 500_000, 2_785_000, 1_300_000, 800_000, 0, 0, 2_225_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_185_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Màn hình LG DualUp", 20_000_000, 5_000_000, 2_500_000, 6, 0.0, True, 14_000_000, [{"name": "Khám tổng quát", "month": 3, "amount": 5_260_000}]),
        _make_layer1(42_300_000, "gross", 36_900_000, 0.038, "medium", False, 7_760_000, 2_525_000, None, 3_225_000, None, None, 1, 3_485_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_260_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy giặt Electrolux", 22_000_000, 4_000_000, 3_000_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 7_860_000}]),
        _make_layer1(23_100_000, "net", 23_750_000, 0.036, "high", False, 4_140_000, 1_315_000, 400_000, 2_405_000, 1_000_000, 700_000, 0, 0, 2_145_000, [], "Khóa học Python & SQL", 20_000_000, 4_000_000, 2_000_000, 8, 0.0, True, 14_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 6_040_000}]),
        _make_layer1(46_700_000, "net", 40_050_000, 0.041, "medium", True, 8_810_000, 3_105_000, 900_000, 4_105_000, 2_100_000, 1_500_000, 1, 4_005_000, 4_205_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_605_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy Honda Air Blade", 54_000_000, 14_000_000, 4_000_000, 10, 0.0, True, 35_000_000, []),
        _make_layer1(32_100_000, "gross", 28_050_000, 0.038, "high", False, 5_905_000, 1_900_000, 600_000, 2_895_000, 1_400_000, 900_000, 0, 0, 2_605_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_705_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Robot Dreame X30", 24_000_000, 4_000_000, 2_500_000, 8, 0.0, True, 16_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 5_140_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(15_100_000, "net", 7_220_000, 0.042, "high", False, 6_340_000, 2_410_000, 400_000, 2_810_000, 1_200_000, 800_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_110_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro", 31_000_000, 7_000_000, 4_000_000, 6, 0.0, True, 20_000_000, [{"name": "Sửa xe", "month": 2, "amount": 3_410_000}]),
        _make_layer1(18_100_000, "net", 8_820_000, 0.038, "high", False, 7_440_000, 2_910_000, 500_000, 3_210_000, 1_400_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_510_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop Legion 5", 41_000_000, 11_000_000, 5_000_000, 6, 0.0, True, 26_000_000, [{"name": "Du lịch", "month": 3, "amount": 4_620_000}]),
        _make_layer1(26_100_000, "gross", 9_820_000, 0.044, "high", False, 10_640_000, 4_010_000, 800_000, 4_210_000, 1_800_000, 1_200_000, 1, 3_210_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_710_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy Vespa Sprint", 80_000_000, 20_000_000, 6_000_000, 10, 0.0, True, 48_000_000, [{"name": "Bảo hiểm", "month": 2, "amount": 6_620_000}]),
        _make_layer1(21_100_000, "net", 7_820_000, 0.038, "medium", False, 8_440_000, 3_310_000, 600_000, 3_610_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 5_940_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy quay Sony A7S3", 50_000_000, 10_000_000, 4_000_000, 10, 0.0, False, None, []),
        _make_layer1(12_600_000, "net", 5_620_000, 0.04, "high", False, 5_540_000, 2_110_000, 350_000, 2_410_000, 950_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 1_970_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Wave RSX", 25_000_000, 5_000_000, 2_500_000, 8, 0.0, True, 17_000_000, [{"name": "Về quê", "month": 1, "amount": 3_310_000}]),
        _make_layer1(33_700_000, "net", 11_250_000, 0.045, "high", False, 13_420_000, 5_010_000, 1_000_000, 5_210_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 6_940_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo phòng khách", 61_000_000, 11_000_000, 5_000_000, 10, 0.0, True, 35_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 6_140_000}]),
    ]


def build_batch17_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 17: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(55_500_000, "net", 151_000_000, 0.032, "high", False, 10_900_000, 3_220_000, 1_110_000, 2_010_000, 1_810_000, 1_210_000, 0, 0, 9_900_000, [], "Laptop MSI Prestige", 38_000_000, 14_000_000, 2_000_000, 12, 0.0, True, 26_000_000, []),
        _make_layer1(80_500_000, "gross", 201_000_000, 0.035, "high", False, 15_550_000, 4_620_000, 1_610_000, 2_720_000, 2_410_000, 1_610_000, 1, 4_220_000, 13_850_000, [], "Xe máy Yamaha Grande", 52_000_000, 16_000_000, 3_000_000, 12, 0.0, True, 36_000_000, []),
        _make_layer1(97_800_000, "net", 275_000_000, 0.036, "high", False, 19_150_000, 5_490_000, 2_160_000, 3_130_000, 2_930_000, 2_000_000, 2, 7_420_000, 18_650_000, [], "Cải tạo phòng khách", 90_000_000, 30_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(48_200_000, "gross", 128_500_000, 0.034, "high", False, 9_420_000, 2_910_000, 955_000, 1_705_000, 1_505_000, 1_000_000, 0, 0, 8_420_000, [], "iPad Pro 11 M4", 30_000_000, 10_000_000, 2_000_000, 10, 0.0, True, 20_000_000, []),
        _make_layer1(76_200_000, "net", 193_000_000, 0.037, "high", False, 14_820_000, 4_310_000, 1_505_000, 2_605_000, 2_205_000, 1_500_000, 1, 4_210_000, 14_250_000, [], "Máy ảnh Canon R5", 66_000_000, 18_000_000, 4_000_000, 12, 0.0, True, 44_000_000, []),
        _make_layer1(63_200_000, "gross", 162_500_000, 0.038, "high", False, 12_020_000, 3_510_000, 1_205_000, 2_105_000, 1_805_000, 1_205_000, 0, 0, 11_020_000, [], "Khóa học Product Design", 28_000_000, 8_000_000, 2_000_000, 10, 0.0, False, None, []),
        _make_layer1(91_200_000, "net", 238_500_000, 0.036, "high", False, 17_220_000, 5_010_000, 1_805_000, 2_905_000, 2_505_000, 1_805_000, 2, 7_010_000, 17_220_000, [], "Tủ lạnh 4 cửa & Máy giặt", 56_000_000, 16_000_000, 3_330_000, 12, 0.0, True, 36_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(28_100_000, "net", 24_100_000, 0.038, "medium", False, 5_010_000, 1_705_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp đồng hồ", "required_monthly": 2_005_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy điện Evo", 24_000_000, 4_000_000, 2_000_000, 10, 0.0, True, 16_000_000, [{"name": "Du lịch Đà Lạt", "month": 2, "amount": 7_520_000}]),
        _make_layer1(36_600_000, "gross", 33_020_000, 0.04, "medium", True, 6_805_000, 2_202_000, 700_000, 3_005_000, 1_600_000, 1_000_000, 0, 0, 3_202_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_505_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop Asus Vivobook", 34_000_000, 4_000_000, 5_000_000, 6, 0.0, True, 24_000_000, []),
        _make_layer1(25_100_000, "net", 21_050_000, 0.035, "high", False, 4_605_000, 1_505_000, 500_000, 2_805_000, 1_300_000, 800_000, 0, 0, 2_205_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_205_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Màn hình LG DualUp", 20_000_000, 5_000_000, 2_500_000, 6, 0.0, True, 14_000_000, [{"name": "Khám sức khỏe", "month": 3, "amount": 5_220_000}]),
        _make_layer1(42_600_000, "gross", 37_020_000, 0.038, "medium", False, 7_710_000, 2_505_000, None, 3_205_000, None, None, 1, 3_505_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_205_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy sấy LG", 22_000_000, 4_000_000, 3_000_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 7_820_000}]),
        _make_layer1(23_050_000, "net", 23_550_000, 0.036, "high", False, 4_105_000, 1_305_000, 400_000, 2_402_000, 1_000_000, 700_000, 0, 0, 2_105_000, [], "Khóa học tiếng Hàn", 20_000_000, 4_000_000, 2_000_000, 8, 0.0, True, 14_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 6_020_000}]),
        _make_layer1(46_600_000, "net", 40_020_000, 0.041, "medium", True, 8_805_000, 3_102_000, 900_000, 4_102_000, 2_100_000, 1_500_000, 1, 4_002_000, 4_202_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_602_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy Honda Air Blade", 54_000_000, 14_000_000, 4_000_000, 10, 0.0, True, 35_000_000, []),
        _make_layer1(32_050_000, "gross", 28_020_000, 0.038, "high", False, 5_902_000, 1_900_000, 600_000, 2_902_000, 1_400_000, 900_000, 0, 0, 2_602_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_702_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Máy ép chậm Kuvings", 15_000_000, 3_000_000, 2_000_000, 6, 0.0, True, 10_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 5_120_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(15_050_000, "net", 7_210_000, 0.042, "high", False, 6_305_000, 2_405_000, 400_000, 2_805_000, 1_200_000, 800_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_105_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro", 30_000_000, 6_000_000, 4_000_000, 6, 0.0, True, 20_000_000, [{"name": "Sửa xe", "month": 2, "amount": 3_405_000}]),
        _make_layer1(18_050_000, "net", 8_810_000, 0.038, "high", False, 7_405_000, 2_905_000, 500_000, 3_205_000, 1_400_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_505_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop Gigabyte", 40_000_000, 10_000_000, 5_000_000, 6, 0.0, True, 25_000_000, [{"name": "Du lịch", "month": 3, "amount": 4_605_000}]),
        _make_layer1(26_050_000, "gross", 9_810_000, 0.044, "high", False, 10_605_000, 4_005_000, 800_000, 4_205_000, 1_800_000, 1_200_000, 1, 3_205_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_705_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy Vespa Primavera", 78_000_000, 18_000_000, 6_000_000, 10, 0.0, True, 45_000_000, [{"name": "Bảo hiểm", "month": 2, "amount": 6_605_000}]),
        _make_layer1(21_050_000, "net", 7_810_000, 0.038, "medium", False, 8_405_000, 3_305_000, 600_000, 3_605_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 5_905_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy quay Canon C70", 48_000_000, 8_000_000, 4_000_000, 10, 0.0, False, None, []),
        _make_layer1(12_550_000, "net", 5_605_000, 0.04, "high", False, 5_505_000, 2_105_000, 350_000, 2_405_000, 950_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 1_955_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Sirius", 24_000_000, 4_000_000, 2_500_000, 8, 0.0, True, 16_000_000, [{"name": "Về quê", "month": 1, "amount": 3_305_000}]),
        _make_layer1(33_550_000, "net", 11_210_000, 0.045, "high", False, 13_405_000, 5_005_000, 1_000_000, 5_205_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 6_905_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo phòng khách", 60_000_000, 10_000_000, 5_000_000, 10, 0.0, True, 34_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 6_105_000}]),
    ]


def build_batch18_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 18: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(51_500_000, "net", 143_000_000, 0.032, "high", False, 10_050_000, 3_020_000, 1_010_000, 1_910_000, 1_710_000, 1_110_000, 0, 0, 9_450_000, [], "Laptop Dell XPS 13", 38_000_000, 14_000_000, 2_000_000, 12, 0.0, True, 26_000_000, []),
        _make_layer1(79_500_000, "gross", 199_000_000, 0.035, "high", False, 15_250_000, 4_560_000, 1_590_000, 2_660_000, 2_390_000, 1_630_000, 1, 4_210_000, 13_650_000, [], "Xe máy Honda SH 125i", 78_000_000, 30_000_000, 4_000_000, 12, 0.0, True, 52_000_000, []),
        _make_layer1(97_200_000, "net", 273_500_000, 0.036, "high", False, 19_050_000, 5_470_000, 2_140_000, 3_110_000, 2_910_000, 2_000_000, 2, 7_390_000, 18_550_000, [], "Cải tạo phòng khách", 86_000_000, 26_000_000, 5_000_000, 12, 0.0, False, None, []),
        _make_layer1(43_800_000, "gross", 117_000_000, 0.034, "high", False, 8_550_000, 2_590_000, 885_000, 1_585_000, 1_405_000, 985_000, 0, 0, 7_750_000, [], "Samsung Galaxy S25 Ultra", 32_000_000, 12_000_000, 2_000_000, 10, 0.0, True, 22_000_000, []),
        _make_layer1(69_500_000, "net", 175_000_000, 0.037, "high", False, 13_550_000, 4_060_000, 1_405_000, 2_410_000, 2_090_000, 1_485_000, 1, 4_010_000, 13_050_000, [], "Máy ảnh Fujifilm X-T5", 46_000_000, 10_000_000, 3_000_000, 12, 0.0, True, 32_000_000, []),
        _make_layer1(60_800_000, "gross", 155_000_000, 0.038, "high", False, 11_550_000, 3_390_000, 1_155_000, 2_090_000, 1_790_000, 1_205_000, 0, 0, 10_550_000, [], "Khóa học MBA Online", 44_000_000, 20_000_000, 2_000_000, 12, 0.0, False, None, []),
        _make_layer1(86_800_000, "net", 227_000_000, 0.036, "high", False, 16_650_000, 4_890_000, 1_805_000, 2_830_000, 2_490_000, 1_805_000, 2, 6_720_000, 16_650_000, [], "Bộ thiết bị nhà thông minh", 48_000_000, 8_000_000, 3_330_000, 12, 0.0, True, 32_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(27_900_000, "net", 23_900_000, 0.038, "medium", False, 5_030_000, 1_665_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp đồng hồ", "required_monthly": 2_015_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Yamaha Latte", 39_000_000, 9_000_000, 3_000_000, 10, 0.0, True, 26_000_000, [{"name": "Du lịch Phú Quốc", "month": 2, "amount": 7_410_000}]),
        _make_layer1(36_300_000, "gross", 32_700_000, 0.04, "medium", True, 6_790_000, 2_195_000, 700_000, 2_990_000, 1_600_000, 1_000_000, 0, 0, 3_160_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_490_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop MacBook Air M2", 32_000_000, 2_000_000, 5_000_000, 6, 0.0, True, 22_000_000, []),
        _make_layer1(24_900_000, "net", 20_900_000, 0.035, "high", False, 4_590_000, 1_515_000, 500_000, 2_770_000, 1_300_000, 800_000, 0, 0, 2_210_000, [{"required_name": "Trả góp nội thất", "required_monthly": 2_170_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Màn hình LG UltraWide", 19_000_000, 4_000_000, 2_500_000, 6, 0.0, True, 13_000_000, [{"name": "Khám sức khỏe", "month": 3, "amount": 5_210_000}]),
        _make_layer1(41_900_000, "gross", 36_500_000, 0.038, "medium", False, 7_690_000, 2_505_000, None, 3_210_000, None, None, 1, 3_460_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_230_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy giặt Samsung 11kg", 18_000_000, 3_000_000, 2_500_000, 6, 0.0, False, None, [{"name": "Đóng học phí", "month": 4, "amount": 7_810_000}]),
        _make_layer1(22_900_000, "net", 23_450_000, 0.036, "high", False, 4_130_000, 1_315_000, 400_000, 2_395_000, 1_000_000, 700_000, 0, 0, 2_130_000, [], "Khóa học Python & SQL", 19_000_000, 3_000_000, 2_000_000, 8, 0.0, True, 13_000_000, [{"name": "Đám cưới bạn", "month": 1, "amount": 6_010_000}]),
        _make_layer1(46_300_000, "net", 39_700_000, 0.041, "medium", True, 8_760_000, 3_085_000, 900_000, 4_085_000, 2_100_000, 1_500_000, 1, 4_005_000, 4_185_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_585_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy điện Klara S2", 38_000_000, 8_000_000, 3_000_000, 10, 0.0, True, 26_000_000, []),
        _make_layer1(31_900_000, "gross", 27_900_000, 0.038, "high", False, 5_890_000, 1_895_000, 600_000, 2_885_000, 1_400_000, 900_000, 0, 0, 2_585_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_685_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Máy lọc nước Karofi", 15_000_000, 3_000_000, 2_000_000, 6, 0.0, True, 10_000_000, [{"name": "Về quê lễ", "month": 2, "amount": 5_110_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(14_900_000, "net", 7_180_000, 0.042, "high", False, 6_290_000, 2_390_000, 400_000, 2_790_000, 1_200_000, 800_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_090_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro Max", 34_000_000, 4_000_000, 5_000_000, 6, 0.0, True, 22_000_000, [{"name": "Sửa xe", "month": 2, "amount": 3_390_000}]),
        _make_layer1(17_900_000, "net", 8_780_000, 0.038, "high", False, 7_390_000, 2_890_000, 500_000, 3_190_000, 1_400_000, 900_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_490_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop ROG Strix", 40_000_000, 10_000_000, 5_000_000, 6, 0.0, True, 25_000_000, [{"name": "Du lịch", "month": 3, "amount": 4_610_000}]),
        _make_layer1(25_900_000, "gross", 9_780_000, 0.044, "high", False, 10_590_000, 3_990_000, 800_000, 4_190_000, 1_800_000, 1_200_000, 1, 3_190_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_690_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy Honda Winner X", 50_000_000, 10_000_000, 4_000_000, 10, 0.0, True, 34_000_000, [{"name": "Bảo hiểm", "month": 2, "amount": 6_590_000}]),
        _make_layer1(20_900_000, "net", 7_780_000, 0.038, "medium", False, 8_390_000, 3_290_000, 600_000, 3_590_000, 1_500_000, 1_000_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 5_890_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy quay Sony FX30", 46_000_000, 6_000_000, 4_000_000, 10, 0.0, False, None, []),
        _make_layer1(12_400_000, "net", 5_580_000, 0.04, "high", False, 5_490_000, 2_090_000, 350_000, 2_390_000, 950_000, 600_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 1_930_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Wave Blade", 22_000_000, 2_000_000, 2_500_000, 8, 0.0, True, 16_000_000, [{"name": "Về quê", "month": 1, "amount": 3_290_000}]),
        _make_layer1(33_300_000, "net", 11_150_000, 0.045, "high", False, 13_360_000, 4_990_000, 1_000_000, 5_190_000, 2_200_000, 1_500_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 6_890_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo phòng ngủ", 58_000_000, 8_000_000, 5_000_000, 10, 0.0, True, 34_000_000, [{"name": "Khám bệnh", "month": 4, "amount": 6_090_000}]),
    ]


def build_batch19_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 19: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(53_200_000, "net", 148_000_000, 0.032, "high", False, 10_350_000, 3_110_000, 1_050_000, 1_960_000, 1_760_000, 1_140_000, 0, 0, 9_850_000, [], "iPad Pro M4 & Apple Pencil", 36_000_000, 12_000_000, 2_000_000, 12, 0.0, True, 24_000_000, []),
        _make_layer1(82_000_000, "gross", 206_000_000, 0.035, "high", False, 15_750_000, 4_680_000, 1_640_000, 2_740_000, 2_450_000, 1_680_000, 1, 4_350_000, 14_150_000, [], "Xe máy Vespa Sprint", 84_000_000, 32_000_000, 4_500_000, 12, 0.0, True, 56_000_000, []),
        _make_layer1(99_500_000, "net", 281_000_000, 0.036, "high", False, 19_450_000, 5_590_000, 2_190_000, 3_190_000, 2_980_000, 2_060_000, 2, 7_550_000, 19_050_000, [], "Nâng cấp nội thất bếp", 92_000_000, 28_000_000, 5_500_000, 12, 0.0, False, None, []),
        _make_layer1(45_200_000, "gross", 121_000_000, 0.034, "high", False, 8_820_000, 2_670_000, 910_000, 1_630_000, 1_450_000, 1_010_000, 0, 0, 8_050_000, [], "Đồng hồ Garmin Fenix 8", 28_000_000, 10_000_000, 2_000_000, 10, 0.0, True, 19_000_000, []),
        _make_layer1(71_800_000, "net", 181_000_000, 0.037, "high", False, 13_950_000, 4_180_000, 1_450_000, 2_490_000, 2_160_000, 1_530_000, 1, 4_150_000, 13_450_000, [], "Dàn âm thanh hi-fi", 48_000_000, 12_000_000, 3_000_000, 12, 0.0, True, 34_000_000, []),
        _make_layer1(62_400_000, "gross", 160_000_000, 0.038, "high", False, 11_850_000, 3_480_000, 1_190_000, 2_150_000, 1_840_000, 1_240_000, 0, 0, 10_850_000, [], "Chứng chỉ CFA Level 2", 42_000_000, 18_000_000, 2_000_000, 12, 0.0, False, None, []),
        _make_layer1(89_200_000, "net", 234_000_000, 0.036, "high", False, 17_150_000, 5_020_000, 1_860_000, 2_910_000, 2_560_000, 1_860_000, 2, 6_890_000, 17_150_000, [], "Du lịch Nhật Bản gia đình", 54_000_000, 14_000_000, 3_500_000, 12, 0.0, True, 36_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(28_600_000, "net", 24_600_000, 0.038, "medium", False, 5_180_000, 1_710_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp máy tính bảng", "required_monthly": 2_080_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Honda Vision", 37_000_000, 8_000_000, 3_000_000, 10, 0.0, True, 25_000_000, [{"name": "Du lịch Đà Lạt", "month": 2, "amount": 7_150_000}]),
        _make_layer1(37_100_000, "gross", 33_400_000, 0.04, "medium", True, 6_940_000, 2_240_000, 720_000, 3_060_000, 1_640_000, 1_030_000, 0, 0, 3_240_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_560_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop ThinkPad X1", 34_000_000, 4_000_000, 5_000_000, 6, 0.0, True, 24_000_000, []),
        _make_layer1(25_600_000, "net", 21_500_000, 0.035, "high", False, 4_710_000, 1_550_000, 510_000, 2_840_000, 1_340_000, 820_000, 0, 0, 2_280_000, [{"required_name": "Trả góp điều hòa", "required_monthly": 2_210_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Ghế công thái học", 18_000_000, 3_000_000, 2_500_000, 6, 0.0, True, 12_000_000, [{"name": "Khám nha khoa", "month": 3, "amount": 5_350_000}]),
        _make_layer1(42_800_000, "gross", 37_200_000, 0.038, "medium", False, 7_850_000, 2_560_000, None, 3_280_000, None, None, 1, 3_540_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_310_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Tủ lạnh LG Inverter", 20_000_000, 4_000_000, 2_600_000, 6, 0.0, False, None, [{"name": "Đóng học phí anh văn", "month": 4, "amount": 7_950_000}]),
        _make_layer1(23_500_000, "net", 24_100_000, 0.036, "high", False, 4_240_000, 1_350_000, 410_000, 2_450_000, 1_030_000, 720_000, 0, 0, 2_190_000, [], "Khóa học Data Engineering", 21_000_000, 4_000_000, 2_200_000, 8, 0.0, True, 14_000_000, [{"name": "Tiệc gia đình", "month": 1, "amount": 6_150_000}]),
        _make_layer1(47_200_000, "net", 40_500_000, 0.041, "medium", True, 8_920_000, 3_150_000, 920_000, 4_160_000, 2_150_000, 1_530_000, 1, 4_090_000, 4_260_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_670_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy điện Feliz S", 36_000_000, 6_000_000, 3_000_000, 10, 0.0, True, 24_000_000, []),
        _make_layer1(32_600_000, "gross", 28_600_000, 0.038, "high", False, 6_020_000, 1_940_000, 620_000, 2_950_000, 1_440_000, 930_000, 0, 0, 2_650_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_750_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Máy rửa bát Bosch", 19_000_000, 4_000_000, 2_500_000, 6, 0.0, True, 13_000_000, [{"name": "Về quê giỗ tổ", "month": 2, "amount": 5_240_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(15_400_000, "net", 7_450_000, 0.042, "high", False, 6_480_000, 2_460_000, 410_000, 2_860_000, 1_240_000, 820_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_180_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "Samsung Galaxy Z Fold6", 38_000_000, 5_000_000, 5_500_000, 6, 0.0, True, 25_000_000, [{"name": "Sửa laptop", "month": 2, "amount": 3_520_000}]),
        _make_layer1(18_400_000, "net", 9_100_000, 0.038, "high", False, 7_580_000, 2_960_000, 520_000, 3_280_000, 1_440_000, 930_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_580_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop MacBook Pro 14", 44_000_000, 10_000_000, 5_500_000, 6, 0.0, True, 28_000_000, [{"name": "Du lịch Thái Lan", "month": 3, "amount": 4_850_000}]),
        _make_layer1(26_600_000, "gross", 10_150_000, 0.044, "high", False, 10_850_000, 4_090_000, 820_000, 4_290_000, 1_850_000, 1_230_000, 1, 3_280_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_820_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy Yamaha Exciter", 52_000_000, 10_000_000, 4_200_000, 10, 0.0, True, 35_000_000, [{"name": "Bảo hiểm xe", "month": 2, "amount": 6_750_000}]),
        _make_layer1(21_500_000, "net", 8_100_000, 0.038, "medium", False, 8_620_000, 3_380_000, 620_000, 3_680_000, 1_540_000, 1_030_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 6_050_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Ống kính Sony GM 24-70", 48_000_000, 8_000_000, 4_000_000, 10, 0.0, False, None, []),
        _make_layer1(12_900_000, "net", 5_850_000, 0.04, "high", False, 5_680_000, 2_160_000, 360_000, 2_460_000, 980_000, 620_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 2_010_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Sirius FI", 24_000_000, 3_000_000, 2_600_000, 8, 0.0, True, 17_000_000, [{"name": "Về quê lễ", "month": 1, "amount": 3_420_000}]),
        _make_layer1(34_100_000, "net", 11_550_000, 0.045, "high", False, 13_680_000, 5_110_000, 1_030_000, 5_310_000, 2_260_000, 1_540_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 7_050_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Sửa chữa ban công", 60_000_000, 10_000_000, 5_000_000, 10, 0.0, True, 36_000_000, [{"name": "Khám tổng quát", "month": 4, "amount": 6_250_000}]),
    ]


def build_batch20_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse scenarios (Batch 20: Safe, Watch, High Risk)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(55_000_000, "net", 154_000_000, 0.032, "high", False, 10_700_000, 3_210_000, 1_080_000, 2_030_000, 1_820_000, 1_180_000, 0, 0, 10_200_000, [], "Máy pha cà phê Breville", 35_000_000, 15_000_000, 2_000_000, 10, 0.0, True, 25_000_000, []),
        _make_layer1(84_500_000, "gross", 214_000_000, 0.035, "high", False, 16_250_000, 4_820_000, 1_690_000, 2_820_000, 2_520_000, 1_730_000, 1, 4_480_000, 14_650_000, [], "Xe máy Honda SH Mode", 76_000_000, 26_000_000, 4_000_000, 12, 0.0, True, 50_000_000, []),
        _make_layer1(103_000_000, "net", 292_000_000, 0.036, "high", False, 20_100_000, 5_780_000, 2_260_000, 3_290_000, 3_080_000, 2_130_000, 2, 7_820_000, 19_700_000, [], "Lắp điện mặt trời mái nhà", 96_000_000, 30_000_000, 5_500_000, 12, 0.0, False, None, []),
        _make_layer1(46_800_000, "gross", 125_500_000, 0.034, "high", False, 9_120_000, 2_760_000, 940_000, 1_680_000, 1_500_000, 1_040_000, 0, 0, 8_350_000, [], "Bàn nâng hạ & Setup góc làm việc", 26_000_000, 8_000_000, 1_800_000, 10, 0.0, True, 18_000_000, []),
        _make_layer1(74_200_000, "net", 188_000_000, 0.037, "high", False, 14_400_000, 4_310_000, 1_490_000, 2_570_000, 2_230_000, 1_580_000, 1, 4_290_000, 13_900_000, [], "Flycam DJI Mavic 3 Classic", 45_000_000, 15_000_000, 2_500_000, 12, 0.0, True, 32_000_000, []),
        _make_layer1(64_200_000, "gross", 165_000_000, 0.038, "high", False, 12_200_000, 3_580_000, 1_220_000, 2_210_000, 1_890_000, 1_280_000, 0, 0, 11_150_000, [], "Khóa học Quản trị dự án PMP", 38_000_000, 14_000_000, 2_000_000, 12, 0.0, False, None, []),
        _make_layer1(91_800_000, "net", 242_000_000, 0.036, "high", False, 17_650_000, 5_160_000, 1_910_000, 2_990_000, 2_630_000, 1_910_000, 2, 7_090_000, 17_650_000, [], "Du lịch Hàn Quốc mùa thu", 58_000_000, 16_000_000, 3_500_000, 12, 0.0, True, 38_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(29_400_000, "net", 25_300_000, 0.038, "medium", False, 5_320_000, 1_760_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp tai nghe", "required_monthly": 2_140_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Yamaha Janus", 35_000_000, 7_000_000, 2_800_000, 10, 0.0, True, 24_000_000, [{"name": "Du lịch Nha Trang", "month": 2, "amount": 7_350_000}]),
        _make_layer1(38_000_000, "gross", 34_200_000, 0.04, "medium", True, 7_110_000, 2_290_000, 740_000, 3_130_000, 1_680_000, 1_060_000, 0, 0, 3_320_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_640_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop Asus Zenbook 14", 31_000_000, 5_000_000, 4_500_000, 6, 0.0, True, 22_000_000, []),
        _make_layer1(26_300_000, "net", 22_100_000, 0.035, "high", False, 4_830_000, 1_590_000, 520_000, 2_910_000, 1_380_000, 840_000, 0, 0, 2_340_000, [{"required_name": "Trả góp tủ quần áo", "required_monthly": 2_270_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Máy chạy bộ tại nhà", 17_000_000, 3_000_000, 2_300_000, 6, 0.0, True, 12_000_000, [{"name": "Khám mắt & cắt kính", "month": 3, "amount": 5_480_000}]),
        _make_layer1(43_700_000, "gross", 38_000_000, 0.038, "medium", False, 8_020_000, 2_610_000, None, 3_350_000, None, None, 1, 3_620_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_380_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy sấy bơm nhiệt LG", 22_000_000, 4_000_000, 3_000_000, 6, 0.0, False, None, [{"name": "Đóng học phí cho con", "month": 4, "amount": 8_150_000}]),
        _make_layer1(24_100_000, "net", 24_800_000, 0.036, "high", False, 4_350_000, 1_380_000, 420_000, 2_510_000, 1_060_000, 740_000, 0, 0, 2_250_000, [], "Khóa học UI/UX Design", 20_000_000, 4_000_000, 2_000_000, 8, 0.0, True, 14_000_000, [{"name": "Mừng tân gia", "month": 1, "amount": 6_280_000}]),
        _make_layer1(48_100_000, "net", 41_300_000, 0.041, "medium", True, 9_090_000, 3_210_000, 940_000, 4_240_000, 2_190_000, 1_560_000, 1, 4_170_000, 4_340_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_750_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy điện Evo200", 34_000_000, 6_000_000, 2_800_000, 10, 0.0, True, 23_000_000, []),
        _make_layer1(33_400_000, "gross", 29_300_000, 0.038, "high", False, 6_160_000, 1_990_000, 640_000, 3_020_000, 1_480_000, 950_000, 0, 0, 2_720_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_820_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Robot hút bụi Roborock", 21_000_000, 5_000_000, 2_600_000, 6, 0.0, True, 14_000_000, [{"name": "Về quê thăm gia đình", "month": 2, "amount": 5_380_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(15_900_000, "net", 7_750_000, 0.042, "high", False, 6_680_000, 2_540_000, 420_000, 2_940_000, 1_280_000, 840_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_280_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro", 32_000_000, 4_000_000, 4_600_000, 6, 0.0, True, 21_000_000, [{"name": "Sửa điện thoại", "month": 2, "amount": 3_640_000}]),
        _make_layer1(18_900_000, "net", 9_420_000, 0.038, "high", False, 7_780_000, 3_040_000, 540_000, 3_360_000, 1_480_000, 960_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_680_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "PC Gaming RTX 4070", 42_000_000, 8_000_000, 5_600_000, 6, 0.0, True, 27_000_000, [{"name": "Du lịch Singapore", "month": 3, "amount": 5_020_000}]),
        _make_layer1(27_300_000, "gross", 10_520_000, 0.044, "high", False, 11_120_000, 4_190_000, 840_000, 4_390_000, 1_900_000, 1_260_000, 1, 3_360_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 4_940_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy Honda Vario 160", 56_000_000, 12_000_000, 4_400_000, 10, 0.0, True, 38_000_000, [{"name": "Bảo hiểm nhân thọ", "month": 2, "amount": 6_920_000}]),
        _make_layer1(22_100_000, "net", 8_420_000, 0.038, "medium", False, 8_850_000, 3_470_000, 640_000, 3_780_000, 1_580_000, 1_060_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 6_210_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy ảnh Canon EOS R6 II", 52_000_000, 10_000_000, 4_200_000, 10, 0.0, False, None, []),
        _make_layer1(13_400_000, "net", 6_120_000, 0.04, "high", False, 5_870_000, 2_230_000, 370_000, 2_540_000, 1_010_000, 640_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 2_090_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Future 125", 32_000_000, 5_000_000, 3_300_000, 8, 0.0, True, 22_000_000, [{"name": "Về quê đám cưới", "month": 1, "amount": 3_560_000}]),
        _make_layer1(34_900_000, "net", 11_950_000, 0.045, "high", False, 14_020_000, 5_240_000, 1_060_000, 5_440_000, 2_320_000, 1_580_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 7_220_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo phòng làm việc", 62_000_000, 12_000_000, 5_000_000, 10, 0.0, True, 38_000_000, [{"name": "Khám sức khỏe gia đình", "month": 4, "amount": 6_420_000}]),
    ]


def build_eval_batch1_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 diverse held-out evaluation scenarios for guide_eval.jsonl."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(58_500_000, "net", 162_000_000, 0.033, "high", False, 11_300_000, 3_420_000, 1_150_000, 2_150_000, 1_920_000, 1_250_000, 0, 0, 10_800_000, [], "Máy ảnh Leica D-Lux 8", 41_000_000, 15_000_000, 2_500_000, 10, 0.0, True, 28_000_000, []),
        _make_layer1(88_000_000, "gross", 225_000_000, 0.035, "high", False, 16_900_000, 5_010_000, 1_760_000, 2_940_000, 2_620_000, 1_800_000, 1, 4_650_000, 15_200_000, [], "Xe máy điện VinFast Theon S", 72_000_000, 24_000_000, 4_000_000, 12, 0.0, True, 48_000_000, []),
        _make_layer1(108_000_000, "net", 308_000_000, 0.036, "high", False, 21_100_000, 6_050_000, 2_380_000, 3_450_000, 3_220_000, 2_240_000, 2, 8_150_000, 20_600_000, [], "Hoàn thiện sân vườn", 98_000_000, 32_000_000, 5_500_000, 12, 0.0, False, None, []),
        _make_layer1(49_200_000, "gross", 132_000_000, 0.034, "high", False, 9_580_000, 2_890_000, 990_000, 1_770_000, 1_570_000, 1_090_000, 0, 0, 8_750_000, [], "Màn hình Apple Studio Display", 40_000_000, 14_000_000, 2_200_000, 12, 0.0, True, 27_000_000, []),
        _make_layer1(77_500_000, "net", 196_000_000, 0.037, "high", False, 15_050_000, 4_490_000, 1_560_000, 2_680_000, 2_330_000, 1_650_000, 1, 4_460_000, 14_500_000, [], "Bộ gậy golf Titleist", 52_000_000, 16_000_000, 3_000_000, 12, 0.0, True, 36_000_000, []),
        _make_layer1(66_500_000, "gross", 172_000_000, 0.038, "high", False, 12_650_000, 3_710_000, 1_270_000, 2_290_000, 1_960_000, 1_330_000, 0, 0, 11_550_000, [], "Khóa học AI & MLOps", 34_000_000, 12_000_000, 2_000_000, 11, 0.0, False, None, []),
        _make_layer1(95_000_000, "net", 252_000_000, 0.036, "high", False, 18_250_000, 5_340_000, 1_980_000, 3_090_000, 2_720_000, 1_980_000, 2, 7_320_000, 18_250_000, [], "Du lịch châu Âu 12 ngày", 85_000_000, 25_000_000, 5_000_000, 12, 0.0, True, 56_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(30_400_000, "net", 26_200_000, 0.038, "medium", False, 5_510_000, 1_820_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp đồng hồ thông minh", "required_monthly": 2_210_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Honda Lead", 42_000_000, 10_000_000, 3_200_000, 10, 0.0, True, 28_000_000, [{"name": "Du lịch Hội An", "month": 2, "amount": 7_600_000}]),
        _make_layer1(39_200_000, "gross", 35_300_000, 0.04, "medium", True, 7_340_000, 2_360_000, 760_000, 3_230_000, 1_730_000, 1_090_000, 0, 0, 3_430_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_750_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop Dell Precision", 36_000_000, 6_000_000, 5_000_000, 6, 0.0, True, 24_000_000, []),
        _make_layer1(27_100_000, "net", 22_900_000, 0.035, "high", False, 4_980_000, 1_640_000, 540_000, 2_990_000, 1_420_000, 870_000, 0, 0, 2_410_000, [{"required_name": "Trả góp máy lọc không khí", "required_monthly": 2_340_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Đàn piano điện Roland", 24_000_000, 4_000_000, 2_500_000, 8, 0.0, True, 16_000_000, [{"name": "Khám sức khỏe định kỳ", "month": 3, "amount": 5_650_000}]),
        _make_layer1(44_900_000, "gross", 39_100_000, 0.038, "medium", False, 8_240_000, 2_680_000, None, 3_440_000, None, None, 1, 3_720_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_470_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Bếp từ đôi Bosch", 23_000_000, 5_000_000, 3_000_000, 6, 0.0, False, None, [{"name": "Đóng học phí IELTS", "month": 4, "amount": 8_350_000}]),
        _make_layer1(24_800_000, "net", 25_500_000, 0.036, "high", False, 4_480_000, 1_420_000, 430_000, 2_580_000, 1_090_000, 760_000, 0, 0, 2_320_000, [], "Khóa học AWS Solutions Architect", 19_000_000, 3_000_000, 2_000_000, 8, 0.0, True, 13_000_000, [{"name": "Mừng cưới đồng nghiệp", "month": 1, "amount": 6_420_000}]),
        _make_layer1(49_300_000, "net", 42_400_000, 0.041, "medium", True, 9_310_000, 3_290_000, 960_000, 4_340_000, 2_250_000, 1_600_000, 1, 4_270_000, 4_450_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_870_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy Yamaha Grande", 46_000_000, 10_000_000, 3_600_000, 10, 0.0, True, 30_000_000, []),
        _make_layer1(34_300_000, "gross", 30_100_000, 0.038, "high", False, 6_320_000, 2_040_000, 660_000, 3_100_000, 1_520_000, 980_000, 0, 0, 2_790_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_900_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Máy ép chậm Kuvings", 14_000_000, 2_000_000, 2_000_000, 6, 0.0, True, 9_000_000, [{"name": "Về quê dịp lễ", "month": 2, "amount": 5_520_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(16_400_000, "net", 8_050_000, 0.042, "high", False, 6_890_000, 2_620_000, 430_000, 3_030_000, 1_320_000, 870_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_380_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Plus", 29_000_000, 3_000_000, 4_300_000, 6, 0.0, True, 19_000_000, [{"name": "Sửa xe máy", "month": 2, "amount": 3_780_000}]),
        _make_layer1(19_500_000, "net", 9_750_000, 0.038, "high", False, 8_020_000, 3_140_000, 560_000, 3_460_000, 1_530_000, 990_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_790_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop MSI Stealth", 45_000_000, 9_000_000, 6_000_000, 6, 0.0, True, 29_000_000, [{"name": "Du lịch Malaysia", "month": 3, "amount": 5_200_000}]),
        _make_layer1(28_100_000, "gross", 10_900_000, 0.044, "high", False, 11_450_000, 4_310_000, 860_000, 4_520_000, 1_960_000, 1_300_000, 1, 3_460_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 5_080_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy Honda Air Blade 160", 58_000_000, 12_000_000, 4_600_000, 10, 0.0, True, 39_000_000, [{"name": "Bảo hiểm sức khỏe", "month": 2, "amount": 7_100_000}]),
        _make_layer1(22_800_000, "net", 8_750_000, 0.038, "medium", False, 9_120_000, 3_580_000, 660_000, 3_900_000, 1_630_000, 1_090_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 6_400_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy quay DJI Osmo Pocket 3 Combo", 25_000_000, 5_000_000, 2_500_000, 8, 0.0, False, None, []),
        _make_layer1(13_900_000, "net", 6_380_000, 0.04, "high", False, 6_080_000, 2_310_000, 380_000, 2_630_000, 1_050_000, 660_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 2_170_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Wave Alpha", 21_000_000, 3_000_000, 2_250_000, 8, 0.0, True, 15_000_000, [{"name": "Về quê ăn giỗ", "month": 1, "amount": 3_680_000}]),
        _make_layer1(35_800_000, "net", 12_350_000, 0.045, "high", False, 14_380_000, 5_380_000, 1_090_000, 5_580_000, 2_380_000, 1_620_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 7_400_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Sửa chữa hệ thống điện nước", 64_000_000, 14_000_000, 5_000_000, 10, 0.0, True, 40_000_000, [{"name": "Khám chuyên khoa", "month": 4, "amount": 6_600_000}]),
    ]


def build_eval_batch2_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse held-out evaluation scenarios for guide_eval.jsonl (Batch 2)."""
    return [
        # --- SAFE (7 scenarios, food <= 12% total expense) ---
        _make_layer1(60_000_000, "net", 210_000_000, 0.034, "high", False, 15_000_000, 3_200_000, 1_400_000, 2_500_000, 2_100_000, 1_500_000, 0, 0, 12_000_000, [], "Laptop MacBook Pro 16", 65_000_000, 20_000_000, 4_000_000, 12, 0.0, True, 45_000_000, []),
        _make_layer1(85_000_000, "gross", 260_000_000, 0.036, "high", False, 18_500_000, 4_100_000, 1_900_000, 3_100_000, 2_700_000, 1_900_000, 1, 5_200_000, 16_000_000, [], "Xe máy Honda SH 160i", 98_000_000, 35_000_000, 5_500_000, 12, 0.0, True, 65_000_000, []),
        _make_layer1(112_000_000, "net", 340_000_000, 0.036, "high", False, 24_000_000, 5_200_000, 2_600_000, 3_800_000, 3_400_000, 2_400_000, 2, 8_600_000, 22_000_000, [], "Nội thất phòng khách mới", 110_000_000, 35_000_000, 6_500_000, 12, 0.0, False, None, []),
        _make_layer1(50_000_000, "gross", 165_000_000, 0.034, "high", False, 11_500_000, 2_400_000, 1_100_000, 1_900_000, 1_700_000, 1_200_000, 0, 0, 9_500_000, [], "Máy ảnh Sony A7C II", 52_000_000, 18_000_000, 3_000_000, 12, 0.0, True, 35_000_000, []),
        _make_layer1(78_000_000, "net", 235_000_000, 0.037, "high", False, 17_200_000, 3_800_000, 1_700_000, 2_800_000, 2_500_000, 1_700_000, 1, 4_600_000, 15_500_000, [], "Ghế massage toàn thân", 56_000_000, 18_000_000, 3_500_000, 12, 0.0, True, 38_000_000, []),
        _make_layer1(68_000_000, "gross", 205_000_000, 0.038, "high", False, 14_800_000, 3_100_000, 1_400_000, 2_400_000, 2_100_000, 1_400_000, 0, 0, 12_500_000, [], "Khóa học Thạc sĩ Quản trị", 72_000_000, 24_000_000, 4_000_000, 12, 0.0, False, None, []),
        _make_layer1(96_000_000, "net", 285_000_000, 0.036, "high", False, 21_000_000, 4_500_000, 2_100_000, 3_300_000, 2_900_000, 2_100_000, 2, 7_500_000, 19_500_000, [], "Du lịch Úc gia đình", 90_000_000, 28_000_000, 5_500_000, 12, 0.0, True, 60_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(31_200_000, "net", 27_100_000, 0.038, "medium", False, 5_650_000, 1_870_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp loa soundbar", "required_monthly": 2_280_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Honda Winner", 44_000_000, 10_000_000, 3_400_000, 10, 0.0, True, 30_000_000, [{"name": "Du lịch Huế", "month": 2, "amount": 7_800_000}]),
        _make_layer1(40_100_000, "gross", 36_200_000, 0.04, "medium", True, 7_520_000, 2_420_000, 780_000, 3_310_000, 1_780_000, 1_120_000, 0, 0, 3_520_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_840_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop HP Spectre x360", 35_000_000, 5_000_000, 5_000_000, 6, 0.0, True, 24_000_000, []),
        _make_layer1(27_900_000, "net", 23_600_000, 0.035, "high", False, 5_120_000, 1_690_000, 550_000, 3_070_000, 1_460_000, 890_000, 0, 0, 2_480_000, [{"required_name": "Trả góp máy sấy tóc Dyson", "required_monthly": 2_410_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Bàn phím cơ & màn hình phụ", 16_000_000, 3_000_000, 2_200_000, 6, 0.0, True, 11_000_000, [{"name": "Khám tổng quát", "month": 3, "amount": 5_800_000}]),
        _make_layer1(45_800_000, "gross", 39_900_000, 0.038, "medium", False, 8_410_000, 2_740_000, None, 3_520_000, None, None, 1, 3_800_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_550_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy giặt sấy Electrolux", 25_000_000, 5_000_000, 3_300_000, 6, 0.0, False, None, [{"name": "Đóng học phí cho bé", "month": 4, "amount": 8_550_000}]),
        _make_layer1(25_400_000, "net", 26_100_000, 0.036, "high", False, 4_600_000, 1_460_000, 440_000, 2_650_000, 1_120_000, 780_000, 0, 0, 2_380_000, [], "Khóa học Kubernetes CKA", 18_000_000, 3_000_000, 1_900_000, 8, 0.0, True, 12_000_000, [{"name": "Tiệc thôi nôi cháu", "month": 1, "amount": 6_550_000}]),
        _make_layer1(50_200_000, "net", 43_200_000, 0.041, "medium", True, 9_490_000, 3_360_000, 980_000, 4_420_000, 2_290_000, 1_630_000, 1, 4_350_000, 4_540_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 4_960_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy Vespa Primavera", 78_000_000, 20_000_000, 5_800_000, 10, 0.0, True, 52_000_000, []),
        _make_layer1(35_100_000, "gross", 30_800_000, 0.038, "high", False, 6_470_000, 2_090_000, 680_000, 3_170_000, 1_560_000, 1_000_000, 0, 0, 2_860_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 2_970_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Máy hút ẩm Sharp", 12_000_000, 2_000_000, 1_800_000, 6, 0.0, True, 8_000_000, [{"name": "Về quê lễ 30/4", "month": 2, "amount": 5_650_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(16_900_000, "net", 8_350_000, 0.042, "high", False, 7_100_000, 2_700_000, 440_000, 3_120_000, 1_360_000, 900_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_480_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro Max 512GB", 39_000_000, 5_000_000, 5_700_000, 6, 0.0, True, 26_000_000, [{"name": "Sửa tủ lạnh", "month": 2, "amount": 3_920_000}]),
        _make_layer1(20_100_000, "net", 10_100_000, 0.038, "high", False, 8_260_000, 3_240_000, 580_000, 3_560_000, 1_580_000, 1_020_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 3_900_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop Acer Predator", 46_000_000, 10_000_000, 6_000_000, 6, 0.0, True, 30_000_000, [{"name": "Du lịch Bali", "month": 3, "amount": 5_380_000}]),
        _make_layer1(28_900_000, "gross", 11_250_000, 0.044, "high", False, 11_780_000, 4_430_000, 880_000, 4_650_000, 2_020_000, 1_340_000, 1, 3_560_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 5_220_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy NVX 155", 55_000_000, 11_000_000, 4_400_000, 10, 0.0, True, 37_000_000, [{"name": "Bảo hiểm thân vỏ", "month": 2, "amount": 7_280_000}]),
        _make_layer1(23_500_000, "net", 9_080_000, 0.038, "medium", False, 9_390_000, 3_690_000, 680_000, 4_020_000, 1_680_000, 1_120_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 6_590_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy chiếu 4K BenQ", 32_000_000, 6_000_000, 3_200_000, 8, 0.0, False, None, []),
        _make_layer1(14_400_000, "net", 6_650_000, 0.04, "high", False, 6_290_000, 2_390_000, 390_000, 2_720_000, 1_090_000, 680_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 2_250_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Suzuki Raider", 48_000_000, 8_000_000, 5_000_000, 8, 0.0, True, 32_000_000, [{"name": "Về quê sửa nhà", "month": 1, "amount": 3_800_000}]),
        _make_layer1(36_700_000, "net", 12_750_000, 0.045, "high", False, 14_750_000, 5_520_000, 1_120_000, 5_720_000, 2_440_000, 1_660_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 7_580_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Làm lại mái tôn chống nóng", 66_000_000, 16_000_000, 5_000_000, 10, 0.0, True, 42_000_000, [{"name": "Khám răng implant", "month": 4, "amount": 6_780_000}]),
    ]


def build_eval_batch3_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse held-out evaluation scenarios for guide_eval.jsonl (Batch 3)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(61_500_000, "net", 190_000_000, 0.034, "high", False, 13_500_000, 3_100_000, 1_300_000, 2_300_000, 2_000_000, 1_400_000, 0, 0, 11_500_000, [], "Máy tính bảng iPad Air M3", 28_000_000, 10_000_000, 2_000_000, 10, 0.0, True, 19_000_000, []),
        _make_layer1(89_500_000, "gross", 245_000_000, 0.035, "high", False, 17_800_000, 4_200_000, 1_850_000, 3_050_000, 2_750_000, 1_880_000, 1, 4_800_000, 15_800_000, [], "Xe máy Honda PCX 160", 88_000_000, 30_000_000, 5_000_000, 12, 0.0, True, 58_000_000, []),
        _make_layer1(115_000_000, "net", 325_000_000, 0.036, "high", False, 23_200_000, 5_400_000, 2_550_000, 3_650_000, 3_350_000, 2_350_000, 2, 8_400_000, 21_500_000, [], "Sửa chữa phòng làm việc & thư viện", 95_000_000, 30_000_000, 5_500_000, 12, 0.0, False, None, []),
        _make_layer1(51_800_000, "gross", 150_000_000, 0.034, "high", False, 10_800_000, 2_500_000, 1_050_000, 1_850_000, 1_650_000, 1_150_000, 0, 0, 9_200_000, [], "Máy lọc không khí Dyson", 24_000_000, 8_000_000, 1_800_000, 10, 0.0, True, 16_000_000, []),
        _make_layer1(80_200_000, "net", 220_000_000, 0.037, "high", False, 16_400_000, 3_900_000, 1_650_000, 2_750_000, 2_420_000, 1_680_000, 1, 4_550_000, 15_100_000, [], "Xe đạp thể thao Trek", 48_000_000, 14_000_000, 3_000_000, 12, 0.0, True, 32_000_000, []),
        _make_layer1(69_500_000, "gross", 190_000_000, 0.038, "high", False, 14_200_000, 3_200_000, 1_350_000, 2_350_000, 2_050_000, 1_380_000, 0, 0, 12_100_000, [], "Khóa học Đầu tư tài chính", 36_000_000, 12_000_000, 2_200_000, 12, 0.0, False, None, []),
        _make_layer1(98_500_000, "net", 270_000_000, 0.036, "high", False, 19_800_000, 4_700_000, 2_050_000, 3_200_000, 2_820_000, 2_050_000, 2, 7_450_000, 18_900_000, [], "Du lịch Đài Loan mùa xuân", 52_000_000, 16_000_000, 3_500_000, 12, 0.0, True, 35_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(31_900_000, "net", 27_800_000, 0.038, "medium", False, 5_780_000, 1_910_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp đồng hồ Seiko", "required_monthly": 2_340_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Yamaha Sirius", 28_000_000, 6_000_000, 2_400_000, 10, 0.0, True, 19_000_000, [{"name": "Du lịch Quy Nhơn", "month": 2, "amount": 7_950_000}]),
        _make_layer1(40_900_000, "gross", 37_000_000, 0.04, "medium", True, 7_680_000, 2_470_000, 800_000, 3_380_000, 1_820_000, 1_150_000, 0, 0, 3_600_000, [{"required_name": "Vay tín chấp", "required_monthly": 3_920_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop Lenovo Yoga 9i", 37_000_000, 7_000_000, 5_000_000, 6, 0.0, True, 25_000_000, []),
        _make_layer1(28_600_000, "net", 24_200_000, 0.035, "high", False, 5_250_000, 1_730_000, 570_000, 3_140_000, 1_500_000, 910_000, 0, 0, 2_540_000, [{"required_name": "Trả góp máy chiếu mini", "required_monthly": 2_470_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Bộ loa Marshall Stanmore III", 15_000_000, 3_000_000, 2_000_000, 6, 0.0, True, 10_000_000, [{"name": "Khám tai mũi họng", "month": 3, "amount": 5_950_000}]),
        _make_layer1(46_600_000, "gross", 40_600_000, 0.038, "medium", False, 8_560_000, 2_790_000, None, 3_590_000, None, None, 1, 3_880_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_620_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Tủ đông Panasonic", 17_000_000, 3_000_000, 2_400_000, 6, 0.0, False, None, [{"name": "Đóng học phí cho con", "month": 4, "amount": 8_700_000}]),
        _make_layer1(26_000_000, "net", 26_700_000, 0.036, "high", False, 4_710_000, 1_500_000, 450_000, 2_710_000, 1_150_000, 800_000, 0, 0, 2_440_000, [], "Khóa học Product Management", 22_000_000, 4_000_000, 2_300_000, 8, 0.0, True, 15_000_000, [{"name": "Mừng cưới em họ", "month": 1, "amount": 6_680_000}]),
        _make_layer1(51_000_000, "net", 43_900_000, 0.041, "medium", True, 9_650_000, 3_420_000, 1_000_000, 4_490_000, 2_330_000, 1_660_000, 1, 4_420_000, 4_620_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 5_040_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy Honda Giorno", 62_000_000, 14_000_000, 4_800_000, 10, 0.0, True, 42_000_000, []),
        _make_layer1(35_800_000, "gross", 31_400_000, 0.038, "high", False, 6_600_000, 2_140_000, 700_000, 3_240_000, 1_600_000, 1_020_000, 0, 0, 2_920_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 3_030_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Nồi chiên không dầu Philips", 10_000_000, 2_000_000, 1_500_000, 6, 0.0, True, 7_000_000, [{"name": "Về quê lễ Quốc khánh", "month": 2, "amount": 5_780_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(17_400_000, "net", 8_650_000, 0.042, "high", False, 7_310_000, 2_780_000, 450_000, 3_210_000, 1_400_000, 930_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_580_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 256GB", 28_000_000, 4_000_000, 4_000_000, 6, 0.0, True, 18_000_000, [{"name": "Sửa máy giặt", "month": 2, "amount": 4_050_000}]),
        _make_layer1(20_600_000, "net", 10_400_000, 0.038, "high", False, 8_480_000, 3_330_000, 600_000, 3_650_000, 1_620_000, 1_050_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 4_000_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop Gigabyte Aero", 43_000_000, 8_000_000, 5_800_000, 6, 0.0, True, 28_000_000, [{"name": "Du lịch Campuchia", "month": 3, "amount": 5_520_000}]),
        _make_layer1(29_600_000, "gross", 11_600_000, 0.044, "high", False, 12_080_000, 4_540_000, 900_000, 4_760_000, 2_070_000, 1_380_000, 1, 3_650_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 5_350_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy Suzuki Burgman", 54_000_000, 10_000_000, 4_400_000, 10, 0.0, True, 36_000_000, [{"name": "Bảo hiểm nhân thọ", "month": 2, "amount": 7_450_000}]),
        _make_layer1(24_100_000, "net", 9_380_000, 0.038, "medium", False, 9_640_000, 3_790_000, 700_000, 4_120_000, 1_720_000, 1_150_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 6_760_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Máy ảnh Nikon Z6 III", 65_000_000, 15_000_000, 5_000_000, 10, 0.0, False, None, []),
        _make_layer1(14_900_000, "net", 6_920_000, 0.04, "high", False, 6_500_000, 2_470_000, 400_000, 2_810_000, 1_130_000, 700_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 2_330_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Yamaha Jupiter", 34_000_000, 6_000_000, 3_500_000, 8, 0.0, True, 23_000_000, [{"name": "Về quê đám giỗ", "month": 1, "amount": 3_920_000}]),
        _make_layer1(37_500_000, "net", 13_150_000, 0.045, "high", False, 15_080_000, 5_650_000, 1_150_000, 5_850_000, 2_500_000, 1_700_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 7_750_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Sơn sửa toàn bộ căn hộ", 68_000_000, 18_000_000, 5_000_000, 10, 0.0, True, 44_000_000, [{"name": "Khám tổng quát gia đình", "month": 4, "amount": 6_950_000}]),
    ]


def build_eval_batch4_layer1_inputs() -> list[dict[str, Any]]:
    """Build 20 additional diverse held-out evaluation scenarios for guide_eval.jsonl (Batch 4)."""
    return [
        # --- SAFE (7 scenarios) ---
        _make_layer1(63_000_000, "net", 198_000_000, 0.034, "high", False, 14_000_000, 3_200_000, 1_350_000, 2_380_000, 2_080_000, 1_450_000, 0, 0, 11_900_000, [], "Máy ảnh Fujifilm X100VI", 44_000_000, 14_000_000, 2_500_000, 12, 0.0, True, 30_000_000, []),
        _make_layer1(91_000_000, "gross", 252_000_000, 0.035, "high", False, 18_200_000, 4_300_000, 1_900_000, 3_120_000, 2_820_000, 1_920_000, 1, 4_900_000, 16_200_000, [], "Xe máy Honda ADV 160", 96_000_000, 34_000_000, 5_200_000, 12, 0.0, True, 64_000_000, []),
        _make_layer1(118_000_000, "net", 335_000_000, 0.036, "high", False, 23_800_000, 5_550_000, 2_620_000, 3_750_000, 3_450_000, 2_420_000, 2, 8_650_000, 22_100_000, [], "Nâng cấp hệ thống smart home", 82_000_000, 26_000_000, 4_800_000, 12, 0.0, False, None, []),
        _make_layer1(53_500_000, "gross", 156_000_000, 0.034, "high", False, 11_200_000, 2_580_000, 1_080_000, 1_920_000, 1_710_000, 1_190_000, 0, 0, 9_500_000, [], "Máy pha cà phê tự động DeLonghi", 26_000_000, 8_000_000, 1_800_000, 10, 0.0, True, 18_000_000, []),
        _make_layer1(82_500_000, "net", 228_000_000, 0.037, "high", False, 16_900_000, 4_020_000, 1_700_000, 2_840_000, 2_500_000, 1_730_000, 1, 4_700_000, 15_600_000, [], "Bộ PC Workstation dựng phim", 62_000_000, 20_000_000, 3_500_000, 12, 0.0, True, 42_000_000, []),
        _make_layer1(71_000_000, "gross", 196_000_000, 0.038, "high", False, 14_500_000, 3_280_000, 1_390_000, 2_420_000, 2_110_000, 1_420_000, 0, 0, 12_400_000, [], "Khóa học Executive Leadership", 48_000_000, 16_000_000, 2_800_000, 12, 0.0, False, None, []),
        _make_layer1(101_000_000, "net", 278_000_000, 0.036, "high", False, 20_400_000, 4_850_000, 2_120_000, 3_300_000, 2_900_000, 2_120_000, 2, 7_650_000, 19_400_000, [], "Du lịch New Zealand", 92_000_000, 28_000_000, 5_500_000, 12, 0.0, True, 62_000_000, []),

        # --- WATCH (7 scenarios) ---
        _make_layer1(32_600_000, "net", 28_500_000, 0.038, "medium", False, 5_910_000, 1_960_000, None, None, None, None, 0, 0, None, [{"required_name": "Trả góp máy đọc sách", "required_monthly": 2_400_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.0}], "Xe máy Yamaha Latte", 38_000_000, 8_000_000, 3_000_000, 10, 0.0, True, 25_000_000, [{"name": "Du lịch Phú Quốc", "month": 2, "amount": 8_100_000}]),
        _make_layer1(41_700_000, "gross", 37_800_000, 0.04, "medium", True, 7_840_000, 2_520_000, 820_000, 3_450_000, 1_860_000, 1_180_000, 0, 0, 3_680_000, [{"required_name": "Vay tín chấp", "required_monthly": 4_000_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.012}], "Laptop Asus ROG Zephyrus", 44_000_000, 10_000_000, 5_800_000, 6, 0.0, True, 29_000_000, []),
        _make_layer1(29_300_000, "net", 24_800_000, 0.035, "high", False, 5_380_000, 1_770_000, 590_000, 3_210_000, 1_540_000, 930_000, 0, 0, 2_600_000, [{"required_name": "Trả góp tủ lạnh mini", "required_monthly": 2_530_000, "system_variable_start_month": 1, "required_end_month": 3, "required_monthly_interest_rate": 0.0}], "Máy hút bụi Dyson V12", 18_000_000, 4_000_000, 2_400_000, 6, 0.0, True, 12_000_000, [{"name": "Khám nha khoa định kỳ", "month": 3, "amount": 6_100_000}]),
        _make_layer1(47_400_000, "gross", 41_300_000, 0.038, "medium", False, 8_710_000, 2_840_000, None, 3_660_000, None, None, 1, 3_960_000, None, [{"required_name": "Trả góp xe máy", "required_monthly": 3_690_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.011}], "Máy lọc nước điện giải", 29_000_000, 7_000_000, 3_600_000, 6, 0.0, False, None, [{"name": "Đóng học phí cho bé", "month": 4, "amount": 8_850_000}]),
        _make_layer1(26_600_000, "net", 27_300_000, 0.036, "high", False, 4_820_000, 1_540_000, 460_000, 2_770_000, 1_180_000, 820_000, 0, 0, 2_500_000, [], "Khóa học Machine Learning", 24_000_000, 5_000_000, 2_400_000, 8, 0.0, True, 16_000_000, [{"name": "Mừng cưới bạn thân", "month": 1, "amount": 6_800_000}]),
        _make_layer1(51_800_000, "net", 44_600_000, 0.041, "medium", True, 9_810_000, 3_480_000, 1_020_000, 4_560_000, 2_370_000, 1_690_000, 1, 4_490_000, 4_700_000, [{"required_name": "Thẻ tín dụng", "required_monthly": 5_120_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.015}], "Xe máy điện Vento S", 54_000_000, 12_000_000, 4_200_000, 10, 0.0, True, 36_000_000, []),
        _make_layer1(36_500_000, "gross", 32_000_000, 0.038, "high", False, 6_730_000, 2_190_000, 720_000, 3_310_000, 1_640_000, 1_040_000, 0, 0, 2_980_000, [{"required_name": "Vay tiêu dùng", "required_monthly": 3_090_000, "system_variable_start_month": 1, "required_end_month": 4, "required_monthly_interest_rate": 0.01}], "Máy làm sữa hạt", 8_000_000, 2_000_000, 1_200_000, 6, 0.0, True, 5_000_000, [{"name": "Về quê Tết Dương lịch", "month": 2, "amount": 5_900_000}]),

        # --- HIGH RISK (6 scenarios) ---
        _make_layer1(17_900_000, "net", 8_950_000, 0.042, "high", False, 7_520_000, 2_860_000, 460_000, 3_300_000, 1_440_000, 960_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 3_680_000, "system_variable_start_month": 1, "required_end_month": 6, "required_monthly_interest_rate": 0.015}], "iPhone 16 Pro 256GB", 31_000_000, 4_000_000, 4_500_000, 6, 0.0, True, 20_000_000, [{"name": "Sửa điều hòa", "month": 2, "amount": 4_180_000}]),
        _make_layer1(21_100_000, "net", 10_700_000, 0.038, "high", False, 8_700_000, 3_420_000, 620_000, 3_740_000, 1_660_000, 1_080_000, 0, 0, 0, [{"required_name": "Trả góp xe máy", "required_monthly": 4_100_000, "system_variable_start_month": 1, "required_end_month": 8, "required_monthly_interest_rate": 0.012}], "Laptop Dell XPS 15", 47_000_000, 9_000_000, 6_300_000, 6, 0.0, True, 31_000_000, [{"name": "Du lịch Philippines", "month": 3, "amount": 5_660_000}]),
        _make_layer1(30_300_000, "gross", 11_950_000, 0.044, "high", False, 12_380_000, 4_650_000, 920_000, 4_870_000, 2_120_000, 1_420_000, 1, 3_740_000, 0, [{"required_name": "Vay tiêu dùng", "required_monthly": 5_480_000, "system_variable_start_month": 1, "required_end_month": 10, "required_monthly_interest_rate": 0.014}], "Xe máy Piaggio Liberty", 59_000_000, 12_000_000, 4_700_000, 10, 0.0, True, 40_000_000, [{"name": "Bảo hiểm y tế gia đình", "month": 2, "amount": 7_620_000}]),
        _make_layer1(24_700_000, "net", 9_680_000, 0.038, "medium", False, 9_890_000, 3_890_000, 720_000, 4_220_000, 1_760_000, 1_180_000, 0, 0, 0, [{"required_name": "Trả góp ô tô", "required_monthly": 6_930_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.008}], "Ống kính Canon RF 70-200", 72_000_000, 16_000_000, 5_600_000, 10, 0.0, False, None, []),
        _make_layer1(15_400_000, "net", 7_180_000, 0.04, "high", False, 6_710_000, 2_550_000, 410_000, 2_900_000, 1_170_000, 720_000, 0, 0, 0, [{"required_name": "Trả góp điện thoại", "required_monthly": 2_410_000, "system_variable_start_month": 1, "required_end_month": 5, "required_monthly_interest_rate": 0.0}], "Xe máy Honda Blade", 23_000_000, 3_000_000, 2_500_000, 8, 0.0, True, 16_000_000, [{"name": "Về quê cưới em", "month": 1, "amount": 4_040_000}]),
        _make_layer1(38_300_000, "net", 13_550_000, 0.045, "high", False, 15_410_000, 5_780_000, 1_180_000, 5_980_000, 2_560_000, 1_740_000, 0, 0, 0, [{"required_name": "Vay tín chấp", "required_monthly": 7_920_000, "system_variable_start_month": 1, "required_end_month": 12, "required_monthly_interest_rate": 0.015}], "Cải tạo phòng tắm & bếp", 70_000_000, 18_000_000, 5_200_000, 10, 0.0, True, 46_000_000, [{"name": "Khám sức khỏe tổng quát", "month": 4, "amount": 7_120_000}]),
    ]


def validate_dataset(path: Path) -> None:
    """Validate 100% of generated JSONL records for schema, 12-row table, and math consistency."""
    risk_counts = Counter()
    with path.open("r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    assert len(lines) >= 20, f"Expected >= 20 rows, got {len(lines)}"
    for idx, line in enumerate(lines, 1):
        rec = json.loads(line)
        assert list(rec.keys()) == ["messages"], f"Row {idx}: bad top keys"
        msgs = rec["messages"]
        assert len(msgs) == 3 and [m["role"] for m in msgs] == ["system", "user", "assistant"]
        l2 = json.loads(msgs[1]["content"])
        assistant_md = msgs[2]["content"]

        # Check all 5 headings
        for h in ("### 1.", "### 2.", "### 3.", "### 4.", "### 5."):
            assert h in assistant_md, f"Row {idx}: missing {h}"

        # Check 12 rows T+1..T+12 in section 3 table
        table_rows = re.findall(r"^\|\s*(T\+\d+)\s*\|.*$", assistant_md, flags=re.MULTILINE)
        assert table_rows == [f"T+{m}" for m in range(1, 13)], f"Row {idx}: bad timeline rows {table_rows}"

        # Check net_cashflow, closing_reserve, dti match on every row, and peak_dti
        for m_row in l2["timeline"]:
            pattern = rf"^\|\s*{re.escape(m_row['month'])}\s*\|.*\|\s*{re.escape(fmt_vnd(m_row['net_cashflow']))}\s*\|\s*{re.escape(fmt_pct(m_row['savings_rate']))}\s*\|\s*{re.escape(fmt_vnd(m_row['opening_reserve']))}\s*\|\s*{re.escape(fmt_vnd(m_row['closing_reserve']))}\s*\|\s*{re.escape(fmt_pct(m_row['dti']))}\s*\|"
            assert re.search(pattern, assistant_md, flags=re.MULTILINE), f"Row {idx} {m_row['month']}: math mismatch"
        assert fmt_pct(l2["summary"]["peak_dti"]) in assistant_md, f"Row {idx}: peak_dti mismatch"

        risk_counts[l2["summary"]["risk_level"]] += 1

    print(f"Validation PASSED for {len(lines)} records!")
    print("Risk distribution:", dict(risk_counts))


def _write_and_validate(l1_inputs: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for l1 in l1_inputs:
            l2 = run_layer_2(l1)
            report = generate_assistant_report(l2)
            row = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(l2, ensure_ascii=False)},
                    {"role": "assistant", "content": report},
                ]
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(l1_inputs)} samples to {out_path}")
    validate_dataset(out_path)


def main() -> None:
    train_inputs = (
        build_20_layer1_inputs()
        + build_batch2_layer1_inputs()
        + build_batch3_layer1_inputs()
        + build_batch4_layer1_inputs()
        + build_batch5_layer1_inputs()
        + build_batch6_layer1_inputs()
        + build_batch7_layer1_inputs()
        + build_batch8_layer1_inputs()
        + build_batch9_layer1_inputs()
        + build_batch10_layer1_inputs()
        + build_batch11_layer1_inputs()
        + build_batch12_layer1_inputs()
        + build_batch13_layer1_inputs()
        + build_batch14_layer1_inputs()
        + build_batch15_layer1_inputs()
        + build_batch16_layer1_inputs()
        + build_batch17_layer1_inputs()
        + build_batch18_layer1_inputs()
        + build_batch19_layer1_inputs()
        + build_batch20_layer1_inputs()
    )
    _write_and_validate(train_inputs, OUT_PATH)

    eval_inputs = (
        build_eval_batch1_layer1_inputs()
        + build_eval_batch2_layer1_inputs()
        + build_eval_batch3_layer1_inputs()
        + build_eval_batch4_layer1_inputs()
    )
    _write_and_validate(eval_inputs, EVAL_OUT_PATH)


if __name__ == "__main__":
    main()

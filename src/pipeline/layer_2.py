"""Layer 2 personal financial metrics calculation engine.

Consumes Layer 1 NLU output (validated against ``layer1_output_schema.json``)
and produces the 12-month financial simulation, health ratios, 50/30/20
allocation, risk flags, and what-if scenarios conforming to
``layer2_output_schema.json``.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from layer_2_flags import FINANCIAL_HEALTH_FLAGS

HORIZON_MONTHS = 12
NET_TO_GROSS_MULTIPLIER = 1.15

DTI_WATCH_THRESHOLD = 0.30
DTI_HIGH_RISK_THRESHOLD = 0.40
RUNWAY_WATCH_THRESHOLD = 3.0
RUNWAY_HIGH_RISK_THRESHOLD = 1.0
SAVINGS_RATE_TARGET = 0.15


def _safe_int(value: int | None) -> int:
    """Return integer value or 0 when None."""
    return int(value) if value is not None else 0


def _round_ratio(numerator: float, denominator: float, digits: int = 3) -> float:
    """Safely divide and round, returning 0.0 when denominator <= 0."""
    if denominator <= 0:
        return 0.0
    return round(numerator / denominator, digits)


def _format_month_ranges(months: list[int]) -> str:
    """Format a sorted list of 1-based month indices into a Vietnamese range string."""
    if not months:
        return "Không có"

    ranges: list[tuple[int, int]] = []
    start = prev = months[0]
    for m in months[1:]:
        if m == prev + 1:
            prev = m
        else:
            ranges.append((start, prev))
            start = prev = m
    ranges.append((start, prev))

    parts = [f"T+{s}" if s == e else f"T+{s} đến T+{e}" for s, e in ranges]
    return ", ".join(parts)


def _format_vnd_millions(amount: int) -> str:
    """Format an integer VND amount into compact millions/VND text for scenario labels."""
    if amount >= 1_000_000 and amount % 1_000_000 == 0:
        return f"{amount // 1_000_000}tr"
    if amount >= 1_000_000:
        return f"{amount / 1_000_000:.2f}tr"
    return f"{amount:,}đ".replace(",", ".")


def _build_assumptions(layer1_data: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Build the ``assumptions`` block and return ``(assumptions, cashflow_income_monthly)``."""
    cashflow = layer1_data["baseline_cashflow"]
    expense = layer1_data["expense_breakdown"]
    confidence = layer1_data["confidence_metadata"]

    income_monthly = int(cashflow["required_income_monthly"])
    income_type = cashflow["required_income_type"]

    if income_type == "net":
        estimated_gross_income: int | None = round(income_monthly * NET_TO_GROSS_MULTIPLIER)
        cashflow_income = income_monthly
    else:
        estimated_gross_income = None
        cashflow_income = round(income_monthly / NET_TO_GROSS_MULTIPLIER)

    assumptions = {
        "income_monthly": income_monthly,
        "income_type": income_type,
        "estimated_gross_income": estimated_gross_income,
        "inflation_annual": float(cashflow["system_variable_inflation_annual"]),
        "initial_reserve": int(cashflow["required_initial_reserve"]),
        "confidence_level": confidence["confidence_level"],
        "is_expense_estimated": bool(expense["is_estimated"]),
    }
    return assumptions, cashflow_income


def _normalize_expenses(expense_breakdown: dict[str, Any]) -> dict[str, Any]:
    """Normalize Tier 1/2/3 expense fields into fixed/variable baselines and category values."""
    tier = expense_breakdown["tier_used"]
    housing = expense_breakdown.get("housing")
    transport = expense_breakdown["transportation"].get("required_total")
    healthcare = expense_breakdown.get("healthcare")
    childcare = expense_breakdown["childcare"].get("childcare_expense")
    food = expense_breakdown.get("food")
    restaurants = expense_breakdown.get("restaurants")
    entertainment = expense_breakdown.get("entertainment")
    savings = expense_breakdown.get("savings")

    has_itemized = any(
        val is not None
        for val in (housing, transport, healthcare, childcare, food, restaurants, entertainment)
    )

    if tier == 1 or has_itemized:
        fixed_from_items = (
            _safe_int(housing)
            + _safe_int(transport)
            + _safe_int(healthcare)
            + _safe_int(childcare)
        )
        variable_from_items = (
            _safe_int(food) + _safe_int(restaurants) + _safe_int(entertainment)
        )
        fixed_baseline = (
            fixed_from_items
            if fixed_from_items > 0 or expense_breakdown.get("fixed_expenses_total") is None
            else int(expense_breakdown["fixed_expenses_total"])
        )
        variable_baseline = (
            variable_from_items
            if variable_from_items > 0 or expense_breakdown.get("variable_expenses_total") is None
            else int(expense_breakdown["variable_expenses_total"])
        )
    else:
        fixed_baseline = _safe_int(expense_breakdown.get("fixed_expenses_total"))
        variable_baseline = _safe_int(expense_breakdown.get("variable_expenses_total"))

    return {
        "fixed_baseline": fixed_baseline,
        "variable_baseline": variable_baseline,
        "total_baseline_expense": fixed_baseline + variable_baseline,
        "housing": housing,
        "transportation": transport,
        "healthcare": healthcare,
        "childcare": childcare,
        "food": food,
        "restaurants": restaurants,
        "entertainment": entertainment,
        "savings": savings,
    }


def _simulate_timeline(
    cashflow_income: int,
    initial_reserve: int,
    inflation_annual: float,
    fixed_baseline: int,
    variable_baseline: int,
    existing_debts: list[dict[str, Any]],
    new_purchase: dict[str, Any],
    one_off_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Simulate the 12-month cashflow, debt service, reserve, and runway timeline."""
    timeline: list[dict[str, Any]] = []
    opening_reserve = initial_reserve

    purchase_start = int(new_purchase.get("system_variable_start_month", 1))
    installment_months = int(new_purchase["required_installment_months"])
    installment_amount = int(new_purchase["required_monthly_installment"])
    down_payment = int(new_purchase["required_down_payment"])

    events_by_month: dict[int, int] = {}
    for event in one_off_events:
        m = int(event["month"])
        events_by_month[m] = events_by_month.get(m, 0) + int(event["amount"])

    for t in range(1, HORIZON_MONTHS + 1):
        inflation_factor = (1.0 + inflation_annual) ** (t / 12.0)
        fixed_inflated = round(fixed_baseline * inflation_factor)
        variable_inflated = round(variable_baseline * inflation_factor)

        existing_debt = sum(
            int(debt["required_monthly"])
            for debt in existing_debts
            if int(debt["system_variable_start_month"]) <= t <= int(debt["required_end_month"])
        )

        new_installment = (
            installment_amount
            if purchase_start <= t < purchase_start + installment_months
            else 0
        )

        one_off_outflow = events_by_month.get(t, 0)
        if t == purchase_start:
            one_off_outflow += down_payment

        total_outflow = (
            fixed_inflated
            + variable_inflated
            + existing_debt
            + new_installment
            + one_off_outflow
        )
        net_cashflow = cashflow_income - total_outflow
        savings_rate = round(net_cashflow / cashflow_income, 3) if cashflow_income > 0 else 0.0
        closing_reserve = opening_reserve + net_cashflow
        dti = (
            round((existing_debt + new_installment) / cashflow_income, 3)
            if cashflow_income > 0
            else 0.0
        )

        monthly_obligations = fixed_inflated + variable_inflated + existing_debt + new_installment
        coverage_months = (
            round(max(0, closing_reserve) / monthly_obligations, 2)
            if monthly_obligations > 0
            else 0.0
        )

        timeline.append(
            {
                "month": f"T+{t}",
                "income": cashflow_income,
                "fixed_cost_inflated": fixed_inflated,
                "variable_cost_inflated": variable_inflated,
                "existing_debt": existing_debt,
                "new_installment": new_installment,
                "one_off_outflow": one_off_outflow,
                "net_cashflow": net_cashflow,
                "savings_rate": savings_rate,
                "opening_reserve": opening_reserve,
                "closing_reserve": closing_reserve,
                "dti": dti,
                "emergency_fund_coverage_months": coverage_months,
            }
        )
        opening_reserve = closing_reserve

    return timeline


def _compute_expense_health_ratios(
    assumptions: dict[str, Any],
    cashflow_income: int,
    norm_expenses: dict[str, Any],
) -> dict[str, Any]:
    """Compute category expense ratios and benchmark flags."""
    if assumptions["income_type"] == "gross":
        denominator_type = "gross"
        denominator = assumptions["income_monthly"]
    elif assumptions["estimated_gross_income"] and assumptions["estimated_gross_income"] > 0:
        denominator_type = "gross_estimated"
        denominator = assumptions["estimated_gross_income"]
    else:
        denominator_type = "net"
        denominator = cashflow_income

    def pct_or_none(val: int | None) -> float | None:
        if val is None:
            return None
        return _round_ratio(val, denominator, 3)

    housing_pct = pct_or_none(norm_expenses["housing"])
    transportation_pct = pct_or_none(norm_expenses["transportation"])
    healthcare_pct = pct_or_none(norm_expenses["healthcare"])
    food_pct = pct_or_none(norm_expenses["food"])
    restaurants_pct = pct_or_none(norm_expenses["restaurants"])
    entertainment_pct = pct_or_none(norm_expenses["entertainment"])
    childcare_pct = pct_or_none(norm_expenses["childcare"])
    planned_savings_pct = pct_or_none(norm_expenses["savings"])

    total_expense = norm_expenses["total_baseline_expense"]
    food_to_total_expense_pct = (
        _round_ratio(norm_expenses["food"], total_expense, 3)
        if norm_expenses["food"] is not None and total_expense > 0
        else (0.0 if norm_expenses["food"] == 0 else None)
    )

    category_flags: list[str] = []
    if housing_pct is not None and housing_pct > 0.39:
        category_flags.append("HOUSING_OVER_39_PCT_GROSS")
    if transportation_pct is not None and transportation_pct > 0.15:
        category_flags.append("TRANSPORT_OVER_15_PCT_GROSS")
    if healthcare_pct is not None and healthcare_pct > 0.05:
        category_flags.append("HEALTHCARE_OVER_5_PCT_GROSS")
    if food_pct is not None and food_pct > 0.15:
        category_flags.append("FOOD_OVER_15_PCT_GROSS")
    if food_to_total_expense_pct is not None and food_to_total_expense_pct > 0.12:
        category_flags.append("FOOD_OVER_12_PCT_EXPENSE")
    if childcare_pct is not None and childcare_pct > 0.10:
        category_flags.append("CHILDCARE_OVER_10_PCT_GROSS")
    if planned_savings_pct is not None and planned_savings_pct < 0.15:
        category_flags.append("PLANNED_SAVINGS_BELOW_15_PCT_GROSS")

    return {
        "denominator_type": denominator_type,
        "housing_pct": housing_pct,
        "transportation_pct": transportation_pct,
        "healthcare_pct": healthcare_pct,
        "food_pct": food_pct,
        "food_to_total_expense_pct": food_to_total_expense_pct,
        "restaurants_pct": restaurants_pct,
        "entertainment_pct": entertainment_pct,
        "childcare_pct": childcare_pct,
        "planned_savings_pct": planned_savings_pct,
        "category_flags": category_flags,
    }


def _compute_allocation_50_30_20(
    cashflow_income: int,
    inflation_annual: float,
    norm_expenses: dict[str, Any],
    timeline: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute baseline and worst-month 50/30/20 allocation buckets."""
    food = norm_expenses["food"]
    restaurants = norm_expenses["restaurants"]
    entertainment = norm_expenses["entertainment"]

    if food is not None:
        needs_base = norm_expenses["fixed_baseline"] + food
    else:
        needs_base = norm_expenses["fixed_baseline"]

    if restaurants is not None or entertainment is not None:
        wants_base = _safe_int(restaurants) + _safe_int(entertainment)
    else:
        wants_base = norm_expenses["variable_baseline"]

    needs_pct_base = _round_ratio(needs_base, cashflow_income, 3)
    wants_pct_base = _round_ratio(wants_base, cashflow_income, 3)
    savings_debt_pct_base = round(max(0.0, 1.0 - needs_pct_base - wants_pct_base), 3)

    worst_entry: dict[str, Any] | None = None
    worst_score = -1.0

    for idx, row in enumerate(timeline, start=1):
        inflation_factor = (1.0 + inflation_annual) ** (idx / 12.0)
        if food is not None:
            m_needs = row["fixed_cost_inflated"] + round(food * inflation_factor)
            m_wants = round(wants_base * inflation_factor) + row["one_off_outflow"]
        else:
            m_needs = row["fixed_cost_inflated"]
            m_wants = row["variable_cost_inflated"] + row["one_off_outflow"]

        m_needs_pct = _round_ratio(m_needs, row["income"], 3)
        m_wants_pct = _round_ratio(m_wants, row["income"], 3)
        m_sav_debt_pct = round(max(0.0, 1.0 - m_needs_pct - m_wants_pct), 3)

        # Rank worst month by wants spike first, then combined needs+wants burden
        score = m_wants_pct * 10.0 + m_needs_pct
        if score > worst_score:
            worst_score = score
            worst_entry = {
                "month": row["month"],
                "needs_pct": m_needs_pct,
                "wants_pct": m_wants_pct,
                "savings_and_debt_pct": m_sav_debt_pct,
            }

    assert worst_entry is not None
    return {
        "baseline": {
            "needs_pct": needs_pct_base,
            "wants_pct": wants_pct_base,
            "savings_and_debt_pct": savings_debt_pct_base,
        },
        "worst_month": worst_entry,
    }


def _make_flag(
    code: str,
    actual_value: float,
    threshold: float,
    months: list[str],
) -> dict[str, Any]:
    """Construct a triggered flag dictionary backed by FINANCIAL_HEALTH_FLAGS."""
    meta = FINANCIAL_HEALTH_FLAGS[code]
    return {
        "code": code,
        "category": meta["category"],
        "severity": meta["severity"],
        "actual_value": actual_value,
        "threshold": threshold,
        "months": months,
    }


def _evaluate_summary_and_flags(
    initial_reserve: int,
    timeline: list[dict[str, Any]],
    allocation: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate timeline metrics, evaluate health statuses, and collect triggered flags."""
    peak_dti = max(row["dti"] for row in timeline)
    peak_dti_month_indices = [
        idx for idx, row in enumerate(timeline, start=1) if row["dti"] == peak_dti and peak_dti > 0
    ]
    peak_dti_months = _format_month_ranges(peak_dti_month_indices)

    if peak_dti > DTI_HIGH_RISK_THRESHOLD:
        dti_status = "HIGH_RISK"
    elif peak_dti >= DTI_WATCH_THRESHOLD:
        dti_status = "WATCH"
    else:
        dti_status = "SAFE"

    lowest_row = min(timeline, key=lambda r: r["closing_reserve"])
    lowest_reserve = lowest_row["closing_reserve"]
    lowest_reserve_month = lowest_row["month"]

    first_row = timeline[0]
    t1_obligations = (
        first_row["fixed_cost_inflated"]
        + first_row["variable_cost_inflated"]
        + first_row["existing_debt"]
        + first_row["new_installment"]
    )
    initial_runway_months = (
        round(max(0, initial_reserve) / t1_obligations, 2) if t1_obligations > 0 else 0.0
    )
    lowest_runway_months = min(row["emergency_fund_coverage_months"] for row in timeline)

    if lowest_runway_months < RUNWAY_HIGH_RISK_THRESHOLD:
        runway_status = "HIGH_RISK"
    elif lowest_runway_months < RUNWAY_WATCH_THRESHOLD:
        runway_status = "WATCH"
    else:
        runway_status = "SAFE"

    negative_cashflow_months = [
        row["month"] for row in timeline if row["net_cashflow"] < 0
    ]

    avg_savings_rate = round(
        sum(row["savings_rate"] for row in timeline) / len(timeline), 3
    )
    if avg_savings_rate <= 0:
        savings_rate_status = "HIGH_RISK"
    elif avg_savings_rate < SAVINGS_RATE_TARGET:
        savings_rate_status = "WATCH"
    else:
        savings_rate_status = "SAFE"

    triggered_flags: list[dict[str, Any]] = []

    # 1. DTI flags
    dti_high_months = [r["month"] for r in timeline if r["dti"] > DTI_HIGH_RISK_THRESHOLD]
    dti_watch_months = [
        r["month"] for r in timeline if DTI_WATCH_THRESHOLD <= r["dti"] <= DTI_HIGH_RISK_THRESHOLD
    ]
    if dti_high_months:
        triggered_flags.append(
            _make_flag("DTI_HIGH_RISK_OVER_40_PCT", peak_dti, DTI_HIGH_RISK_THRESHOLD, dti_high_months)
        )
    elif dti_watch_months:
        triggered_flags.append(
            _make_flag("DTI_WATCH_30_40_PCT", peak_dti, DTI_WATCH_THRESHOLD, dti_watch_months)
        )

    # 2. Negative cashflow flag
    if negative_cashflow_months:
        min_cf = min(r["net_cashflow"] for r in timeline)
        triggered_flags.append(
            _make_flag("NEGATIVE_MONTHLY_CASHFLOW", float(min_cf), 0, negative_cashflow_months)
        )

    # 3. Savings rate flags
    if avg_savings_rate <= 0:
        neg_sr_months = [r["month"] for r in timeline if r["savings_rate"] <= 0]
        triggered_flags.append(
            _make_flag("SAVINGS_RATE_ZERO_OR_NEGATIVE", avg_savings_rate, 0.0, neg_sr_months or ["T+1"])
        )
    elif avg_savings_rate < SAVINGS_RATE_TARGET:
        low_sr_months = [r["month"] for r in timeline if r["savings_rate"] < SAVINGS_RATE_TARGET]
        triggered_flags.append(
            _make_flag("SAVINGS_RATE_BELOW_TARGET", avg_savings_rate, SAVINGS_RATE_TARGET, low_sr_months)
        )

    # 4. Liquidity runway & reserve depletion flags
    depleted_months = [r["month"] for r in timeline if r["closing_reserve"] <= 0]
    below_1m_months = [
        r["month"] for r in timeline if r["emergency_fund_coverage_months"] < RUNWAY_HIGH_RISK_THRESHOLD
    ]
    below_3m_months = [
        r["month"]
        for r in timeline
        if RUNWAY_HIGH_RISK_THRESHOLD <= r["emergency_fund_coverage_months"] < RUNWAY_WATCH_THRESHOLD
    ]
    if depleted_months:
        triggered_flags.append(
            _make_flag("RESERVE_DEPLETED", float(lowest_reserve), 0, depleted_months)
        )
    if below_1m_months:
        triggered_flags.append(
            _make_flag(
                "RESERVE_BELOW_1_MONTH_RUNWAY",
                lowest_runway_months,
                RUNWAY_HIGH_RISK_THRESHOLD,
                below_1m_months,
            )
        )
    elif below_3m_months:
        triggered_flags.append(
            _make_flag(
                "RESERVE_BELOW_3_MONTHS_RUNWAY",
                lowest_runway_months,
                RUNWAY_WATCH_THRESHOLD,
                below_3m_months,
            )
        )

    # 5. 50/30/20 allocation flags
    base_alloc = allocation["baseline"]
    worst_alloc = allocation["worst_month"]
    if base_alloc["needs_pct"] > 0.60:
        triggered_flags.append(
            _make_flag("ALLOC_NEEDS_CRITICAL_OVER_60_PCT", base_alloc["needs_pct"], 0.60, ["T+1"])
        )
    elif base_alloc["needs_pct"] > 0.50:
        triggered_flags.append(
            _make_flag("ALLOC_NEEDS_OVER_50_PCT", base_alloc["needs_pct"], 0.50, ["T+1"])
        )

    if base_alloc["wants_pct"] > 0.30:
        triggered_flags.append(
            _make_flag("ALLOC_WANTS_BASELINE_OVER_30_PCT", base_alloc["wants_pct"], 0.30, ["T+1"])
        )
    elif worst_alloc["wants_pct"] > 0.30:
        triggered_flags.append(
            _make_flag(
                "ALLOC_WANTS_SPIKE_OVER_30_PCT",
                worst_alloc["wants_pct"],
                0.30,
                [worst_alloc["month"]],
            )
        )

    if base_alloc["savings_and_debt_pct"] < 0.20:
        triggered_flags.append(
            _make_flag(
                "ALLOC_SAVINGS_DEBT_BELOW_20_PCT",
                base_alloc["savings_and_debt_pct"],
                0.20,
                ["T+1"],
            )
        )

    # Overall risk level
    has_high_risk = (
        any(flag["severity"] == "HIGH_RISK" for flag in triggered_flags)
        or dti_status == "HIGH_RISK"
        or runway_status == "HIGH_RISK"
        or savings_rate_status == "HIGH_RISK"
    )
    has_watch = (
        any(flag["severity"] == "WATCH" for flag in triggered_flags)
        or dti_status == "WATCH"
        or runway_status == "WATCH"
        or savings_rate_status == "WATCH"
    )

    if has_high_risk:
        risk_level = "CAN_DIEU_CHINH"
    elif has_watch:
        risk_level = "CAN_LUU_Y"
    else:
        risk_level = "AN_TOAN"

    return {
        "risk_level": risk_level,
        "peak_dti": peak_dti,
        "peak_dti_months": peak_dti_months,
        "dti_status": dti_status,
        "lowest_reserve": lowest_reserve,
        "lowest_reserve_month": lowest_reserve_month,
        "initial_runway_months": initial_runway_months,
        "lowest_runway_months": lowest_runway_months,
        "runway_status": runway_status,
        "negative_cashflow_months": negative_cashflow_months,
        "avg_savings_rate": avg_savings_rate,
        "savings_rate_status": savings_rate_status,
        "triggered_flags": triggered_flags,
    }


def _summarize_scenario(
    scenario_id: str,
    label: str,
    cashflow_income: int,
    initial_reserve: int,
    inflation_annual: float,
    norm_expenses: dict[str, Any],
    existing_debts: list[dict[str, Any]],
    modified_purchase: dict[str, Any],
    one_off_events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run a full simulation for a what-if scenario and return its summary row."""
    timeline = _simulate_timeline(
        cashflow_income=cashflow_income,
        initial_reserve=initial_reserve,
        inflation_annual=inflation_annual,
        fixed_baseline=norm_expenses["fixed_baseline"],
        variable_baseline=norm_expenses["variable_baseline"],
        existing_debts=existing_debts,
        new_purchase=modified_purchase,
        one_off_events=one_off_events,
    )
    allocation = _compute_allocation_50_30_20(
        cashflow_income=cashflow_income,
        inflation_annual=inflation_annual,
        norm_expenses=norm_expenses,
        timeline=timeline,
    )
    summary = _evaluate_summary_and_flags(
        initial_reserve=initial_reserve,
        timeline=timeline,
        allocation=allocation,
    )
    return {
        "id": scenario_id,
        "label": label,
        "risk_level": summary["risk_level"],
        "peak_dti": summary["peak_dti"],
        "min_net_cashflow": min(row["net_cashflow"] for row in timeline),
        "lowest_reserve": summary["lowest_reserve"],
        "lowest_reserve_month": summary["lowest_reserve_month"],
        "lowest_runway_months": summary["lowest_runway_months"],
    }


def _generate_what_if_scenarios(
    layer1_data: dict[str, Any],
    cashflow_income: int,
    initial_reserve: int,
    inflation_annual: float,
    norm_expenses: dict[str, Any],
) -> list[dict[str, Any]]:
    """Generate applicable what-if scenarios based on purchase terms and flexibility."""
    scenarios: list[dict[str, Any]] = []
    purchase = layer1_data["new_purchase"]
    existing_debts = layer1_data["existing_debts"]
    one_off_events = layer1_data["one_off_events"]

    total_price = int(purchase["required_total_price"])
    down_payment = int(purchase["required_down_payment"])
    installment_months = int(purchase["required_installment_months"])
    financed_principal = max(0, total_price - down_payment)

    # 1. Extend installment term to 12 months
    if installment_months < 12 and financed_principal > 0:
        extended_monthly = round(financed_principal / 12)
        p_ext = deepcopy(purchase)
        p_ext["required_installment_months"] = 12
        p_ext["required_monthly_installment"] = extended_monthly
        formatted_monthly = f"{extended_monthly:,}đ/tháng".replace(",", ".")
        scenarios.append(
            _summarize_scenario(
                scenario_id="EXTEND_12M",
                label=f"Trả góp 12 tháng ({formatted_monthly})",
                cashflow_income=cashflow_income,
                initial_reserve=initial_reserve,
                inflation_annual=inflation_annual,
                norm_expenses=norm_expenses,
                existing_debts=existing_debts,
                modified_purchase=p_ext,
                one_off_events=one_off_events,
            )
        )

    # 2. Delay purchase past earliest one-off event (or to T+4)
    flexibility = purchase.get("flexibility", {})
    if flexibility.get("can_delay") is True:
        early_events = [int(e["month"]) for e in one_off_events if 1 <= int(e["month"]) <= 6]
        delay_month = min(12, max(early_events) + 1) if early_events else 4
        if delay_month > int(purchase.get("system_variable_start_month", 1)):
            p_delay = deepcopy(purchase)
            p_delay["system_variable_start_month"] = delay_month
            reason = " (sau khi chi sự kiện lớn)" if early_events else ""
            scenarios.append(
                _summarize_scenario(
                    scenario_id=f"DELAY_TO_T{delay_month}",
                    label=f"Dời mua sang T+{delay_month}{reason}",
                    cashflow_income=cashflow_income,
                    initial_reserve=initial_reserve,
                    inflation_annual=inflation_annual,
                    norm_expenses=norm_expenses,
                    existing_debts=existing_debts,
                    modified_purchase=p_delay,
                    one_off_events=one_off_events,
                )
            )

    # 3. Reduce budget to min_budget over 12 months
    min_budget = flexibility.get("min_budget")
    if min_budget is not None and 0 < int(min_budget) < total_price:
        min_budget_int = int(min_budget)
        adj_down = min(down_payment, min_budget_int)
        adj_monthly = round((min_budget_int - adj_down) / 12)
        p_budget = deepcopy(purchase)
        p_budget["required_total_price"] = min_budget_int
        p_budget["required_down_payment"] = adj_down
        p_budget["required_installment_months"] = 12
        p_budget["required_monthly_installment"] = adj_monthly
        scenarios.append(
            _summarize_scenario(
                scenario_id=f"BUDGET_{_format_vnd_millions(min_budget_int).upper()}_12M",
                label=(
                    f"Giảm ngân sách còn {_format_vnd_millions(min_budget_int)} "
                    f"(trả trước {_format_vnd_millions(adj_down)}, "
                    f"góp 12 tháng ~{_format_vnd_millions(adj_monthly)}/tháng)"
                ),
                cashflow_income=cashflow_income,
                initial_reserve=initial_reserve,
                inflation_annual=inflation_annual,
                norm_expenses=norm_expenses,
                existing_debts=existing_debts,
                modified_purchase=p_budget,
                one_off_events=one_off_events,
            )
        )

    return scenarios


def run_layer_2(layer1_data: dict[str, Any]) -> dict[str, Any]:
    """Execute the full Layer 2 financial simulation and health evaluation."""
    assumptions, cashflow_income = _build_assumptions(layer1_data)
    norm_expenses = _normalize_expenses(layer1_data["expense_breakdown"])

    timeline = _simulate_timeline(
        cashflow_income=cashflow_income,
        initial_reserve=assumptions["initial_reserve"],
        inflation_annual=assumptions["inflation_annual"],
        fixed_baseline=norm_expenses["fixed_baseline"],
        variable_baseline=norm_expenses["variable_baseline"],
        existing_debts=layer1_data["existing_debts"],
        new_purchase=layer1_data["new_purchase"],
        one_off_events=layer1_data["one_off_events"],
    )

    expense_health_ratios = _compute_expense_health_ratios(
        assumptions=assumptions,
        cashflow_income=cashflow_income,
        norm_expenses=norm_expenses,
    )

    allocation_50_30_20 = _compute_allocation_50_30_20(
        cashflow_income=cashflow_income,
        inflation_annual=assumptions["inflation_annual"],
        norm_expenses=norm_expenses,
        timeline=timeline,
    )

    summary = _evaluate_summary_and_flags(
        initial_reserve=assumptions["initial_reserve"],
        timeline=timeline,
        allocation=allocation_50_30_20,
    )

    what_if_scenarios = _generate_what_if_scenarios(
        layer1_data=layer1_data,
        cashflow_income=cashflow_income,
        initial_reserve=assumptions["initial_reserve"],
        inflation_annual=assumptions["inflation_annual"],
        norm_expenses=norm_expenses,
    )

    return {
        "assumptions": assumptions,
        "summary": summary,
        "expense_health_ratios": expense_health_ratios,
        "allocation_50_30_20": allocation_50_30_20,
        "timeline": timeline,
        "what_if_scenarios": what_if_scenarios,
    }


if __name__ == "__main__":
    import json

    base_dir = Path(__file__).resolve().parents[1]
    sample_path = base_dir / "layers" / "layer_2" / "layer_2_sample_input.json"
    with sample_path.open("r", encoding="utf-8") as f:
        sample_input = json.load(f)

    result = run_layer_2(sample_input)
    print(json.dumps(result, ensure_ascii=False, indent=2))

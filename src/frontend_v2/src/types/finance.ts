// Harmonized with:
// - finance_simulator/src/api/main.py
// - finance_simulator/src/layers/layer_1/layer1_output_schema.json
// - finance_simulator/src/layers/layer_2/layer2_output_schema.json

export type IncomeType = 'net' | 'gross';

export interface BaselineCashflowContext {
  required_income_monthly: number;
  required_income_type: IncomeType;
  required_initial_reserve: number;
  system_variable_inflation_annual: 0.038;
}

export interface ExistingDebtItem {
  required_name: string;
  required_monthly: number;
  system_variable_start_month: 1;
  required_end_month: number;
  required_monthly_interest_rate: number; // Decimal ratio, e.g. 0.014 for 1.4%/month
}

export interface UserContextPayload {
  baseline_cashflow: BaselineCashflowContext;
  existing_debts: ExistingDebtItem[];
}

export interface DebtFormRow {
  id: string;
  name: string;
  monthlyPayment: number | null;
  remainingMonths: number | null;
  monthlyInterestPercentText: string;
}

export interface OnboardingFormState {
  incomeMonthly: number | null;
  incomeType: IncomeType;
  initialReserve: number | null;
  hasExistingDebts: boolean;
  debts: DebtFormRow[];
}

export type SessionStatus = 'collecting_info' | 'ready_for_guide' | 'completed';
export type RiskLevel = 'AN_TOAN' | 'CAN_LUU_Y' | 'CAN_DIEU_CHINH';
export type HealthStatus = 'SAFE' | 'WATCH' | 'HIGH_RISK';

export interface Layer1Output {
  user_intent: 'evaluate_purchase';
  baseline_cashflow: BaselineCashflowContext;
  expense_breakdown: {
    tier_used: 1 | 2 | 3;
    data_source: 'user_input' | 'estimated' | 'mixed';
    is_estimated: boolean;
    fixed_expenses_total: number | null;
    variable_expenses_total: number | null;
    housing_status: 'renting' | 'own_home' | 'with_family' | null;
    housing: number | null;
    food: number | null;
    restaurants: number | null;
    entertainment: number | null;
    healthcare: number | null;
    savings: number | null;
    transportation?: {
      required_total: number | null;
    };
  };
  existing_debts: ExistingDebtItem[];
  new_purchase: {
    name: string;
    required_total_price: number;
    required_down_payment: number;
    required_monthly_installment: number;
    required_installment_months: number;
    required_monthly_interest_rate: number;
  };
  one_off_events: {
    name: string;
    month: number;
    amount: number;
  }[];
  household_context: {
    city: string | null;
    has_partner: boolean | null;
    dependents_count: number | null;
  };
}

export interface TriggeredFlag {
  code: string;
  category:
    | 'dti'
    | 'cashflow'
    | 'savings_rate'
    | 'liquidity_runway'
    | 'allocation_50_30_20'
    | 'expense_benchmark';
  severity: 'WATCH' | 'HIGH_RISK';
  actual_value: number;
  threshold: number;
  months: string[];
}

export interface TimelineRow {
  month: string;
  income: number;
  fixed_cost_inflated: number;
  variable_cost_inflated: number;
  existing_debt: number;
  new_installment: number;
  one_off_outflow: number;
  net_cashflow: number;
  savings_rate: number;
  opening_reserve: number;
  closing_reserve: number;
  dti: number;
  emergency_fund_coverage_months: number;
}

export interface WhatIfScenario {
  id: string;
  label: string;
  risk_level: RiskLevel;
  peak_dti: number;
  min_net_cashflow: number;
  lowest_reserve: number;
  lowest_reserve_month: string;
  lowest_runway_months: number;
}

export interface Layer2Output {
  assumptions: {
    income_monthly: number;
    income_type: IncomeType;
    estimated_gross_income: number | null;
    inflation_annual: number;
    initial_reserve: number;
    confidence_level: 'high' | 'medium' | 'low';
    is_expense_estimated: boolean;
  };
  summary: {
    risk_level: RiskLevel;
    peak_dti: number;
    peak_dti_months: string;
    dti_status: HealthStatus;
    lowest_reserve: number;
    lowest_reserve_month: string;
    initial_runway_months: number;
    lowest_runway_months: number;
    runway_status: HealthStatus;
    negative_cashflow_months: string[];
    avg_savings_rate: number;
    savings_rate_status: HealthStatus;
    triggered_flags: TriggeredFlag[];
  };
  expense_health_ratios: {
    denominator_type: 'gross' | 'gross_estimated' | 'net';
    housing_pct: number | null;
    transportation_pct: number | null;
    healthcare_pct: number | null;
    food_pct: number | null;
    food_to_total_expense_pct: number | null;
    restaurants_pct: number | null;
    entertainment_pct: number | null;
    childcare_pct: number | null;
    planned_savings_pct: number | null;
    category_flags: string[];
  };
  allocation_50_30_20: {
    baseline: {
      needs_pct: number;
      wants_pct: number;
      savings_and_debt_pct: number;
    };
    worst_month: {
      month: string;
      needs_pct: number;
      wants_pct: number;
      savings_and_debt_pct: number;
    };
  };
  timeline: TimelineRow[];
  what_if_scenarios: WhatIfScenario[];
}

export interface SessionResponse {
  session_id: string;
  status: SessionStatus;
  reply: string | null;
  layer1_output: Layer1Output | null;
  layer2_output: Layer2Output | null;
  layer3_markdown: string | null;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  quickReplies?: string[];
}

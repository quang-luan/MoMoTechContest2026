import type { OnboardingFormState, UserContextPayload } from '../types/finance';

export function formatVndNumber(value: number): string {
  if (!Number.isFinite(value)) return '0';
  return Math.round(value).toLocaleString('vi-VN');
}

export function formatMillionShort(value: number): string {
  if (!Number.isFinite(value)) return '0đ';
  if (Math.abs(value) >= 1_000_000) {
    const millions = value / 1_000_000;
    const formatted = Number.isInteger(millions)
      ? String(millions)
      : millions.toFixed(1).replace('.', ',');
    return `${formatted}tr`;
  }
  return `${formatVndNumber(value)}đ`;
}

export function parseVndInput(raw: string): number | null {
  const digits = raw.replace(/\D/g, '');
  if (!digits) return null;
  const parsed = Number.parseInt(digits, 10);
  return Number.isNaN(parsed) ? null : Math.max(0, parsed);
}

export function parseInterestPercent(raw: string): number | null {
  const normalized = raw.trim().replace(',', '.');
  if (normalized === '') return null;
  if (!/^\d+(\.\d*)?$/.test(normalized)) return null;
  const val = Number.parseFloat(normalized);
  if (!Number.isFinite(val) || val < 0) return null;
  return val;
}

export function formatPercent(ratio: number, decimals = 1): string {
  if (!Number.isFinite(ratio)) return '0,0%';
  return `${(ratio * 100).toFixed(decimals).replace('.', ',')}%`;
}

export function formatDecimalVi(value: number, decimals = 2): string {
  if (!Number.isFinite(value)) return '0,00';
  return value.toFixed(decimals).replace('.', ',');
}

export function buildUserContextPayload(form: OnboardingFormState): UserContextPayload {
  const existingDebts = form.hasExistingDebts
    ? form.debts.map((debt) => {
        const pct = parseInterestPercent(debt.monthlyInterestPercentText) ?? 0;
        const rate = Math.round((pct / 100) * 1_000_000) / 1_000_000;
        return {
          required_name: debt.name.trim(),
          required_monthly: Math.max(0, Math.round(debt.monthlyPayment ?? 0)),
          system_variable_start_month: 1 as const,
          required_end_month: Math.max(1, Math.round(debt.remainingMonths ?? 1)),
          required_monthly_interest_rate: rate,
        };
      })
    : [];

  return {
    baseline_cashflow: {
      required_income_monthly: Math.max(0, Math.round(form.incomeMonthly ?? 0)),
      required_income_type: form.incomeType,
      required_initial_reserve: Math.max(0, Math.round(form.initialReserve ?? 0)),
      system_variable_inflation_annual: 0.038,
    },
    existing_debts: existingDebts,
  };
}

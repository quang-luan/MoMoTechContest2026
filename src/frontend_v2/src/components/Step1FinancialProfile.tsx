import { useMemo, useState } from 'react';
import { ArrowRight, Check, Plus } from 'lucide-react';
import type { DebtFormRow, IncomeType, OnboardingFormState } from '../types/finance';
import { formatVndNumber, parseInterestPercent, parseVndInput } from '../utils/format';
import { UnitInput } from './UnitInput';

interface Step1FinancialProfileProps {
  formState: OnboardingFormState;
  onChangeForm: (updater: (prev: OnboardingFormState) => OnboardingFormState) => void;
  onNext: () => void;
}

interface DebtRowErrors {
  name?: string;
  monthlyPayment?: string;
  remainingMonths?: string;
  interest?: string;
}

export function Step1FinancialProfile({
  formState,
  onChangeForm,
  onNext,
}: Step1FinancialProfileProps) {
  const [incomeError, setIncomeError] = useState<string | undefined>();
  const [reserveError, setReserveError] = useState<string | undefined>();
  const [debtErrors, setDebtErrors] = useState<Record<string, DebtRowErrors>>({});

  const { incomeMonthly, incomeType, initialReserve, hasExistingDebts, debts } = formState;

  const totalMonthlyDebt = useMemo(
    () =>
      hasExistingDebts
        ? debts.reduce((sum, item) => sum + (item.monthlyPayment ?? 0), 0)
        : 0,
    [hasExistingDebts, debts],
  );

  const handleAddDebt = () => {
    const newDebt: DebtFormRow = {
      id: `debt-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: '',
      monthlyPayment: null,
      remainingMonths: null,
      monthlyInterestPercentText: '',
    };
    onChangeForm((prev) => ({
      ...prev,
      debts: [...prev.debts, newDebt],
    }));
  };

  const handleRemoveDebt = (id: string) => {
    onChangeForm((prev) => {
      const nextDebts = prev.debts.filter((d) => d.id !== id);
      return {
        ...prev,
        hasExistingDebts: nextDebts.length > 0 ? prev.hasExistingDebts : false,
        debts: nextDebts,
      };
    });
    setDebtErrors((prev) => {
      const copy = { ...prev };
      delete copy[id];
      return copy;
    });
  };

  const updateDebt = (id: string, patch: Partial<DebtFormRow>) => {
    onChangeForm((prev) => ({
      ...prev,
      debts: prev.debts.map((d) => (d.id === id ? { ...d, ...patch } : d)),
    }));
    if (debtErrors[id]) {
      setDebtErrors((prev) => {
        const copy = { ...prev };
        delete copy[id];
        return copy;
      });
    }
  };

  const handleSubmit = () => {
    let valid = true;

    if (incomeMonthly === null || incomeMonthly <= 0) {
      setIncomeError('Vui lòng nhập thu nhập hàng tháng lớn hơn 0đ.');
      valid = false;
    } else {
      setIncomeError(undefined);
    }

    if (initialReserve === null) {
      setReserveError('Vui lòng nhập quỹ dự phòng (nhập 0 nếu chưa có).');
      valid = false;
    } else {
      setReserveError(undefined);
    }

    if (hasExistingDebts) {
      const nextDebtErrors: Record<string, DebtRowErrors> = {};
      for (const d of debts) {
        const rowErr: DebtRowErrors = {};
        if (!d.name.trim()) {
          rowErr.name = 'Nhập tên khoản vay';
        }
        if (d.monthlyPayment === null || d.monthlyPayment <= 0) {
          rowErr.monthlyPayment = 'Số tiền phải > 0đ';
        }
        if (d.remainingMonths === null || !Number.isInteger(d.remainingMonths) || d.remainingMonths < 1) {
          rowErr.remainingMonths = 'Ít nhất 1 tháng';
        }
        if (
          d.monthlyInterestPercentText.trim() === '' ||
          parseInterestPercent(d.monthlyInterestPercentText) === null
        ) {
          rowErr.interest = 'Nhập lãi suất hợp lệ';
        }
        if (Object.keys(rowErr).length > 0) {
          nextDebtErrors[d.id] = rowErr;
        }
      }

      if (Object.keys(nextDebtErrors).length > 0) {
        setDebtErrors(nextDebtErrors);
        valid = false;
      } else {
        setDebtErrors({});
      }
    } else {
      setDebtErrors({});
    }

    if (valid) {
      onNext();
    }
  };

  return (
    <div className="flex flex-col min-h-[calc(100vh-4rem)] pb-8">
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-2 pb-4 border-b-2 border-[#173B2B]">
        <div>
          <h2 className="text-[24px] sm:text-[26px] font-bold text-[#173B2B] tracking-tight">
            Hồ sơ tài chính hiện tại
          </h2>
          <p className="text-[13.5px] text-[#667069] mt-1">
            Nhập thu nhập, quỹ dự phòng và các khoản vay đang chạy để MoneyMind tính sức chịu tải
            dòng tiền.
          </p>
        </div>
        <span className="text-[11px] font-semibold tracking-wider uppercase text-[#4B584F] shrink-0">
          BƯỚC 1 / 3 · HỒ SƠ TÀI CHÍNH
        </span>
      </header>

      {/* Section 01 Banner */}
      <div className="mt-6 rounded-lg bg-[#173B2B] text-white px-6 py-3.5 flex flex-wrap items-center justify-between gap-3">
        <span className="text-[11.5px] font-semibold tracking-wider uppercase text-[#DCE6DF]">
          01 · DÒNG TIỀN NỀN
        </span>
        <div className="flex items-baseline gap-2.5">
          <span className="text-[12.5px] text-[#DCE6DF]">
            Thu nhập ({incomeType === 'net' ? 'Net' : 'Gross'}) &amp; Dự phòng:
          </span>
          <span className="text-[16px] font-bold tabular-nums">
            {formatVndNumber(incomeMonthly ?? 0)}đ · {formatVndNumber(initialReserve ?? 0)}đ
          </span>
        </div>
      </div>

      {/* Section 01 Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 mt-4">
        <section className="bg-white border border-[#DFDFD7] rounded-lg p-6 shadow-[0_1px_2px_rgba(23,59,43,0.03)]">
          <div className="flex items-center justify-between mb-5">
            <h3 className="text-[15px] font-bold text-[#1B241E]">Thu nhập hằng tháng</h3>
            <span className="text-[11px] text-[#667069]">* Bắt buộc</span>
          </div>

          <div className="space-y-5">
            <div>
              <label
                htmlFor="income-monthly"
                className="block text-[12.5px] font-semibold text-[#1B241E] mb-2"
              >
                Thu nhập hàng tháng <span className="text-[#B9382C]">*</span>
              </label>
              <UnitInput
                id="income-monthly"
                value={incomeMonthly !== null ? formatVndNumber(incomeMonthly) : ''}
                onChange={(raw) => {
                  const val = parseVndInput(raw);
                  onChangeForm((prev) => ({ ...prev, incomeMonthly: val }));
                  if (val !== null && val > 0 && incomeError) setIncomeError(undefined);
                }}
                unit="đ/tháng"
                error={incomeError}
              />
              <p className="mt-2 text-[11.5px] text-[#768079]">
                Tổng thu nhập ổn định mỗi tháng trước khi trừ chi tiêu.
              </p>
            </div>

            <div>
              <div className="flex flex-wrap items-center gap-2 mb-2.5">
                <span className="text-[12.5px] font-semibold text-[#1B241E]">
                  Loại thu nhập <span className="text-[#B9382C]">*</span>
                </span>
                <span className="inline-flex items-center px-2.5 py-0.5 rounded bg-[#DCE6DF] text-[#173B2B] text-[11px] font-semibold">
                  Ảnh hưởng trực tiếp DTI
                </span>
              </div>

              <div
                className="grid grid-cols-1 sm:grid-cols-2 gap-3"
                role="radiogroup"
                aria-label="Loại thu nhập"
              >
                {(['net', 'gross'] as IncomeType[]).map((type) => {
                  const selected = incomeType === type;
                  return (
                    <button
                      key={type}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      onClick={() => onChangeForm((prev) => ({ ...prev, incomeType: type }))}
                      className={[
                        'text-left rounded-md px-3.5 py-3 border transition-all cursor-pointer',
                        selected
                          ? 'bg-[#DCE6DF]/75 border-[#173B2B] ring-1 ring-[#173B2B]'
                          : 'bg-white border-[#D6D7CF] hover:border-[#9AA79E]',
                      ].join(' ')}
                    >
                      <div className="flex items-center gap-1.5 text-[13px] font-bold text-[#173B2B]">
                        {selected ? <Check className="w-3.5 h-3.5 shrink-0" strokeWidth={2.75} /> : null}
                        <span>{type === 'net' ? 'Thực nhận (Net)' : 'Trước thuế (Gross)'}</span>
                      </div>
                      <p className="text-[11px] text-[#5C675F] mt-0.5">
                        {type === 'net' ? 'Đã trừ thuế & bảo hiểm' : 'Chưa trừ thuế & bảo hiểm'}
                      </p>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </section>

        <section className="bg-white border border-[#DFDFD7] rounded-lg p-6 shadow-[0_1px_2px_rgba(23,59,43,0.03)] flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-5">
              <h3 className="text-[15px] font-bold text-[#1B241E]">Quỹ dự phòng ban đầu</h3>
              <span className="text-[11px] text-[#667069]">* Bắt buộc</span>
            </div>

            <div>
              <label
                htmlFor="initial-reserve"
                className="block text-[12.5px] font-semibold text-[#1B241E] mb-2"
              >
                Quỹ dự phòng hiện có <span className="text-[#B9382C]">*</span>
              </label>
              <UnitInput
                id="initial-reserve"
                value={initialReserve !== null ? formatVndNumber(initialReserve) : ''}
                onChange={(raw) => {
                  const val = parseVndInput(raw);
                  onChangeForm((prev) => ({ ...prev, initialReserve: val }));
                  if (val !== null && reserveError) setReserveError(undefined);
                }}
                unit="đ"
                error={reserveError}
              />
              <p className="mt-2 text-[11.5px] text-[#768079]">
                Tiền mặt hoặc tiết kiệm có thể dùng ngay khi dòng tiền bị hụt.
              </p>
            </div>

            <div className="mt-6 rounded-md bg-[#F5F2EB] border border-[#E4E0D5] px-4 py-3.5 text-[12px] leading-relaxed text-[#4E564F]">
              Nếu chưa có quỹ dự phòng, bạn có thể nhập 0đ. MoneyMind sẽ cảnh báo sớm khi số dư
              chạm ngưỡng an toàn.
            </div>
          </div>
        </section>
      </div>

      {/* Section 02 Banner */}
      <div className="mt-7 rounded-lg bg-[#173B2B] text-white px-6 py-3.5 flex flex-wrap items-center justify-between gap-3">
        <span className="text-[11.5px] font-semibold tracking-wider uppercase text-[#DCE6DF]">
          {hasExistingDebts
            ? `02 · KHOẢN VAY HIỆN TẠI (${debts.length} KHOẢN VAY)`
            : '02 · KHOẢN VAY HIỆN TẠI'}
        </span>
        <div className="flex items-baseline gap-2.5">
          <span className="text-[12.5px] text-[#DCE6DF]">Tổng nghĩa vụ trả nợ:</span>
          <span className="text-[16px] font-bold tabular-nums">
            {formatVndNumber(totalMonthlyDebt)}đ / tháng
          </span>
        </div>
      </div>

      {/* Toggle Card */}
      <section className="mt-4 bg-white border border-[#DFDFD7] rounded-lg px-6 py-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4 shadow-[0_1px_2px_rgba(23,59,43,0.03)]">
        <div>
          <h3 className="text-[14.5px] font-bold text-[#1B241E]">
            Hiện tại bạn có khoản vay / trả góp nào không? <span className="text-[#B9382C]">*</span>
          </h3>
          <p className="text-[12px] text-[#768079] mt-1">
            Bao gồm vay tiêu dùng, trả góp thẻ tín dụng, trả góp xe hoặc điện thoại.
          </p>
        </div>

        <div
          className="flex items-center gap-2.5 shrink-0"
          role="radiogroup"
          aria-label="Có khoản vay hay không"
        >
          <button
            type="button"
            role="radio"
            aria-checked={!hasExistingDebts}
            onClick={() =>
              onChangeForm((prev) => ({
                ...prev,
                hasExistingDebts: false,
              }))
            }
            className={[
              'inline-flex items-center justify-center gap-1.5 min-w-[116px] px-4 py-2.5 rounded-md text-[13px] font-semibold border transition-all cursor-pointer',
              !hasExistingDebts
                ? 'bg-[#DCE6DF]/80 border-[#173B2B] text-[#173B2B] ring-1 ring-[#173B2B]'
                : 'bg-white border-[#D6D7CF] text-[#4E564F] hover:border-[#9AA79E]',
            ].join(' ')}
          >
            {!hasExistingDebts ? <Check className="w-3.5 h-3.5" strokeWidth={2.75} /> : null}
            <span>Không có</span>
          </button>

          <button
            type="button"
            role="radio"
            aria-checked={hasExistingDebts}
            onClick={() => {
              onChangeForm((prev) => ({
                ...prev,
                hasExistingDebts: true,
                debts:
                  prev.debts.length > 0
                    ? prev.debts
                    : [
                        {
                          id: `debt-${Date.now()}`,
                          name: '',
                          monthlyPayment: null,
                          remainingMonths: null,
                          monthlyInterestPercentText: '',
                        },
                      ],
              }));
            }}
            className={[
              'inline-flex items-center justify-center gap-1.5 min-w-[132px] px-4 py-2.5 rounded-md text-[13px] font-semibold border transition-all cursor-pointer',
              hasExistingDebts
                ? 'bg-[#DCE6DF]/80 border-[#173B2B] text-[#173B2B] ring-1 ring-[#173B2B]'
                : 'bg-white border-[#D6D7CF] text-[#4E564F] hover:border-[#9AA79E]',
            ].join(' ')}
          >
            {hasExistingDebts ? <Check className="w-3.5 h-3.5" strokeWidth={2.75} /> : null}
            <span>Có khoản vay</span>
          </button>
        </div>
      </section>

      {/* Debt Cards */}
      {hasExistingDebts ? (
        <div className="mt-4 space-y-4">
          {debts.map((debt, idx) => {
            const rowErr = debtErrors[debt.id] ?? {};
            return (
              <section
                key={debt.id}
                className="bg-white border border-[#DFDFD7] rounded-lg px-6 py-5 shadow-[0_1px_2px_rgba(23,59,43,0.03)]"
              >
                <div className="flex items-center justify-between mb-4">
                  <h4 className="text-[14.5px] font-bold text-[#1B241E]">Khoản vay #{idx + 1}</h4>
                  <button
                    type="button"
                    onClick={() => handleRemoveDebt(debt.id)}
                    className="text-[12px] font-semibold text-[#B9382C] hover:text-[#96281E] cursor-pointer transition-colors"
                  >
                    Xóa khoản vay
                  </button>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-12 gap-4">
                  <div className="xl:col-span-4">
                    <label
                      htmlFor={`debt-name-${debt.id}`}
                      className="block text-[12px] font-semibold text-[#1B241E] mb-1.5"
                    >
                      Tên khoản vay <span className="text-[#B9382C]">*</span>
                    </label>
                    <UnitInput
                      id={`debt-name-${debt.id}`}
                      value={debt.name}
                      onChange={(val) => updateDebt(debt.id, { name: val })}
                      inputMode="text"
                      error={rowErr.name}
                    />
                  </div>

                  <div className="xl:col-span-3">
                    <label
                      htmlFor={`debt-monthly-${debt.id}`}
                      className="block text-[12px] font-semibold text-[#1B241E] mb-1.5"
                    >
                      Trả góp hàng tháng <span className="text-[#B9382C]">*</span>
                    </label>
                    <UnitInput
                      id={`debt-monthly-${debt.id}`}
                      value={debt.monthlyPayment !== null ? formatVndNumber(debt.monthlyPayment) : ''}
                      onChange={(raw) =>
                        updateDebt(debt.id, { monthlyPayment: parseVndInput(raw) })
                      }
                      unit="đ/tháng"
                      error={rowErr.monthlyPayment}
                    />
                  </div>

                  <div className="xl:col-span-2">
                    <label
                      htmlFor={`debt-months-${debt.id}`}
                      className="block text-[12px] font-semibold text-[#1B241E] mb-1.5"
                    >
                      Số tháng còn lại <span className="text-[#B9382C]">*</span>
                    </label>
                    <UnitInput
                      id={`debt-months-${debt.id}`}
                      value={debt.remainingMonths !== null ? String(debt.remainingMonths) : ''}
                      onChange={(raw) => {
                        const digits = raw.replace(/\D/g, '');
                        const val = digits ? Number.parseInt(digits, 10) : null;
                        updateDebt(debt.id, { remainingMonths: val });
                      }}
                      unit="tháng"
                      error={rowErr.remainingMonths}
                    />
                  </div>

                  <div className="xl:col-span-3">
                    <label
                      htmlFor={`debt-interest-${debt.id}`}
                      className="block text-[12px] font-semibold text-[#1B241E] mb-1.5"
                    >
                      Lãi suất / tháng <span className="text-[#B9382C]">*</span>
                    </label>
                    <UnitInput
                      id={`debt-interest-${debt.id}`}
                      value={debt.monthlyInterestPercentText}
                      onChange={(raw) => {
                        const cleaned = raw.replace(/[^\d.,]/g, '');
                        updateDebt(debt.id, { monthlyInterestPercentText: cleaned });
                      }}
                      unit="%/tháng"
                      inputMode="decimal"
                      error={rowErr.interest}
                    />
                  </div>
                </div>
              </section>
            );
          })}

          <div>
            <button
              type="button"
              onClick={handleAddDebt}
              className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-md bg-white border border-[#BFC9C2] hover:border-[#173B2B] text-[#173B2B] text-[13px] font-semibold transition-colors cursor-pointer"
            >
              <Plus className="w-4 h-4" />
              <span>Thêm khoản vay</span>
            </button>
          </div>
        </div>
      ) : null}

      {/* Footer Action */}
      <div className="mt-8 pt-4 flex justify-end">
        <button
          type="button"
          onClick={handleSubmit}
          className="inline-flex items-center gap-2 px-7 py-3 rounded-md bg-[#173B2B] hover:bg-[#102B1F] text-white text-[13.5px] font-semibold transition-colors cursor-pointer shadow-sm"
        >
          <span>Bắt đầu trao đổi với AI</span>
          <ArrowRight className="w-4 h-4" />
        </button>
      </div>
    </div>
  );
}

import { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, Loader2, RefreshCw } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { generateGuideSync, streamGuide } from '../api/client';
import type { Layer2Output, RiskLevel, SessionResponse, TimelineRow } from '../types/finance';
import { formatDecimalVi, formatMillionShort, formatPercent, formatVndNumber } from '../utils/format';
import { CashflowChart } from './CashflowChart';

interface Step3AnalysisProps {
  session: SessionResponse;
  onUpdateMarkdown: (markdown: string) => void;
  onBackToChat: () => void;
  onRestartAll: () => void;
}

function getRiskBadge(risk: RiskLevel): { label: string; bg: string; text: string } {
  switch (risk) {
    case 'AN_TOAN':
      return { label: 'AN TOÀN', bg: 'bg-[#173B2B]', text: 'text-white' };
    case 'CAN_LUU_Y':
      return { label: 'CẦN LƯU Ý', bg: 'bg-[#B45309]', text: 'text-white' };
    case 'CAN_DIEU_CHINH':
      return { label: 'CẦN ĐIỀU CHỈNH', bg: 'bg-[#B9382C]', text: 'text-white' };
  }
}

function formatDtiRiskLabel(dti: number): { text: string; className: string } {
  if (dti <= 0) {
    return { text: '0,0% · Hết nợ', className: 'text-[#1B241E]' };
  }
  if (dti > 0.4) {
    return { text: `${formatPercent(dti)} · Cao`, className: 'text-[#B9382C] font-semibold' };
  }
  if (dti >= 0.3) {
    return { text: `${formatPercent(dti)} · Lưu ý`, className: 'text-[#B45309] font-semibold' };
  }
  return { text: `${formatPercent(dti)} · An toàn`, className: 'text-[#173B2B] font-semibold' };
}

function buildImmediatePriorities(l2: Layer2Output): { title: string; detail: string }[] {
  const items: { title: string; detail: string }[] = [];
  const { summary, timeline, what_if_scenarios, expense_health_ratios } = l2;

  const oneOffMonth = timeline.find((r) => r.one_off_outflow > 0);
  if (oneOffMonth) {
    items.push({
      title: `1. Hoãn hoặc chia nhỏ chi đột xuất ${formatMillionShort(oneOffMonth.one_off_outflow)}`,
      detail: `Giảm áp lực dòng tiền tại ${oneOffMonth.month} (đỉnh DTI ${formatPercent(summary.peak_dti)}).`,
    });
  } else if (summary.dti_status !== 'SAFE') {
    const bestAlt = what_if_scenarios[0];
    items.push({
      title: '1. Giảm áp lực trả góp hàng tháng',
      detail: bestAlt
        ? `Cân nhắc "${bestAlt.label}" để đưa đỉnh DTI về ${formatPercent(bestAlt.peak_dti)}.`
        : 'Giãn kỳ hạn trả góp hoặc tăng trả trước để kéo DTI dưới 40%.',
    });
  }

  if (summary.lowest_reserve < 0 || summary.runway_status !== 'SAFE') {
    items.push({
      title: `${items.length + 1}. Bù quỹ dự phòng lên 3–6 tháng`,
      detail:
        summary.lowest_reserve < 0
          ? `Tránh cạn quỹ (${formatMillionShort(summary.lowest_reserve)} tại ${summary.lowest_reserve_month}) trước khi vay.`
          : `Runway thấp nhất còn ${formatDecimalVi(summary.lowest_runway_months)} tháng tại ${summary.lowest_reserve_month}.`,
    });
  }

  if (
    expense_health_ratios.category_flags.length > 0 ||
    summary.savings_rate_status !== 'SAFE'
  ) {
    items.push({
      title: `${items.length + 1}. Rà soát nhóm Wants & chi biến đổi`,
      detail: 'Cắt giảm đăng ký định kỳ không cần thiết và tối ưu ngân sách ăn uống.',
    });
  }

  if (items.length === 0) {
    items.push({
      title: '1. Duy trì kỷ luật dòng tiền hiện tại',
      detail: `Tỷ lệ tiết kiệm trung bình đạt ${formatPercent(summary.avg_savings_rate)}, quỹ dự phòng ổn định.`,
    });
  }

  return items.slice(0, 3);
}

export function Step3Analysis({
  session,
  onUpdateMarkdown,
  onBackToChat,
  onRestartAll,
}: Step3AnalysisProps) {
  const [tableMode, setTableMode] = useState<'compact' | 'full'>('compact');
  const [streamedMarkdown, setStreamedMarkdown] = useState<string>('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamError, setStreamError] = useState<string | null>(null);
  const startedForSessionRef = useRef<string | null>(null);

  const markdown = session.layer3_markdown ?? streamedMarkdown;

  const startStreaming = async (signal?: AbortSignal) => {
    setStreamError(null);
    setIsStreaming(true);
    let accumulated = '';
    setStreamedMarkdown('');

    try {
      await streamGuide(
        session.session_id,
        {
          onToken: (token) => {
            accumulated += token;
            setStreamedMarkdown(accumulated);
          },
          onDone: () => {
            setIsStreaming(false);
            onUpdateMarkdown(accumulated);
          },
          onError: (msg) => {
            setStreamError(msg);
            setIsStreaming(false);
          },
        },
        signal,
      );
    } catch (err) {
      if (signal?.aborted) return;
      try {
        const res = await generateGuideSync(session.session_id);
        const md = res.layer3_markdown ?? '';
        setStreamedMarkdown(md);
        onUpdateMarkdown(md);
      } catch (fallbackErr) {
        setStreamError(
          fallbackErr instanceof Error
            ? fallbackErr.message
            : err instanceof Error
              ? err.message
              : 'Không thể tạo báo cáo tư vấn.',
        );
      } finally {
        setIsStreaming(false);
      }
    }
  };

  useEffect(() => {
    if (session.layer3_markdown) return;
    if (startedForSessionRef.current === session.session_id) return;
    startedForSessionRef.current = session.session_id;

    void startStreaming();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [session.session_id, session.layer3_markdown]);

  const l2 = session.layer2_output;

  const minCashflowRow: TimelineRow | null = useMemo(() => {
    if (!l2 || l2.timeline.length === 0) return null;
    return l2.timeline.reduce(
      (minRow, row) => (row.net_cashflow < minRow.net_cashflow ? row : minRow),
      l2.timeline[0],
    );
  }, [l2]);

  const priorities = useMemo(() => (l2 ? buildImmediatePriorities(l2) : []), [l2]);

  if (!l2) {
    return (
      <div className="py-16 text-center text-[14px] text-[#667069]">
        Chưa có dữ liệu mô phỏng Layer 2. Vui lòng quay lại bước trao đổi với AI.
      </div>
    );
  }

  const riskBadge = getRiskBadge(l2.summary.risk_level);
  const firstDepletedMonth = l2.timeline.find((r) => r.closing_reserve <= 0)?.month;

  const headlineParts: string[] = [];
  if (l2.summary.peak_dti_months) {
    headlineParts.push(`Áp lực nợ ${l2.summary.dti_status === 'HIGH_RISK' ? 'cao' : 'lưu ý'} ${l2.summary.peak_dti_months.replace(' đến ', ' → ')}`);
  }
  if (firstDepletedMonth) {
    headlineParts.push(`Cạn quỹ từ ${firstDepletedMonth}`);
  } else if (l2.summary.negative_cashflow_months.length > 0) {
    headlineParts.push(`Âm dòng tiền ${l2.summary.negative_cashflow_months.length} tháng`);
  }
  const summaryHeadline =
    headlineParts.length > 0 ? headlineParts.join(' · ') : 'Dòng tiền ổn định trong 12 tháng tới';

  return (
    <div className="flex flex-col min-h-[calc(100vh-4rem)] pb-10">
      {/* Header */}
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-2 pb-4 border-b border-[#C6CDC8]">
        <div>
          <h2 className="text-[24px] sm:text-[26px] font-bold text-[#173B2B] tracking-tight">
            Kết quả mô phỏng 12 tháng
          </h2>
          <p className="text-[13px] text-[#667069] mt-1 tabular-nums">
            Thu nhập {l2.assumptions.income_type === 'net' ? 'ròng' : 'gộp'}{' '}
            {formatVndNumber(l2.assumptions.income_monthly)}đ/tháng · Quỹ dự phòng{' '}
            {formatVndNumber(l2.assumptions.initial_reserve)}đ · Lạm phát{' '}
            {(l2.assumptions.inflation_annual * 100).toFixed(1).replace('.', ',')}%/năm
          </p>
        </div>
        <span className="text-[11px] font-semibold tracking-wider uppercase text-[#4B584F] shrink-0">
          BƯỚC 3 / 3 · PHÂN TÍCH &amp; ĐỀ XUẤT
        </span>
      </header>

      {/* Top Row: KPI Summary + Immediate Priorities */}
      <div className="mt-6 grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left: Risk & 2x2 KPIs */}
        <section className="lg:col-span-7 bg-white border border-[#DFDFD7] rounded-lg p-5 shadow-[0_1px_2px_rgba(23,59,43,0.03)]">
          <div className="flex flex-wrap items-center gap-3 pb-4 border-b border-[#EFECE4]">
            <span
              className={`px-2.5 py-1 rounded text-[11px] font-bold tracking-wide ${riskBadge.bg} ${riskBadge.text}`}
            >
              {riskBadge.label}
            </span>
            <span className="text-[14px] font-bold text-[#1B241E]">{summaryHeadline}</span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 divide-y sm:divide-y-0 sm:divide-x divide-[#EFECE4] mt-4">
            <div className="pb-4 sm:pr-5 space-y-5">
              <div>
                <div className="text-[10.5px] font-semibold tracking-wider uppercase text-[#768079]">
                  ĐỈNH DTI (NỢ / THU NHẬP)
                </div>
                <div
                  className={`text-[24px] font-bold tabular-nums mt-0.5 ${
                    l2.summary.dti_status === 'HIGH_RISK'
                      ? 'text-[#B9382C]'
                      : l2.summary.dti_status === 'WATCH'
                        ? 'text-[#B45309]'
                        : 'text-[#173B2B]'
                  }`}
                >
                  {formatPercent(l2.summary.peak_dti)}
                </div>
                <div className="text-[11.5px] text-[#768079]">
                  {l2.summary.peak_dti_months || 'Không có nợ'} · Ngưỡng an toàn 40%
                </div>
              </div>

              <div className="pt-4 border-t border-[#EFECE4]">
                <div className="text-[10.5px] font-semibold tracking-wider uppercase text-[#768079]">
                  QUỸ DỰ PHÒNG THẤP NHẤT
                </div>
                <div
                  className={`text-[24px] font-bold tabular-nums mt-0.5 ${
                    l2.summary.lowest_reserve <= 0 ? 'text-[#B9382C]' : 'text-[#173B2B]'
                  }`}
                >
                  {formatVndNumber(l2.summary.lowest_reserve)}đ
                </div>
                <div className="text-[11.5px] text-[#768079] tabular-nums">
                  Tại {l2.summary.lowest_reserve_month} · Khởi điểm{' '}
                  {formatVndNumber(l2.assumptions.initial_reserve)}đ
                </div>
              </div>
            </div>

            <div className="pt-4 sm:pt-0 sm:pl-5 space-y-5">
              <div>
                <div className="text-[10.5px] font-semibold tracking-wider uppercase text-[#768079]">
                  DÒNG TIỀN RÒNG THẤP NHẤT
                </div>
                <div
                  className={`text-[24px] font-bold tabular-nums mt-0.5 ${
                    (minCashflowRow?.net_cashflow ?? 0) < 0 ? 'text-[#B9382C]' : 'text-[#173B2B]'
                  }`}
                >
                  {formatVndNumber(minCashflowRow?.net_cashflow ?? 0)}đ
                </div>
                <div className="text-[11.5px] text-[#768079]">
                  Tại {minCashflowRow?.month ?? 'T+1'} ·{' '}
                  {l2.summary.negative_cashflow_months.length > 0
                    ? `Âm ${l2.summary.negative_cashflow_months.length} tháng`
                    : 'Dương cả 12 tháng'}
                </div>
              </div>

              <div className="pt-4 border-t border-[#EFECE4]">
                <div className="text-[10.5px] font-semibold tracking-wider uppercase text-[#768079]">
                  RUNWAY TỐI THIỂU
                </div>
                <div
                  className={`text-[24px] font-bold tabular-nums mt-0.5 ${
                    l2.summary.runway_status === 'HIGH_RISK'
                      ? 'text-[#B9382C]'
                      : l2.summary.runway_status === 'WATCH'
                        ? 'text-[#B45309]'
                        : 'text-[#173B2B]'
                  }`}
                >
                  {formatDecimalVi(l2.summary.lowest_runway_months)} tháng
                </div>
                <div className="text-[11.5px] text-[#768079] tabular-nums">
                  Khởi điểm {formatDecimalVi(l2.summary.initial_runway_months)} tháng ·{' '}
                  {l2.summary.triggered_flags.length} cảnh báo
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Right: Immediate Action Priorities */}
        <section className="lg:col-span-5 rounded-lg bg-[#E8F0EA] border border-[#173B2B] p-5 flex flex-col justify-between">
          <div>
            <h3 className="text-[15px] font-bold text-[#173B2B] mb-3.5">Ưu tiên hành động ngay</h3>
            <div className="space-y-3 text-[12.5px]">
              {priorities.map((item) => (
                <div key={item.title}>
                  <div className="font-bold text-[#173B2B]">{item.title}</div>
                  <p className="text-[#3C4B41] mt-0.5 leading-snug">{item.detail}</p>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-4 pt-3 border-t border-[#C4D3C8] text-[11px] font-semibold text-[#173B2B]">
            Nguồn: Đề xuất cá nhân hóa từ MoneyMind AI
          </div>
        </section>
      </div>

      {/* 12-Month Cashflow Chart */}
      <section className="mt-6">
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
          <h3 className="text-[15px] font-bold text-[#173B2B]">Diễn biến dòng tiền 12 tháng</h3>
          <span className="text-[11.5px] text-[#667069]">
            Biểu đồ trực quan đi kèm bảng số liệu chi tiết
          </span>
        </div>

        <div className="bg-white border border-[#DFDFD7] rounded-lg p-5 shadow-[0_1px_2px_rgba(23,59,43,0.03)]">
          <CashflowChart timeline={l2.timeline} />
        </div>
      </section>

      {/* Monthly Details Table */}
      <section className="mt-6 bg-white border border-[#DFDFD7] rounded-lg overflow-hidden shadow-[0_1px_2px_rgba(23,59,43,0.03)]">
        <div className="px-5 py-4 flex flex-wrap items-center justify-between gap-3 border-b border-[#EFECE4]">
          <h3 className="text-[15px] font-bold text-[#173B2B]">
            {tableMode === 'compact'
              ? 'Chi tiết từng tháng (6 cột chính)'
              : 'Chi tiết từng tháng (13 cột đầy đủ)'}
          </h3>

          <div className="inline-flex rounded-md border border-[#CFD2C9] overflow-hidden text-[12px] font-semibold">
            <button
              type="button"
              onClick={() => setTableMode('compact')}
              className={[
                'px-3.5 py-1.5 transition-colors cursor-pointer',
                tableMode === 'compact'
                  ? 'bg-[#DCE6DF] text-[#173B2B]'
                  : 'bg-white text-[#5C675F] hover:bg-[#FAF8F3]',
              ].join(' ')}
            >
              Thu gọn (6 cột)
            </button>
            <button
              type="button"
              onClick={() => setTableMode('full')}
              className={[
                'px-3.5 py-1.5 border-l border-[#CFD2C9] transition-colors cursor-pointer',
                tableMode === 'full'
                  ? 'bg-[#DCE6DF] text-[#173B2B]'
                  : 'bg-white text-[#5C675F] hover:bg-[#FAF8F3]',
              ].join(' ')}
            >
              Chi tiết đầy đủ (13 cột)
            </button>
          </div>
        </div>

        <div className="overflow-x-auto">
          {tableMode === 'compact' ? (
            <table className="w-full text-[12.5px] tabular-nums">
              <thead>
                <tr className="bg-[#FAF8F3] border-b border-[#E6E5DD] text-[10.5px] font-semibold uppercase tracking-wider text-[#667069]">
                  <th className="text-left px-5 py-3">THÁNG</th>
                  <th className="text-right px-4 py-3">THU NHẬP RÒNG</th>
                  <th className="text-right px-4 py-3">TỔNG CHI &amp; NỢ</th>
                  <th className="text-right px-4 py-3">DÒNG TIỀN RÒNG</th>
                  <th className="text-right px-4 py-3">DỰ PHÒNG CUỐI KỲ</th>
                  <th className="text-right px-5 py-3">DTI · RỦI RO</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F0EDE5]">
                {l2.timeline.map((row) => {
                  const totalOutflow =
                    row.fixed_cost_inflated +
                    row.variable_cost_inflated +
                    row.existing_debt +
                    row.new_installment +
                    row.one_off_outflow;
                  const dtiLabel = formatDtiRiskLabel(row.dti);

                  return (
                    <tr key={row.month} className="hover:bg-[#FAF8F3]/70">
                      <td className="px-5 py-2.5 font-bold text-[#1B241E]">{row.month}</td>
                      <td className="px-4 py-2.5 text-right">{formatVndNumber(row.income)}đ</td>
                      <td className="px-4 py-2.5 text-right">{formatVndNumber(totalOutflow)}đ</td>
                      <td
                        className={`px-4 py-2.5 text-right font-medium ${
                          row.net_cashflow < 0 ? 'text-[#B9382C]' : 'text-[#173B2B]'
                        }`}
                      >
                        {formatVndNumber(row.net_cashflow)}đ
                      </td>
                      <td
                        className={`px-4 py-2.5 text-right font-semibold ${
                          row.closing_reserve < 0 ? 'text-[#B9382C]' : 'text-[#1B241E]'
                        }`}
                      >
                        {formatVndNumber(row.closing_reserve)}đ
                      </td>
                      <td className={`px-5 py-2.5 text-right ${dtiLabel.className}`}>
                        {dtiLabel.text}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          ) : (
            <table className="w-full text-[12px] tabular-nums">
              <thead>
                <tr className="bg-[#FAF8F3] border-b border-[#E6E5DD] text-[10px] font-semibold uppercase tracking-wider text-[#667069]">
                  <th className="text-left px-4 py-3 whitespace-nowrap">Tháng</th>
                  <th className="text-right px-3 py-3 whitespace-nowrap">Thu nhập ròng</th>
                  <th className="text-right px-3 py-3 whitespace-nowrap">Chi cố định</th>
                  <th className="text-right px-3 py-3 whitespace-nowrap">Chi biến đổi</th>
                  <th className="text-right px-3 py-3 whitespace-nowrap">Nợ hiện tại</th>
                  <th className="text-right px-3 py-3 whitespace-nowrap">Trả góp mới</th>
                  <th className="text-right px-3 py-3 whitespace-nowrap">Chi đột xuất</th>
                  <th className="text-right px-3 py-3 whitespace-nowrap">Dòng tiền ròng</th>
                  <th className="text-right px-3 py-3 whitespace-nowrap">Tiết kiệm</th>
                  <th className="text-right px-3 py-3 whitespace-nowrap">Dự phòng đầu</th>
                  <th className="text-right px-3 py-3 whitespace-nowrap">Dự phòng cuối</th>
                  <th className="text-right px-3 py-3 whitespace-nowrap">DTI</th>
                  <th className="text-right px-4 py-3 whitespace-nowrap">Runway</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#F0EDE5]">
                {l2.timeline.map((row) => (
                  <tr key={row.month} className="hover:bg-[#FAF8F3]/70">
                    <td className="px-4 py-2.5 font-bold text-[#1B241E]">{row.month}</td>
                    <td className="px-3 py-2.5 text-right">{formatVndNumber(row.income)}</td>
                    <td className="px-3 py-2.5 text-right">
                      {formatVndNumber(row.fixed_cost_inflated)}
                    </td>
                    <td className="px-3 py-2.5 text-right">
                      {formatVndNumber(row.variable_cost_inflated)}
                    </td>
                    <td className="px-3 py-2.5 text-right">{formatVndNumber(row.existing_debt)}</td>
                    <td className="px-3 py-2.5 text-right">
                      {formatVndNumber(row.new_installment)}
                    </td>
                    <td className="px-3 py-2.5 text-right">
                      {formatVndNumber(row.one_off_outflow)}
                    </td>
                    <td
                      className={`px-3 py-2.5 text-right font-medium ${
                        row.net_cashflow < 0 ? 'text-[#B9382C]' : 'text-[#173B2B]'
                      }`}
                    >
                      {formatVndNumber(row.net_cashflow)}
                    </td>
                    <td className="px-3 py-2.5 text-right">{formatPercent(row.savings_rate)}</td>
                    <td className="px-3 py-2.5 text-right">
                      {formatVndNumber(row.opening_reserve)}
                    </td>
                    <td
                      className={`px-3 py-2.5 text-right font-semibold ${
                        row.closing_reserve < 0 ? 'text-[#B9382C]' : 'text-[#1B241E]'
                      }`}
                    >
                      {formatVndNumber(row.closing_reserve)}
                    </td>
                    <td className="px-3 py-2.5 text-right">{formatPercent(row.dti)}</td>
                    <td className="px-4 py-2.5 text-right">
                      {formatDecimalVi(row.emergency_fund_coverage_months)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </section>

      {/* What-If Scenario Comparison */}
      {l2.what_if_scenarios.length > 0 ? (
        <section className="mt-7">
          <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
            <h3 className="text-[15px] font-bold text-[#173B2B]">So sánh kịch bản thay thế</h3>
            <span className="text-[11.5px] text-[#667069]">
              Đặt cạnh nhau để quyết định phương án ít áp lực hơn
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Baseline scenario card */}
            <div className="bg-white border border-[#DFDFD7] rounded-lg p-5">
              <div className="flex items-center justify-between gap-2 mb-2.5">
                <h4 className="text-[14px] font-bold text-[#1B241E]">Kịch bản gốc</h4>
                <span
                  className={`text-[11px] font-bold tracking-wide ${
                    l2.summary.risk_level === 'CAN_DIEU_CHINH'
                      ? 'text-[#B9382C]'
                      : l2.summary.risk_level === 'CAN_LUU_Y'
                        ? 'text-[#B45309]'
                        : 'text-[#173B2B]'
                  }`}
                >
                  {riskBadge.label}
                </span>
              </div>
              <div className="text-[12.5px] text-[#4E564F] space-y-1 tabular-nums">
                <div>
                  Đỉnh DTI: {formatPercent(l2.summary.peak_dti)} · Dòng tiền thấp nhất:{' '}
                  {formatVndNumber(minCashflowRow?.net_cashflow ?? 0)}đ
                </div>
                <div>
                  Quỹ thấp nhất: {formatVndNumber(l2.summary.lowest_reserve)}đ (
                  {l2.summary.lowest_reserve_month}) · Runway:{' '}
                  {formatDecimalVi(l2.summary.lowest_runway_months)} tháng
                </div>
              </div>
            </div>

            {/* Alternative What-if cards */}
            {l2.what_if_scenarios.map((sc) => {
              const improvesDti = sc.peak_dti < l2.summary.peak_dti;
              return (
                <div
                  key={sc.id}
                  className="rounded-lg bg-[#E8F0EA] border border-[#173B2B] p-5"
                >
                  <div className="flex items-center justify-between gap-2 mb-2.5">
                    <h4 className="text-[14px] font-bold text-[#173B2B]">{sc.label}</h4>
                    <span className="text-[11px] font-bold tracking-wide text-[#173B2B]">
                      {improvesDti ? 'GIẢM ÁP LỰC' : getRiskBadge(sc.risk_level).label}
                    </span>
                  </div>
                  <div className="text-[12.5px] text-[#2B3B31] space-y-1 tabular-nums">
                    <div>
                      Đỉnh DTI: {formatPercent(sc.peak_dti)} · Dòng tiền thấp nhất:{' '}
                      {formatVndNumber(sc.min_net_cashflow)}đ
                    </div>
                    <div>
                      Quỹ thấp nhất: {formatVndNumber(sc.lowest_reserve)}đ (
                      {sc.lowest_reserve_month}) · Runway:{' '}
                      {formatDecimalVi(sc.lowest_runway_months)} tháng
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      ) : null}

      {/* Layer 3 Streaming Coaching Report */}
      <section className="mt-7 bg-white border border-[#DFDFD7] rounded-lg p-6 shadow-[0_1px_2px_rgba(23,59,43,0.03)]">
        <div className="flex items-center justify-between gap-3 pb-3 mb-4 border-b border-[#EFECE4]">
          <div className="flex items-center gap-2.5">
            <h3 className="text-[15px] font-bold text-[#173B2B]">
              Phân tích &amp; Khuyến nghị chi tiết từ MoneyMind AI
            </h3>
            {isStreaming ? (
              <span className="inline-flex items-center gap-1.5 text-[11.5px] font-semibold text-[#173B2B] bg-[#DCE6DF] px-2.5 py-0.5 rounded-full">
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                Đang viết báo cáo...
              </span>
            ) : null}
          </div>

          {!isStreaming && streamError ? (
            <button
              type="button"
              onClick={() => void startStreaming()}
              className="inline-flex items-center gap-1.5 text-[12.5px] font-semibold text-[#173B2B] hover:underline cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Thử lại
            </button>
          ) : null}
        </div>

        {streamError ? (
          <div className="rounded-md bg-[#FDF1EF] border border-[#F2C9C2] px-4 py-3 text-[13px] text-[#B9382C] mb-4">
            {streamError}
          </div>
        ) : null}

        {markdown ? (
          <div className="mm-markdown overflow-x-auto text-[13.5px]">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{markdown}</ReactMarkdown>
          </div>
        ) : isStreaming ? (
          <div className="py-10 text-center text-[13px] text-[#667069]">
            Đang tổng hợp phân tích 5 phần và hướng dẫn hành động cá nhân hóa...
          </div>
        ) : null}
      </section>

      {/* Footer Navigation */}
      <div className="mt-8 pt-4 flex items-center justify-between gap-4">
        <button
          type="button"
          onClick={onBackToChat}
          className="inline-flex items-center gap-2 px-6 py-3 rounded-md bg-white border border-[#CFD2C9] hover:border-[#173B2B] text-[#173B2B] text-[13.5px] font-semibold transition-colors cursor-pointer"
        >
          <ArrowLeft className="w-4 h-4" />
          <span>Quay lại trao đổi với AI</span>
        </button>

        <button
          type="button"
          onClick={onRestartAll}
          className="inline-flex items-center gap-2 px-7 py-3 rounded-md bg-[#173B2B] hover:bg-[#102B1F] text-white text-[13.5px] font-semibold transition-colors cursor-pointer shadow-sm"
        >
          <span>Thử kịch bản mới</span>
        </button>
      </div>
    </div>
  );
}

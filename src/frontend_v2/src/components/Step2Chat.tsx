import { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowRight, Check, Loader2 } from 'lucide-react';
import { sendSessionMessage, startSession } from '../api/client';
import type { ChatMessage, Layer1Output, SessionResponse, UserContextPayload } from '../types/finance';
import { formatMillionShort, formatVndNumber } from '../utils/format';

interface Step2ChatProps {
  userContext: UserContextPayload;
  session: SessionResponse | null;
  messages: ChatMessage[];
  onUpdateSession: (session: SessionResponse) => void;
  onAppendMessage: (msg: ChatMessage) => void;
  onEditBaseline: () => void;
  onProceedToAnalysis: () => void;
}

function buildHousingLabel(status: Layer1Output['expense_breakdown']['housing_status']): string {
  if (status === 'renting') return 'Ở trọ';
  if (status === 'own_home') return 'Nhà riêng';
  if (status === 'with_family') return 'Ở cùng gia đình';
  return 'Chưa xác định';
}

function detectQuickReplies(text: string): string[] {
  const lower = text.toLowerCase();
  if (lower.includes('ở trọ') || lower.includes('nhà riêng') || lower.includes('gia đình')) {
    return ['Ở trọ', 'Nhà riêng', 'Ở cùng gia đình'];
  }
  return [];
}

export function Step2Chat({
  userContext,
  session,
  messages,
  onUpdateSession,
  onAppendMessage,
  onEditBaseline,
  onProceedToAnalysis,
}: Step2ChatProps) {
  const [input, setInput] = useState('');
  const [isSending, setIsSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  const totalDebtMonthly = useMemo(
    () => userContext.existing_debts.reduce((s, d) => s + d.required_monthly, 0),
    [userContext.existing_debts],
  );

  const isReadyForGuide =
    session?.status === 'ready_for_guide' || session?.status === 'completed';

  const initialGreeting = useMemo(() => {
    const inc = formatMillionShort(userContext.baseline_cashflow.required_income_monthly);
    const res = formatMillionShort(userContext.baseline_cashflow.required_initial_reserve);
    const debtText =
      userContext.existing_debts.length > 0
        ? `${userContext.existing_debts.length} khoản vay`
        : 'chưa có khoản vay';
    return `Mình đã nhận hồ sơ nền (thu nhập ${inc}/tháng, dự phòng ${res}, ${debtText}).\nBạn đang dự định mua món gì hoặc vay khoản nào trong thời gian tới?`;
  }, [userContext]);

  const allMessages: ChatMessage[] = useMemo(
    () => [
      {
        id: 'greeting-0',
        role: 'assistant',
        content: initialGreeting,
      },
      ...messages,
    ],
    [initialGreeting, messages],
  );

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [allMessages.length, isSending, isReadyForGuide]);

  const handleSend = async (e?: React.FormEvent) => {
    e?.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || isSending || isReadyForGuide) return;

    setError(null);
    setInput('');

    onAppendMessage({
      id: `u-${Date.now()}`,
      role: 'user',
      content: trimmed,
    });

    setIsSending(true);
    try {
      const resp = session
        ? await sendSessionMessage(session.session_id, trimmed)
        : await startSession(userContext, trimmed);

      onUpdateSession(resp);

      if (resp.status === 'collecting_info' && resp.reply) {
        onAppendMessage({
          id: `a-${Date.now()}`,
          role: 'assistant',
          content: resp.reply,
          quickReplies: detectQuickReplies(resp.reply),
        });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Không thể kết nối tới máy chủ AI.');
    } finally {
      setIsSending(false);
    }
  };

  const l1 = session?.layer1_output ?? null;
  const purchase = l1?.new_purchase;
  const expenses = l1?.expense_breakdown;
  const oneOffs = l1?.one_off_events ?? [];
  const household = l1?.household_context;

  const livingOther = useMemo(() => {
    if (!expenses) return 0;
    const sumDetailed =
      (expenses.food ?? 0) +
      (expenses.restaurants ?? 0) +
      (expenses.entertainment ?? 0) +
      (expenses.healthcare ?? 0) +
      (expenses.transportation?.required_total ?? 0);
    if (sumDetailed > 0) return sumDetailed;
    return expenses.variable_expenses_total ?? 0;
  }, [expenses]);

  return (
    <div className="flex flex-col min-h-[calc(100vh-4rem)] pb-8">
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-2 pb-4 border-b border-[#C6CDC8]">
        <div>
          <h2 className="text-[24px] sm:text-[26px] font-bold text-[#173B2B] tracking-tight">
            Trao đổi kế hoạch mua sắm
          </h2>
          <p className="text-[13.5px] text-[#667069] mt-1">
            Kể cho MoneyMind món đồ hoặc khoản vay bạn đang cân nhắc — AI sẽ hỏi thêm vài chi tiết
            còn thiếu.
          </p>
        </div>
        <span className="text-[11px] font-semibold tracking-wider uppercase text-[#4B584F] shrink-0">
          BƯỚC 2 / 3 · THU THẬP THÔNG TIN
        </span>
      </header>

      <div className="mt-6 grid grid-cols-1 lg:grid-cols-12 gap-5 items-start flex-1">
        {/* Left Chat Panel */}
        <section className="lg:col-span-8 bg-white border border-[#DFDFD7] rounded-lg flex flex-col overflow-hidden shadow-[0_1px_2px_rgba(23,59,43,0.03)]">
          <div className="p-5 sm:p-6 space-y-5 overflow-y-auto max-h-[560px] min-h-[400px]">
            {allMessages.map((msg) => {
              const isUser = msg.role === 'user';
              return (
                <div key={msg.id} className={isUser ? 'flex flex-col items-end' : 'flex flex-col items-start'}>
                  <span className="text-[11px] text-[#768079] mb-1.5">
                    {isUser ? 'Bạn' : 'MoneyMind AI'}
                  </span>
                  <div
                    className={[
                      'max-w-[85%] rounded-md px-4 py-3 text-[13.5px] leading-relaxed whitespace-pre-wrap',
                      isUser
                        ? 'bg-[#DCE6DF]/85 text-[#1B241E]'
                        : 'bg-[#F3F1EC] text-[#1B241E]',
                    ].join(' ')}
                  >
                    {msg.content}
                  </div>

                  {!isUser && !isReadyForGuide && msg.quickReplies && msg.quickReplies.length > 0 ? (
                    <div className="flex flex-wrap gap-2 mt-2.5">
                      {msg.quickReplies.map((chip) => (
                        <button
                          key={chip}
                          type="button"
                          onClick={() =>
                            setInput((prev) => (prev.trim() ? `${prev.trim()}, ${chip}` : chip))
                          }
                          className="px-4 py-1.5 rounded bg-white border border-[#D4D6CE] hover:border-[#173B2B] text-[12.5px] font-medium text-[#1B241E] transition-colors cursor-pointer"
                        >
                          {chip}
                        </button>
                      ))}
                    </div>
                  ) : null}
                </div>
              );
            })}

            {isSending ? (
              <div className="flex items-center gap-2 text-[13px] text-[#667069]">
                <Loader2 className="w-4 h-4 animate-spin text-[#173B2B]" />
                <span>MoneyMind AI đang phản hồi...</span>
              </div>
            ) : null}

            {/* Completion Card */}
            {isReadyForGuide ? (
              <div className="mt-4 rounded-md bg-[#FAF8F3] border border-[#C6D2C9] p-5">
                <div className="flex items-center gap-2 text-[14.5px] font-bold text-[#173B2B]">
                  <Check className="w-4 h-4" strokeWidth={2.75} />
                  <span>Đã đủ thông tin để mô phỏng 12 tháng</span>
                </div>
                <p className="text-[12.5px] text-[#5B655E] mt-1.5 leading-relaxed">
                  MoneyMind đã tổng hợp thu nhập,{' '}
                  {userContext.existing_debts.length > 0
                    ? `${userContext.existing_debts.length} khoản vay hiện tại`
                    : 'tình trạng nợ'}
                  , chi phí sinh hoạt và kế hoạch mua{' '}
                  <strong className="text-[#173B2B]">{purchase?.name ?? 'sản phẩm mới'}</strong>.
                  Sẵn sàng xem kịch bản dòng tiền và đề xuất từ AI.
                </p>
                <button
                  type="button"
                  onClick={onProceedToAnalysis}
                  className="mt-4 inline-flex items-center gap-2 px-5 py-2.5 rounded-md bg-[#173B2B] hover:bg-[#102B1F] text-white text-[13px] font-semibold transition-colors cursor-pointer"
                >
                  <span>Xem phân tích 12 tháng</span>
                  <ArrowRight className="w-4 h-4" />
                </button>
              </div>
            ) : null}

            <div ref={bottomRef} />
          </div>

          {error ? (
            <div className="px-5 py-2.5 bg-[#FDF1EF] border-t border-[#F2C9C2] text-[12.5px] text-[#B9382C]">
              {error}
            </div>
          ) : null}

          {/* Input Bar */}
          <form
            onSubmit={handleSend}
            className="border-t border-[#E6E5DD] p-4 bg-white flex items-center gap-3"
          >
            <input
              type="text"
              value={isReadyForGuide ? 'Đã hoàn tất thu thập thông tin' : input}
              onChange={(e) => setInput(e.target.value)}
              disabled={isSending || isReadyForGuide}
              className="flex-1 bg-[#F3F1EC] border border-[#DFDFD7] rounded-md px-4 py-2.5 text-[13.5px] text-[#1B241E] focus:outline-none focus:border-[#173B2B] disabled:text-[#7B837D]"
            />
            <button
              type="submit"
              disabled={isSending || isReadyForGuide || !input.trim()}
              className={[
                'px-6 py-2.5 rounded-md text-[13px] font-semibold transition-colors',
                isReadyForGuide || !input.trim() || isSending
                  ? 'bg-[#C4C2B8] text-[#6E6D66] cursor-not-allowed'
                  : 'bg-[#173B2B] hover:bg-[#102B1F] text-white cursor-pointer',
              ].join(' ')}
            >
              Gửi
            </button>
          </form>
        </section>

        {/* Right Context Panel */}
        <aside className="lg:col-span-4 space-y-4">
          {/* Card 1: Baseline Profile */}
          <section className="bg-white border border-[#DFDFD7] rounded-lg p-5 shadow-[0_1px_2px_rgba(23,59,43,0.03)]">
            <div className="flex items-center justify-between pb-3 mb-3 border-b border-[#EFECE4]">
              <h3 className="text-[14px] font-bold text-[#173B2B]">Hồ sơ nền (Bước 1)</h3>
              <button
                type="button"
                onClick={onEditBaseline}
                className="text-[12px] font-medium text-[#5C675F] hover:text-[#173B2B] underline cursor-pointer"
              >
                Chỉnh sửa
              </button>
            </div>

            <dl className="space-y-2.5 text-[12.5px]">
              <div className="flex items-center justify-between gap-2">
                <dt className="text-[#667069]">
                  Thu nhập ({userContext.baseline_cashflow.required_income_type === 'net' ? 'Net' : 'Gross'})
                </dt>
                <dd className="font-bold text-[#1B241E] tabular-nums">
                  {formatVndNumber(userContext.baseline_cashflow.required_income_monthly)}đ/tháng
                </dd>
              </div>
              <div className="flex items-center justify-between gap-2">
                <dt className="text-[#667069]">Quỹ dự phòng</dt>
                <dd className="font-bold text-[#1B241E] tabular-nums">
                  {formatVndNumber(userContext.baseline_cashflow.required_initial_reserve)}đ
                </dd>
              </div>
              <div className="flex items-center justify-between gap-2">
                <dt className="text-[#667069]">Trả nợ hiện tại</dt>
                <dd className="font-bold text-[#1B241E] tabular-nums">
                  {formatVndNumber(totalDebtMonthly)}đ ({userContext.existing_debts.length} khoản)
                </dd>
              </div>
            </dl>
          </section>

          {/* Card 2: Collected Info */}
          <section className="bg-white border border-[#DFDFD7] rounded-lg p-5 shadow-[0_1px_2px_rgba(23,59,43,0.03)]">
            <div className="flex items-center justify-between pb-3 mb-3 border-b border-[#EFECE4]">
              <h3 className="text-[14px] font-bold text-[#173B2B]">Thông tin thu thập</h3>
              <span
                className={[
                  'px-2.5 py-0.5 rounded text-[11px] font-semibold',
                  isReadyForGuide
                    ? 'bg-[#DCE6DF] text-[#173B2B]'
                    : 'bg-[#F3F1EC] text-[#667069]',
                ].join(' ')}
              >
                {isReadyForGuide ? 'Hoàn tất' : 'Đang thu thập'}
              </span>
            </div>

            {l1 ? (
              <div className="space-y-3.5 text-[12.5px] divide-y divide-[#F0EDE5]">
                <div className="pt-0.5">
                  <div className="text-[11.5px] text-[#768079]">Khoản mua mới</div>
                  <div className="font-bold text-[#173B2B] mt-0.5 tabular-nums">
                    {purchase?.name} · {formatVndNumber(purchase?.required_total_price ?? 0)}đ
                  </div>
                  <div className="text-[11.5px] text-[#5C675F] mt-0.5 tabular-nums">
                    Trả trước {formatMillionShort(purchase?.required_down_payment ?? 0)} · Góp{' '}
                    {purchase?.required_installment_months ?? 0} tháng ·{' '}
                    {((purchase?.required_monthly_interest_rate ?? 0) * 100)
                      .toFixed(1)
                      .replace('.', ',')}
                    %/tháng
                  </div>
                </div>

                <div className="pt-3">
                  <div className="text-[11.5px] text-[#768079]">Chi tiêu hằng tháng</div>
                  <div className="font-bold text-[#1B241E] mt-0.5 tabular-nums">
                    {buildHousingLabel(expenses?.housing_status ?? null)}{' '}
                    {expenses?.housing !== null && expenses?.housing !== undefined
                      ? `${formatVndNumber(expenses.housing)}đ`
                      : ''}
                    {livingOther > 0 ? ` · Sinh hoạt ${formatVndNumber(livingOther)}đ` : ''}
                  </div>
                </div>

                <div className="pt-3">
                  <div className="text-[11.5px] text-[#768079]">Sự kiện đột xuất</div>
                  <div className="font-bold text-[#1B241E] mt-0.5 tabular-nums">
                    {oneOffs.length > 0
                      ? oneOffs
                          .map((ev) => `${ev.name} Tháng ${ev.month} · ${formatVndNumber(ev.amount)}đ`)
                          .join(', ')
                      : 'Không có'}
                  </div>
                </div>

                <div className="pt-3">
                  <div className="text-[11.5px] text-[#768079]">Hoàn cảnh hộ gia đình</div>
                  <div className="font-bold text-[#1B241E] mt-0.5">
                    {buildHousingLabel(expenses?.housing_status ?? null)} ·{' '}
                    {household?.dependents_count !== null && household?.dependents_count !== undefined
                      ? `${household.dependents_count} người phụ thuộc`
                      : 'Chưa khai báo người phụ thuộc'}
                  </div>
                </div>
              </div>
            ) : (
              <p className="text-[12.5px] text-[#768079] leading-relaxed">
                Thông tin chi tiết về món đồ, chi tiêu hàng tháng và sự kiện đột xuất sẽ tự động
                cập nhật tại đây sau khi MoneyMind AI phân tích xong.
              </p>
            )}
          </section>

          <p className="text-[11.5px] text-[#667069] leading-relaxed px-1">
            Bạn có thể bổ sung hoặc sửa bất kỳ thông tin nào trực tiếp trong khung chat trước khi
            phân tích.
          </p>
        </aside>
      </div>
    </div>
  );
}

import { useState } from 'react';
import type { TimelineRow } from '../types/finance';
import { formatMillionShort, formatVndNumber } from '../utils/format';

interface CashflowChartProps {
  timeline: TimelineRow[];
}

export function CashflowChart({ timeline }: CashflowChartProps) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  if (timeline.length === 0) {
    return null;
  }

  // SVG coordinate system
  const width = 920;
  const height = 310;
  const padLeft = 56;
  const padRight = 20;
  const padTop = 14;
  const upperBottom = 165;
  const lowerTop = 190;
  const lowerBottom = 278;

  const plotWidth = width - padLeft - padRight;
  const slotWidth = plotWidth / timeline.length;
  const barWidth = Math.min(18, Math.max(10, slotWidth * 0.24));

  const maxBarValue = Math.max(
    1,
    ...timeline.map((r) =>
      Math.max(
        r.income,
        r.fixed_cost_inflated +
          r.variable_cost_inflated +
          r.existing_debt +
          r.new_installment +
          r.one_off_outflow,
      ),
    ),
  );

  const reserves = timeline.map((r) => r.closing_reserve);
  const rawMinRes = Math.min(0, ...reserves);
  const rawMaxRes = Math.max(0, ...reserves);
  const resRange = Math.max(1, rawMaxRes - rawMinRes);

  const yUpper = (val: number) =>
    upperBottom - (Math.max(0, val) / maxBarValue) * (upperBottom - padTop);

  const yLower = (val: number) =>
    lowerBottom - ((val - rawMinRes) / resRange) * (lowerBottom - lowerTop);

  const zeroReserveY = yLower(0);

  const linePoints = timeline
    .map((r, i) => {
      const cx = padLeft + i * slotWidth + slotWidth / 2;
      const cy = yLower(r.closing_reserve);
      return `${cx},${cy}`;
    })
    .join(' ');

  const hoveredRow = hoveredIdx !== null ? timeline[hoveredIdx] : null;

  return (
    <div className="space-y-3">
      {/* Legend */}
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-[11.5px] text-[#3F4A42]">
        <span className="inline-flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-[2px] bg-[#2E6F52]" />
          Thu nhập ròng
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-[2px] bg-[#646E68]" />
          Chi cố định &amp; biến đổi
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-[2px] bg-[#DCD6C8]" />
          Nợ hiện tại
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-[2px] bg-[#173B2B]" />
          Trả góp mới
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-[2px] bg-[#B9382C]" />
          Chi đột xuất
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-4 h-0.5 bg-[#B9382C]" />
          Dự phòng cuối kỳ
        </span>
      </div>

      {/* SVG Chart */}
      <div className="relative w-full overflow-x-auto">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full min-w-[680px] h-auto select-none"
          role="img"
          aria-label="Biểu đồ diễn biến dòng tiền 12 tháng"
        >
          {/* Upper horizontal grid lines */}
          {[0, 0.5, 1].map((ratio) => {
            const val = maxBarValue * ratio;
            const y = yUpper(val);
            return (
              <g key={`ug-${ratio}`}>
                <line
                  x1={padLeft}
                  y1={y}
                  x2={width - padRight}
                  y2={y}
                  stroke="#E5E4DC"
                  strokeDasharray={ratio === 0 ? undefined : '3 3'}
                />
                <text
                  x={padLeft - 8}
                  y={y + 4}
                  textAnchor="end"
                  fontSize="10"
                  fill="#768079"
                >
                  {ratio === 0 ? '0đ' : formatMillionShort(val)}
                </text>
              </g>
            );
          })}

          {/* Lower reserve grid + 0đ dashed line */}
          <line
            x1={padLeft}
            y1={zeroReserveY}
            x2={width - padRight}
            y2={zeroReserveY}
            stroke="#D9908A"
            strokeDasharray="4 3"
          />
          <text
            x={padLeft - 8}
            y={zeroReserveY + 4}
            textAnchor="end"
            fontSize="10"
            fill="#B9382C"
          >
            0đ
          </text>
          {rawMinRes < 0 ? (
            <text
              x={padLeft - 8}
              y={lowerBottom + 3}
              textAnchor="end"
              fontSize="10"
              fill="#768079"
            >
              {formatMillionShort(rawMinRes)}
            </text>
          ) : null}

          {/* Bars per month */}
          {timeline.map((row, i) => {
            const centerX = padLeft + i * slotWidth + slotWidth / 2;
            const leftBarX = centerX - barWidth - 1.5;
            const rightBarX = centerX + 1.5;

            const livingCost = row.fixed_cost_inflated + row.variable_cost_inflated;
            const seg1Y = yUpper(livingCost);
            const seg2Y = yUpper(livingCost + row.existing_debt);
            const seg3Y = yUpper(livingCost + row.existing_debt + row.new_installment);
            const seg4Y = yUpper(
              livingCost + row.existing_debt + row.new_installment + row.one_off_outflow,
            );

            const incomeY = yUpper(row.income);
            const isHovered = hoveredIdx === i;

            return (
              <g
                key={row.month}
                onMouseEnter={() => setHoveredIdx(i)}
                onMouseLeave={() => setHoveredIdx(null)}
                className="cursor-pointer"
              >
                {isHovered ? (
                  <rect
                    x={padLeft + i * slotWidth + 2}
                    y={padTop}
                    width={slotWidth - 4}
                    height={lowerBottom - padTop}
                    fill="#173B2B"
                    fillOpacity={0.04}
                    rx={4}
                  />
                ) : null}

                {/* Income bar */}
                <rect
                  x={leftBarX}
                  y={incomeY}
                  width={barWidth}
                  height={Math.max(0, upperBottom - incomeY)}
                  fill="#2E6F52"
                />

                {/* Stacked outflow bar */}
                <rect
                  x={rightBarX}
                  y={seg1Y}
                  width={barWidth}
                  height={Math.max(0, upperBottom - seg1Y)}
                  fill="#646E68"
                />
                <rect
                  x={rightBarX}
                  y={seg2Y}
                  width={barWidth}
                  height={Math.max(0, seg1Y - seg2Y)}
                  fill="#DCD6C8"
                />
                <rect
                  x={rightBarX}
                  y={seg3Y}
                  width={barWidth}
                  height={Math.max(0, seg2Y - seg3Y)}
                  fill="#173B2B"
                />
                <rect
                  x={rightBarX}
                  y={seg4Y}
                  width={barWidth}
                  height={Math.max(0, seg3Y - seg4Y)}
                  fill="#B9382C"
                />

                {/* Month label */}
                <text
                  x={centerX}
                  y={height - 8}
                  textAnchor="middle"
                  fontSize="11"
                  fontWeight={isHovered ? '700' : '500'}
                  fill={isHovered ? '#173B2B' : '#4F5A53'}
                >
                  {row.month}
                </text>
              </g>
            );
          })}

          {/* Closing reserve polyline */}
          <polyline
            fill="none"
            stroke="#B9382C"
            strokeWidth="2"
            points={linePoints}
          />

          {/* Reserve dots */}
          {timeline.map((row, i) => {
            const cx = padLeft + i * slotWidth + slotWidth / 2;
            const cy = yLower(row.closing_reserve);
            const isPositive = row.closing_reserve >= 0;
            const isFirstOrLast = i === 0 || i === timeline.length - 1 || hoveredIdx === i;
            return (
              <circle
                key={`dot-${row.month}`}
                cx={cx}
                cy={cy}
                r={isFirstOrLast ? 3.5 : 2}
                fill={isPositive ? '#173B2B' : '#B9382C'}
                stroke="#FFFFFF"
                strokeWidth="1"
                pointerEvents="none"
              />
            );
          })}
        </svg>
      </div>

      {/* Hover detail strip */}
      <div className="min-h-[28px] rounded bg-[#FAF8F3] border border-[#EAE7DF] px-4 py-1.5 text-[12px] text-[#4E564F] flex flex-wrap items-center justify-between gap-2 tabular-nums">
        {hoveredRow ? (
          <>
            <strong className="text-[#173B2B]">{hoveredRow.month}</strong>
            <span>Thu nhập: {formatVndNumber(hoveredRow.income)}đ</span>
            <span>
              Chi &amp; nợ:{' '}
              {formatVndNumber(
                hoveredRow.fixed_cost_inflated +
                  hoveredRow.variable_cost_inflated +
                  hoveredRow.existing_debt +
                  hoveredRow.new_installment +
                  hoveredRow.one_off_outflow,
              )}
              đ
            </span>
            <span className={hoveredRow.net_cashflow < 0 ? 'text-[#B9382C] font-semibold' : ''}>
              Dòng tiền ròng: {formatVndNumber(hoveredRow.net_cashflow)}đ
            </span>
            <span className={hoveredRow.closing_reserve < 0 ? 'text-[#B9382C] font-semibold' : ''}>
              Dự phòng cuối kỳ: {formatVndNumber(hoveredRow.closing_reserve)}đ
            </span>
          </>
        ) : (
          <span className="text-[#768079]">
            Di chuột vào từng cột tháng trên biểu đồ để xem chi tiết số liệu.
          </span>
        )}
      </div>
    </div>
  );
}

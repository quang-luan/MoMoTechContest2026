import React from 'react';

interface UnitInputProps {
  id: string;
  value: string;
  onChange: (value: string) => void;
  unit?: string;
  error?: string;
  inputMode?: React.HTMLAttributes<HTMLInputElement>['inputMode'];
  align?: 'left' | 'right';
}

export function UnitInput({
  id,
  value,
  onChange,
  unit,
  error,
  inputMode = 'numeric',
  align = 'left',
}: UnitInputProps) {
  return (
    <div>
      <div
        className={[
          'flex items-stretch rounded-md overflow-hidden border transition-colors bg-[#F3F1EC]',
          error
            ? 'border-[#B9382C] ring-1 ring-[#B9382C]/20'
            : 'border-[#E2E0D8] focus-within:border-[#173B2B] focus-within:ring-1 focus-within:ring-[#173B2B]/20',
        ].join(' ')}
      >
        <input
          id={id}
          type="text"
          inputMode={inputMode}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          className={[
            'w-full bg-transparent px-3.5 py-2.5 text-[15px] font-semibold text-[#1B241E] focus:outline-none tabular-nums',
            align === 'right' ? 'text-right' : 'text-left',
          ].join(' ')}
        />
        {unit ? (
          <span className="inline-flex items-center justify-center px-3.5 bg-[#DCE6DF] text-[#173B2B] text-[12px] font-semibold shrink-0 select-none border-l border-[#D1DDD5]">
            {unit}
          </span>
        ) : null}
      </div>
      {error ? <p className="mt-1.5 text-[12px] text-[#B9382C]">{error}</p> : null}
    </div>
  );
}

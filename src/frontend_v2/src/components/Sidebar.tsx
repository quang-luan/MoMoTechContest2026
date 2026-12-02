import { Check } from 'lucide-react';

export type WizardStep = 1 | 2 | 3;

interface SidebarProps {
  currentStep: WizardStep;
  maxReachedStep: WizardStep;
  onSelectStep: (step: WizardStep) => void;
}

const STEPS: { id: WizardStep; code: string; label: string }[] = [
  { id: 1, code: '01', label: 'Hồ sơ tài chính' },
  { id: 2, code: '02', label: 'Trao đổi với AI' },
  { id: 3, code: '03', label: 'Phân tích & Đề xuất' },
];

export function Sidebar({ currentStep, maxReachedStep, onSelectStep }: SidebarProps) {
  return (
    <aside className="w-full md:w-[240px] shrink-0 md:min-h-screen px-6 py-8 md:py-9 flex flex-col justify-between border-b md:border-b-0 md:border-r border-[#E6E5DD] bg-[#FAF8F3]">
      <div>
        <div className="mb-8 px-2">
          <h1 className="text-[22px] font-bold tracking-tight text-[#173B2B] leading-tight">
            MoneyMind
          </h1>
          <p className="text-[12px] text-[#667069] mt-0.5">Trợ lý tài chính AI</p>
        </div>

        <nav aria-label="Tiến trình thiết lập" className="space-y-1.5">
          {STEPS.map((step) => {
            const isActive = currentStep === step.id;
            const isCompleted = step.id < currentStep;
            const isClickable = step.id <= maxReachedStep && step.id !== currentStep;

            return (
              <button
                key={step.id}
                type="button"
                disabled={!isClickable}
                onClick={() => isClickable && onSelectStep(step.id)}
                className={[
                  'w-full flex items-center gap-2 px-3 py-2.5 rounded-md text-left text-[13px] transition-colors',
                  isActive
                    ? 'bg-[#DCE6DF] text-[#173B2B] font-semibold'
                    : isCompleted
                      ? 'text-[#394A3F] font-medium hover:bg-[#EFECE4] cursor-pointer'
                      : isClickable
                        ? 'text-[#4F5A53] hover:bg-[#EFECE4] cursor-pointer'
                        : 'text-[#8B938D] cursor-default',
                ].join(' ')}
              >
                {isCompleted ? (
                  <Check className="w-3.5 h-3.5 text-[#173B2B] shrink-0" strokeWidth={2.5} />
                ) : null}
                <span className="truncate">
                  {step.code} · {step.label}
                </span>
              </button>
            );
          })}
        </nav>
      </div>
    </aside>
  );
}

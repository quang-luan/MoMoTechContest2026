import { useMemo, useState } from 'react';
import { Sidebar, type WizardStep } from './components/Sidebar';
import { Step1FinancialProfile } from './components/Step1FinancialProfile';
import { Step2Chat } from './components/Step2Chat';
import { Step3Analysis } from './components/Step3Analysis';
import type { ChatMessage, OnboardingFormState, SessionResponse } from './types/finance';
import { buildUserContextPayload } from './utils/format';

const INITIAL_FORM_STATE: OnboardingFormState = {
  incomeMonthly: null,
  incomeType: 'net',
  initialReserve: null,
  hasExistingDebts: false,
  debts: [],
};

export function App() {
  const [currentStep, setCurrentStep] = useState<WizardStep>(1);
  const [maxReachedStep, setMaxReachedStep] = useState<WizardStep>(1);
  const [formState, setFormState] = useState<OnboardingFormState>(INITIAL_FORM_STATE);
  const [session, setSession] = useState<SessionResponse | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  const userContext = useMemo(() => buildUserContextPayload(formState), [formState]);

  const goToStep = (step: WizardStep) => {
    setCurrentStep(step);
    setMaxReachedStep((prev) => (step > prev ? step : prev));
  };

  const resetChatSession = () => {
    setSession(null);
    setMessages([]);
    setMaxReachedStep((prev) => (prev > 2 ? 2 : prev));
  };

  const handleRestartAll = () => {
    setSession(null);
    setMessages([]);
    setCurrentStep(1);
    setMaxReachedStep(1);
  };

  return (
    <div className="min-h-screen bg-[#FAF8F3] text-[#1B241E] flex flex-col md:flex-row">
      <Sidebar
        currentStep={currentStep}
        maxReachedStep={maxReachedStep}
        onSelectStep={(step) => setCurrentStep(step)}
      />

      <main className="flex-1 px-6 sm:px-10 lg:px-14 py-8 md:py-9 max-w-[1220px]">
        {currentStep === 1 ? (
          <Step1FinancialProfile
            formState={formState}
            onChangeForm={(updater) => {
              setFormState(updater);
              if (session) resetChatSession();
            }}
            onNext={() => goToStep(2)}
          />
        ) : null}

        {currentStep === 2 ? (
          <Step2Chat
            userContext={userContext}
            session={session}
            messages={messages}
            onUpdateSession={(nextSession) => setSession(nextSession)}
            onAppendMessage={(msg) => setMessages((prev) => [...prev, msg])}
            onEditBaseline={() => goToStep(1)}
            onProceedToAnalysis={() => goToStep(3)}
          />
        ) : null}

        {currentStep === 3 && session ? (
          <Step3Analysis
            session={session}
            onUpdateMarkdown={(layer3_markdown) =>
              setSession((prev) =>
                prev ? { ...prev, status: 'completed', layer3_markdown } : prev,
              )
            }
            onBackToChat={() => goToStep(2)}
            onRestartAll={handleRestartAll}
          />
        ) : null}
      </main>
    </div>
  );
}

export default App;

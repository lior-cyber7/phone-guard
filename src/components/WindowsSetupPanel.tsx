import React from 'react';
import { Smartphone, Terminal, Wrench } from 'lucide-react';
import type { CopyBundle } from '../core/i18n';

interface WindowsSetupPanelProps {
  copy: CopyBundle;
}

export const WindowsSetupPanel: React.FC<WindowsSetupPanelProps> = ({ copy }) => {
  return (
    <section className="space-y-8">
      <div>
        <h2 className="text-xl font-semibold text-slate-100">{copy.setup.title}</h2>
        <p className="mt-1 text-sm text-slate-400">{copy.setup.subtitle}</p>
      </div>

      {/* Setup Steps */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl divide-y divide-slate-800">
        <div className="px-5 py-3.5 flex items-center gap-2 text-sm font-semibold text-slate-100">
          <Terminal className="w-4 h-4 text-emerald-400" />
          <span>{copy.setup.stepsTitle}</span>
        </div>
        {copy.setup.steps.map((step) => (
          <div key={step.title} className="p-5 space-y-2.5">
            <h3 className="text-sm font-semibold text-slate-100">{step.title}</h3>
            <p className="text-sm text-slate-400 leading-relaxed">{step.detail}</p>
            {step.cmd && (
              <pre
                dir="ltr"
                className="p-3 rounded-lg bg-slate-950 border border-slate-800 font-mono text-xs text-emerald-300 overflow-x-auto"
              >
                <code>{step.cmd}</code>
              </pre>
            )}
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Phone Camera Guide */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl divide-y divide-slate-800">
          <div className="px-5 py-3.5 flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Smartphone className="w-4 h-4 text-sky-400" />
            <span>{copy.setup.phoneCamTitle}</span>
          </div>
          {copy.setup.phoneCamItems.map((item) => (
            <div key={item.name} className="p-5 space-y-2">
              <div className="text-sm font-semibold text-slate-100">{item.name}</div>
              <div
                dir="ltr"
                className="font-mono text-xs text-sky-300 bg-slate-950 border border-slate-800 rounded-lg px-3 py-2"
              >
                {item.url}
              </div>
              <p className="text-xs text-slate-400">{item.note}</p>
            </div>
          ))}
        </div>

        {/* Troubleshooting */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl divide-y divide-slate-800">
          <div className="px-5 py-3.5 flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Wrench className="w-4 h-4 text-amber-400" />
            <span>{copy.setup.troubleTitle}</span>
          </div>
          {copy.setup.troubleItems.map((item) => (
            <div key={item.issue} className="p-5 space-y-1.5">
              <div className="text-sm font-semibold text-slate-100">{item.issue}</div>
              <p className="text-sm text-slate-400 leading-relaxed">{item.fix}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
};

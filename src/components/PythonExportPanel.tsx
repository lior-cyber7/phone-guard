import React, { useMemo, useState } from 'react';
import { Check, Copy, FileCode2 } from 'lucide-react';
import type { CopyBundle } from '../core/i18n';
import { buildPythonProjectFiles } from '../core/pythonProject';
import type { AppSettings } from '../core/types';

interface PythonExportPanelProps {
  settings: AppSettings;
  copy: CopyBundle;
}

export const PythonExportPanel: React.FC<PythonExportPanelProps> = ({ settings, copy }) => {
  const files = useMemo(() => buildPythonProjectFiles(settings), [settings]);
  const [selectedPath, setSelectedPath] = useState<string>('config.yaml');
  const [copiedPath, setCopiedPath] = useState<string | null>(null);

  const activeFile = files.find((f) => f.path === selectedPath) ?? files[0];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopiedPath(activeFile.path);
      window.setTimeout(() => setCopiedPath(null), 2000);
    } catch {
      // Clipboard fallback ignored
    }
  };

  return (
    <section className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-slate-100">{copy.code.title}</h2>
        <p className="mt-1 text-sm text-slate-400">{copy.code.subtitle}</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* File Tree */}
        <aside className="lg:col-span-4 bg-slate-900 border border-slate-800 rounded-xl p-3 space-y-1">
          {files.map((file) => {
            const selected = file.path === activeFile.path;
            return (
              <button
                key={file.path}
                type="button"
                onClick={() => setSelectedPath(file.path)}
                className={`w-full flex items-center justify-between gap-2 px-3 py-2 rounded-lg text-left font-mono text-xs transition-colors ${
                  selected
                    ? 'bg-emerald-600/20 text-emerald-300 border border-emerald-500/40'
                    : 'text-slate-300 hover:bg-slate-800/70 border border-transparent'
                }`}
              >
                <span className="flex items-center gap-2 truncate">
                  <FileCode2 className="w-3.5 h-3.5 shrink-0" />
                  <span dir="ltr" className="truncate">{file.path}</span>
                </span>
                {file.path === 'config.yaml' && (
                  <span className="text-[11px] font-sans text-emerald-400 shrink-0">
                    {copy.code.syncedNote}
                  </span>
                )}
              </button>
            );
          })}
        </aside>

        {/* File Viewer */}
        <div className="lg:col-span-8 bg-slate-900 border border-slate-800 rounded-xl overflow-hidden flex flex-col">
          <div className="flex items-center justify-between gap-4 px-4 py-3 border-b border-slate-800">
            <span dir="ltr" className="font-mono text-xs text-slate-200">{activeFile.path}</span>
            <button
              type="button"
              onClick={handleCopy}
              className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700 transition-colors whitespace-nowrap shrink-0"
            >
              {copiedPath === activeFile.path ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-400" />
                  <span>{copy.code.copied}</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" />
                  <span>{copy.code.copyFile}</span>
                </>
              )}
            </button>
          </div>
          <pre
            dir="ltr"
            className="p-4 text-xs font-mono text-slate-200 overflow-auto max-h-[540px] leading-relaxed bg-slate-950/60"
          >
            <code>{activeFile.content || '# Empty package marker'}</code>
          </pre>
        </div>
      </div>
    </section>
  );
};

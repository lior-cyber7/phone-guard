import React, { useRef } from 'react';
import { Crown, Film, Play, RotateCcw, Trash2, Upload } from 'lucide-react';
import type { CopyBundle } from '../core/i18n';
import type { MemeItem } from '../core/types';

interface MemeDeckPanelProps {
  memes: MemeItem[];
  copy: CopyBundle;
  onUploadFiles: (files: FileList) => void;
  onTestPlay: (meme: MemeItem) => void;
  onToggleJackpot: (id: string) => void;
  onRemoveMeme: (id: string) => void;
  onRestoreDefaults: () => void;
}

export const MemeDeckPanel: React.FC<MemeDeckPanelProps> = ({
  memes,
  copy,
  onUploadFiles,
  onTestPlay,
  onToggleJackpot,
  onRemoveMeme,
  onRestoreDefaults,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);

  return (
    <section className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold text-slate-100">{copy.memes.title}</h2>
          <p className="mt-1 text-sm text-slate-400 max-w-2xl">{copy.memes.subtitle}</p>
        </div>
        <div className="flex items-center gap-2">
          <input
            ref={inputRef}
            type="file"
            multiple
            accept="video/*,.mkv,.webm,.gif,.mp4"
            className="hidden"
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                onUploadFiles(e.target.files);
                e.target.value = '';
              }
            }}
          />
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white transition-colors whitespace-nowrap shrink-0"
          >
            <Upload className="w-4 h-4" />
            <span>{copy.memes.uploadBtn}</span>
          </button>
          <button
            type="button"
            onClick={onRestoreDefaults}
            className="flex items-center gap-2 px-3 py-2 text-xs font-medium rounded-lg bg-slate-900 hover:bg-slate-800 text-slate-200 border border-slate-700 transition-colors whitespace-nowrap shrink-0"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>{copy.memes.resetBtn}</span>
          </button>
        </div>
      </div>

      {memes.length === 0 ? (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-10 text-center space-y-3">
          <Film className="w-10 h-10 text-slate-500 mx-auto" />
          <h3 className="text-base font-semibold text-slate-200">{copy.memes.emptyTitle}</h3>
          <p className="text-sm text-slate-400">{copy.memes.emptyDesc}</p>
          <button
            type="button"
            onClick={onRestoreDefaults}
            className="px-4 py-2 text-xs font-semibold rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white transition-colors"
          >
            {copy.memes.resetBtn}
          </button>
        </div>
      ) : (
        <div className="bg-slate-900 border border-slate-800 rounded-xl divide-y divide-slate-800">
          {memes.map((meme) => (
            <div
              key={meme.id}
              className="flex flex-wrap items-center justify-between gap-4 px-5 py-4 hover:bg-slate-800/40 transition-colors"
            >
              <div className="min-w-0 space-y-1">
                <div className="flex items-center gap-2 text-sm font-medium text-slate-100">
                  <span className="font-mono truncate">{meme.name}</span>
                </div>
                <div className="flex items-center gap-2 text-xs text-slate-400">
                  <span>{meme.isJackpot ? copy.memes.jackpotBadge : copy.memes.regularBadge}</span>
                  <span aria-hidden="true">·</span>
                  <span>{meme.subtitle}</span>
                </div>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => onToggleJackpot(meme.id)}
                  aria-label={`${copy.memes.toggleJackpot}: ${meme.name}`}
                  className={`flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 ${
                    meme.isJackpot
                      ? 'bg-amber-500/15 border-amber-500/60 text-amber-300'
                      : 'bg-slate-950 border-slate-700 text-slate-300 hover:border-slate-500'
                  }`}
                >
                  <Crown className="w-3.5 h-3.5" />
                  <span>{meme.isJackpot ? copy.memes.jackpotBadge : copy.memes.regularBadge}</span>
                </button>
                <button
                  type="button"
                  onClick={() => onTestPlay(meme)}
                  aria-label={`${copy.memes.testPlay}: ${meme.name}`}
                  className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700 transition-colors whitespace-nowrap shrink-0"
                >
                  <Play className="w-3.5 h-3.5" />
                  <span>{copy.memes.testPlay}</span>
                </button>
                <button
                  type="button"
                  onClick={() => onRemoveMeme(meme.id)}
                  aria-label={`${copy.memes.remove}: ${meme.name}`}
                  className="p-2 rounded-lg text-slate-400 hover:text-rose-400 hover:bg-slate-950 border border-transparent hover:border-slate-800 transition-colors"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
};

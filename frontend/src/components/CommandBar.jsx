import React from 'react'
import { Menu, Square, Download, Atom, Dna, Activity } from 'lucide-react'

const PHASE_LABELS = {
  initializing: 'Initializing',
  literature_ingestion: 'Ingesting Literature',
  gap_mining: 'Mining Research Gaps',
  hypothesis_generation: 'Generating Hypotheses',
  reflection: 'Reviewing Hypotheses',
  tournament: 'Running Tournament',
  evolution: 'Evolving Hypotheses',
  meta_review: 'Meta Review',
  experiment_design: 'Designing Experiments',
  experiment_execution: 'Executing Experiments',
  statistical_analysis: 'Statistical Analysis',
  verdict_analysis: 'Verdict Tribunal',
  visualization: 'Generating Figures',
  paper_writing: 'Writing Paper',
  reproducibility: 'Reproducibility Package',
  compiling: 'Compiling PDF',
  complete: 'Complete',
}

export default function CommandBar({ isRunning, currentPhase, progress, onStop, onToggleSidebar, paperReady, runId }) {
  const label = PHASE_LABELS[currentPhase] || currentPhase || ''

  return (
    <div className="h-12 flex items-center px-4 border-b border-white/[0.04] bg-[#08080c]/80 backdrop-blur-xl z-30 shrink-0">
      {/* Left: sidebar toggle + brand */}
      <div className="flex items-center gap-3">
        <button onClick={onToggleSidebar} className="p-1.5 rounded-lg hover:bg-white/[0.06] transition text-white/40 hover:text-white/70">
          <Menu size={16} />
        </button>
        <div className="flex items-center gap-2">
          <div className="w-6 h-6 rounded-full bg-gradient-to-br from-cyan-400 to-purple-500 flex items-center justify-center">
            <Atom size={12} className="text-white" />
          </div>
          <span className="text-sm font-semibold tracking-tight text-white/90">Co-Scientist</span>
          <span className="text-[10px] font-mono text-white/20 tracking-widest uppercase ml-1">Lab</span>
        </div>
      </div>

      {/* Center: status */}
      <div className="flex-1 flex items-center justify-center gap-3">
        {isRunning && (
          <>
            <div className="w-1.5 h-1.5 rounded-full bg-cyan-400 status-live" />
            <span className="text-xs text-white/50 font-medium">{label}</span>
            {progress > 0 && (
              <div className="w-32 h-1 bg-white/[0.06] rounded-full overflow-hidden">
                <div
                  className="h-full progress-gradient rounded-full transition-all duration-700"
                  style={{ width: `${Math.min(progress * 100, 100)}%` }}
                />
              </div>
            )}
          </>
        )}
        {currentPhase === 'complete' && (
          <div className="flex items-center gap-2">
            <div className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
            <span className="text-xs text-emerald-400/80 font-medium">Research Complete</span>
          </div>
        )}
      </div>

      {/* Right: actions */}
      <div className="flex items-center gap-2">
        {isRunning && (
          <button
            onClick={onStop}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-red-500/10 border border-red-500/20 text-red-400 text-xs font-medium hover:bg-red-500/20 transition"
          >
            <Square size={10} fill="currentColor" />
            Stop
          </button>
        )}
        {paperReady && runId && (
          <a
            href={`/api/paper/${runId}`}
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 text-xs font-medium hover:bg-emerald-500/20 transition"
          >
            <Download size={12} />
            Paper PDF
          </a>
        )}
        <div className="flex items-center gap-1 text-white/15 ml-2">
          <Dna size={12} />
          <Activity size={12} />
        </div>
      </div>
    </div>
  )
}

import React from 'react'
import {
  Menu,
  Square,
  Download,
  Atom,
  LayoutDashboard,
  Lightbulb,
  ScrollText,
  Wrench,
} from 'lucide-react'

const PHASE_LABELS = {
  initializing: 'Initializing',
  literature_ingestion: 'Ingesting Literature',
  gap_mining: 'Mining Gaps',
  hypothesis_generation: 'Generating Hypotheses',
  reflection: 'Reviewing',
  tournament: 'Tournament',
  evolution: 'Evolving',
  meta_review: 'Meta Review',
  experiment_design: 'Designing Experiments',
  experiment_execution: 'Running Experiments',
  statistical_analysis: 'Statistics',
  verdict_analysis: 'Verdict Tribunal',
  visualization: 'Figures',
  paper_writing: 'Writing Paper',
  reproducibility: 'Reproducibility',
  compiling: 'Compiling PDF',
  complete: 'Complete',
}

const TABS = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'hypotheses', label: 'Hypotheses', icon: Lightbulb },
  { id: 'logs', label: 'Logs', icon: ScrollText },
  { id: 'intervene', label: 'Intervene', icon: Wrench },
]

export default function CommandBar({
  isRunning,
  isComplete,
  currentPhase,
  progress,
  onStop,
  onToggleSidebar,
  paperReady,
  runId,
  activeTab,
  onTabChange,
}) {
  const isActive = isRunning || isComplete
  const phaseLabel = PHASE_LABELS[currentPhase] || currentPhase || ''

  return (
    <div className="h-11 flex items-center px-4 border-b border-white/[0.04] bg-[#08080c]/80 backdrop-blur-xl z-30 shrink-0">

      {/* ── Left: hamburger + brand ── */}
      <div className="flex items-center gap-3 shrink-0">
        <button
          onClick={onToggleSidebar}
          className="p-1.5 rounded-lg hover:bg-white/[0.06] transition text-white/40 hover:text-white/70"
        >
          <Menu size={16} />
        </button>

        <div className="flex items-center gap-2">
          <div className="w-6 h-6 rounded-full bg-gradient-to-br from-cyan-400 to-purple-500 flex items-center justify-center">
            <Atom size={12} className="text-white" />
          </div>
          <span className="text-sm font-semibold tracking-tight text-white/90">
            Co-Scientist
          </span>
          <span className="text-[9px] font-mono font-bold text-white/20 tracking-[0.2em] uppercase bg-white/[0.04] px-1.5 py-0.5 rounded">
            LAB
          </span>
        </div>
      </div>

      {/* ── Center: status indicator ── */}
      <div className="flex-1 flex items-center justify-center gap-3">
        {isRunning && (
          <>
            <div className="w-1.5 h-1.5 rounded-full bg-cyan-400 status-live" />
            <span className="text-[11px] text-white/50 font-medium">{phaseLabel}</span>
            {progress > 0 && (
              <div className="w-48 h-1 bg-white/[0.06] rounded-full overflow-hidden">
                <div
                  className="h-full progress-bar rounded-full transition-all duration-700"
                  style={{ width: `${Math.min(progress * 100, 100)}%` }}
                />
              </div>
            )}
          </>
        )}

        {isComplete && (
          <div className="flex items-center gap-2">
            <div className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
            <span className="text-[11px] text-emerald-400/80 font-medium">
              Research Complete
            </span>
          </div>
        )}
      </div>

      {/* ── Right: tabs + actions ── */}
      <div className="flex items-center gap-1.5 shrink-0">
        {/* Tab pills (visible only when running or complete) */}
        {isActive && (
          <div className="flex items-center gap-1 mr-2">
            {TABS.map(function (tab) {
              const Icon = tab.icon
              const isActiveTab = activeTab === tab.id

              return (
                <button
                  key={tab.id}
                  onClick={function () { onTabChange(tab.id) }}
                  className={[
                    'flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[10px] font-medium transition',
                    isActiveTab
                      ? 'bg-white/[0.08] text-white/80'
                      : 'text-white/25 hover:text-white/50 hover:bg-white/[0.03]',
                  ].join(' ')}
                >
                  <Icon size={11} />
                  <span className="hidden lg:inline">{tab.label}</span>
                </button>
              )
            })}
          </div>
        )}

        {/* Stop button */}
        {isRunning && (
          <button
            onClick={onStop}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-red-500/10 border border-red-500/20 text-red-400 text-[11px] font-medium hover:bg-red-500/20 transition"
          >
            <Square size={9} fill="currentColor" />
            Stop
          </button>
        )}

        {/* Download paper button */}
        {paperReady && runId && (
          <a
            href={`/api/paper/${runId}`}
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 text-[11px] font-medium hover:bg-emerald-500/20 transition"
          >
            <Download size={12} />
            Paper
          </a>
        )}
      </div>
    </div>
  )
}

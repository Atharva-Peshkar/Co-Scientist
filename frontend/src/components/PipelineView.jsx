import React, { useMemo } from 'react'
import {
  BookOpen, Search, Brain, Beaker, Play, BarChart3,
  Scale, Image, FileText, Package, Printer, Check, Clock
} from 'lucide-react'

const NODES = [
  { id: 'ingest',     label: 'Ingest',     icon: BookOpen,  phases: ['literature_ingestion'] },
  { id: 'gaps',       label: 'Gaps',        icon: Search,    phases: ['gap_mining'] },
  { id: 'supervisor', label: 'Supervisor',  icon: Brain,     phases: ['hypothesis_generation', 'reflection', 'tournament', 'evolution', 'meta_review'] },
  { id: 'design',     label: 'Design',      icon: Beaker,    phases: ['experiment_design'] },
  { id: 'execute',    label: 'Execute',     icon: Play,      phases: ['experiment_execution'] },
  { id: 'statistics', label: 'Statistics',  icon: BarChart3,  phases: ['statistical_analysis'] },
  { id: 'verdict',    label: 'Verdict',     icon: Scale,     phases: ['verdict_analysis'] },
  { id: 'figures',    label: 'Figures',     icon: Image,     phases: ['visualization'] },
  { id: 'paper',      label: 'Paper',       icon: FileText,  phases: ['paper_writing'] },
  { id: 'reproduce',  label: 'Reproduce',   icon: Package,   phases: ['reproducibility'] },
  { id: 'compile',    label: 'Compile',     icon: Printer,   phases: ['compiling'] },
]

const PHASE_DESCRIPTIONS = {
  literature_ingestion: 'Ingesting and indexing research literature...',
  gap_mining: 'Mining knowledge gaps from the literature corpus...',
  hypothesis_generation: 'Generating candidate hypotheses via LLM...',
  reflection: 'Critically reflecting on hypothesis quality...',
  tournament: 'Running pairwise tournament ranking matches...',
  evolution: 'Evolving hypotheses through iterative refinement...',
  meta_review: 'Conducting meta-review of hypothesis pool...',
  experiment_design: 'Designing experiments to test top hypotheses...',
  experiment_execution: 'Executing experiments on GPU cluster...',
  statistical_analysis: 'Running statistical analysis on results...',
  verdict_analysis: 'Analyzing verdict and drawing conclusions...',
  visualization: 'Generating figures and visualizations...',
  paper_writing: 'Writing the research paper...',
  reproducibility: 'Building reproducibility package...',
  compiling: 'Compiling final PDF output...',
  initializing: 'Initializing pipeline...',
  complete: 'Pipeline complete.',
}

function getNodeState(nodeIndex, activeIndex, isComplete) {
  if (isComplete) return 'done'
  if (activeIndex === -1) return 'idle'
  if (nodeIndex < activeIndex) return 'done'
  if (nodeIndex === activeIndex) return 'active'
  return 'idle'
}

function findActiveIndex(currentPhase) {
  if (!currentPhase || currentPhase === 'initializing') return -1
  if (currentPhase === 'complete') return NODES.length
  return NODES.findIndex(function (node) {
    return node.phases.includes(currentPhase)
  })
}

function formatElapsed(seconds) {
  const m = Math.floor(seconds / 60)
  const s = seconds % 60
  return m > 0 ? `${m}m ${s}s` : `${s}s`
}

function PipelineNode({ node, state, elapsedSeconds }) {
  const Icon = node.icon

  const labelColor =
    state === 'active' ? 'text-cyan-400/80' :
    state === 'done' ? 'text-emerald-400/60' :
    'text-white/15'

  return (
    <div className="flex flex-col items-center gap-1.5 group" style={{ minWidth: 60 }}>
      <div className="relative">
        <div
          className={`w-9 h-9 rounded-lg border-[1.5px] flex items-center justify-center transition-all duration-500 node-${state}`}
        >
          <Icon size={14} />
        </div>

        {state === 'done' && (
          <div className="absolute -top-1 -right-1 w-3.5 h-3.5 rounded-full bg-emerald-500 flex items-center justify-center">
            <Check size={8} className="text-white" strokeWidth={3} />
          </div>
        )}
      </div>

      <span className={`text-[9px] font-medium transition-colors duration-500 ${labelColor}`}>
        {node.label}
      </span>

      {state === 'done' && elapsedSeconds != null && (
        <span className="text-[8px] font-mono text-emerald-400/40 flex items-center gap-0.5">
          <Clock size={7} />
          {formatElapsed(elapsedSeconds)}
        </span>
      )}
    </div>
  )
}

function PipelineConnector({ leftState, rightState }) {
  let connectorClass = 'connector'

  if (leftState === 'done' && rightState === 'done') {
    connectorClass = 'connector connector-done'
  } else if (leftState === 'done' || rightState === 'active') {
    connectorClass = 'connector connector-active'
  }

  return (
    <div className="flex-1 min-w-2 max-w-6 self-start mt-[17px]">
      <div className={connectorClass} />
    </div>
  )
}

export default function PipelineView({ currentPhase, progress }) {
  const activeIndex = useMemo(
    function () { return findActiveIndex(currentPhase) },
    [currentPhase]
  )
  const isComplete = currentPhase === 'complete'

  const description = PHASE_DESCRIPTIONS[currentPhase] || ''

  const showProgress = currentPhase
    && currentPhase !== 'complete'
    && currentPhase !== 'initializing'

  return (
    <div className="px-6 pt-5 pb-3 shrink-0">
      {/* Header */}
      <div className="flex items-center gap-1 mb-3">
        <span className="text-[10px] font-medium text-white/20 uppercase tracking-widest">
          Pipeline
        </span>
        {showProgress && (
          <span className="text-[10px] text-cyan-400/60 font-mono ml-2">
            {Math.round(progress * 100)}%
          </span>
        )}
        {isComplete && (
          <span className="text-[10px] text-emerald-400/60 font-mono ml-2">
            Complete
          </span>
        )}
      </div>

      {/* Pipeline nodes and connectors */}
      <div className="flex items-center gap-0">
        {NODES.map(function (node, i) {
          const state = getNodeState(i, activeIndex, isComplete)

          return (
            <React.Fragment key={node.id}>
              <PipelineNode
                node={node}
                state={state}
                elapsedSeconds={state === 'done' ? null : undefined}
              />

              {i < NODES.length - 1 && (
                <PipelineConnector
                  leftState={state}
                  rightState={getNodeState(i + 1, activeIndex, isComplete)}
                />
              )}
            </React.Fragment>
          )
        })}
      </div>

      {/* Current phase description */}
      {description && (
        <div className="mt-3 flex items-center gap-2">
          {!isComplete && (
            <div className="w-1.5 h-1.5 rounded-full bg-cyan-400 status-live shrink-0" />
          )}
          <p className={`text-[11px] font-mono ${isComplete ? 'text-emerald-400/50' : 'text-white/30'}`}>
            {description}
          </p>
        </div>
      )}
    </div>
  )
}

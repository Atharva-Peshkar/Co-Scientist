import React from 'react'
import { BookOpen, Search, Brain, MessageSquare, Trophy, Dna, Beaker, BarChart3, Scale, Image, FileText, Package, Printer } from 'lucide-react'

const NODES = [
  { id: 'ingest', label: 'Ingest', icon: BookOpen, phases: ['literature_ingestion'] },
  { id: 'gaps', label: 'Gaps', icon: Search, phases: ['gap_mining'] },
  { id: 'hypotheses', label: 'Hypotheses', icon: Brain, phases: ['hypothesis_generation'] },
  { id: 'reflect', label: 'Review', icon: MessageSquare, phases: ['reflection'] },
  { id: 'rank', label: 'Tournament', icon: Trophy, phases: ['tournament'] },
  { id: 'evolve', label: 'Evolve', icon: Dna, phases: ['evolution', 'meta_review'] },
  { id: 'design', label: 'Design', icon: Beaker, phases: ['experiment_design'] },
  { id: 'execute', label: 'Execute', icon: BarChart3, phases: ['experiment_execution'] },
  { id: 'analyze', label: 'Analyze', icon: Scale, phases: ['statistical_analysis', 'verdict_analysis'] },
  { id: 'paper', label: 'Paper', icon: FileText, phases: ['visualization', 'paper_writing', 'reproducibility', 'compiling'] },
]

function getNodeState(node, currentPhase, progress) {
  if (currentPhase === 'complete') return 'done'
  if (!currentPhase || currentPhase === 'initializing') return 'idle'

  const nodeIdx = NODES.findIndex(n => n.id === node.id)
  const activeIdx = NODES.findIndex(n => n.phases.includes(currentPhase))

  if (activeIdx === -1) return 'idle'
  if (nodeIdx < activeIdx) return 'done'
  if (nodeIdx === activeIdx) return 'active'
  return 'idle'
}

export default function PipelineView({ currentPhase, progress }) {
  return (
    <div className="px-6 pt-5 pb-3 shrink-0">
      <div className="flex items-center gap-1 mb-3">
        <span className="text-[10px] font-medium text-white/20 uppercase tracking-widest">Pipeline</span>
        {currentPhase && currentPhase !== 'complete' && currentPhase !== 'initializing' && (
          <span className="text-[10px] text-cyan-400/60 font-mono ml-2">{Math.round(progress * 100)}%</span>
        )}
      </div>

      <div className="flex items-center gap-0">
        {NODES.map((node, i) => {
          const state = getNodeState(node, currentPhase, progress)
          const Icon = node.icon
          const stateClass = state === 'active' ? 'node-active' : state === 'done' ? 'node-done' : 'node-idle'

          return (
            <React.Fragment key={node.id}>
              {/* Node */}
              <div className="flex flex-col items-center gap-1.5 group" style={{ minWidth: 56 }}>
                <div className={`w-9 h-9 rounded-lg border-[1.5px] flex items-center justify-center transition-all duration-500 ${stateClass}`}>
                  <Icon size={14} />
                </div>
                <span className={`text-[9px] font-medium transition-colors duration-500 ${
                  state === 'active' ? 'text-cyan-400/80' : state === 'done' ? 'text-emerald-400/60' : 'text-white/15'
                }`}>
                  {node.label}
                </span>
              </div>

              {/* Connector */}
              {i < NODES.length - 1 && (
                <div className="flex-1 min-w-3 max-w-8 self-start mt-[17px]">
                  <div className={`connector ${
                    getNodeState(NODES[i + 1], currentPhase, progress) !== 'idle' ? 'connector-active' : ''
                  }`} />
                </div>
              )}
            </React.Fragment>
          )
        })}
      </div>
    </div>
  )
}

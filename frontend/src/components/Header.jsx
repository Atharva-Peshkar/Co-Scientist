import React from 'react'
import { Beaker, Activity, Atom, Dna } from 'lucide-react'

const phaseLabels = {
  initializing: 'Initializing',
  literature_ingestion: 'Ingesting Literature',
  gap_mining: 'Mining Research Gaps',
  hypothesis_generation: 'Generating Hypotheses',
  reflection: 'Reflecting & Reviewing',
  tournament: 'Running Tournament',
  evolution: 'Evolving Hypotheses',
  experiment_execution: 'Executing Experiments',
  verdict_analysis: 'Analyzing Results',
  paper_writing: 'Writing Paper',
  complete: 'Complete',
}

function Header({ isRunning, currentPhase }) {
  return (
    <header className="h-14 border-b border-oai-border bg-oai-sidebar/80 backdrop-blur-sm flex items-center px-4 justify-between">
      {/* Logo and title */}
      <div className="flex items-center gap-3">
        <div className="relative">
          <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-oai-accent to-lab-blue flex items-center justify-center">
            <Beaker className="w-5 h-5 text-white" />
          </div>
          {isRunning && (
            <span className="absolute -top-1 -right-1 w-3 h-3 bg-lab-green rounded-full status-pulse" />
          )}
        </div>
        <div>
          <h1 className="text-lg font-semibold text-oai-text flex items-center gap-2">
            Co-Scientist
            <span className="text-xs font-normal px-2 py-0.5 rounded-full bg-oai-accent/20 text-oai-accent">
              AI Research Assistant
            </span>
          </h1>
        </div>
      </div>

      {/* Status indicator */}
      <div className="flex items-center gap-4">
        {isRunning && currentPhase && (
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-oai-card border border-oai-border">
            <Activity className="w-4 h-4 text-oai-accent animate-pulse" />
            <span className="text-sm text-oai-text-secondary">
              {phaseLabels[currentPhase] || currentPhase}
            </span>
            <div className="w-16 h-1 rounded-full bg-oai-border overflow-hidden">
              <div className="h-full progress-bar" />
            </div>
          </div>
        )}

        {/* Decorative research icons */}
        <div className="hidden md:flex items-center gap-2 text-oai-text-secondary/40">
          <Atom className="w-4 h-4" />
          <Dna className="w-4 h-4" />
        </div>
      </div>
    </header>
  )
}

export default Header

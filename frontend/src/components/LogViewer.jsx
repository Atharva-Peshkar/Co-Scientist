import React, { useRef, useEffect } from 'react'
import { 
  Terminal, 
  AlertCircle, 
  CheckCircle, 
  Info, 
  AlertTriangle,
  Loader,
  BookOpen,
  Lightbulb,
  Trophy,
  FlaskConical,
  FileText,
  Cpu
} from 'lucide-react'

const levelConfig = {
  system: { 
    icon: Cpu, 
    color: 'text-white/50', 
    bg: 'bg-white/5' 
  },
  info: { 
    icon: Info, 
    color: 'text-blue-400', 
    bg: 'bg-blue-400/10' 
  },
  success: { 
    icon: CheckCircle, 
    color: 'text-emerald-400', 
    bg: 'bg-emerald-400/10' 
  },
  warning: { 
    icon: AlertTriangle, 
    color: 'text-amber-400', 
    bg: 'bg-amber-400/10' 
  },
  error: { 
    icon: AlertCircle, 
    color: 'text-red-400', 
    bg: 'bg-red-400/10' 
  },
  phase: { 
    icon: Loader, 
    color: 'text-violet-400', 
    bg: 'bg-violet-400/10' 
  },
}

const phaseIcons = {
  literature_ingestion: BookOpen,
  gap_mining: Lightbulb,
  hypothesis_generation: Lightbulb,
  reflection: BookOpen,
  tournament: Trophy,
  evolution: Lightbulb,
  experiment_execution: FlaskConical,
  verdict_analysis: CheckCircle,
  paper_writing: FileText,
}

function LogViewer({ logs, currentPhase, isRunning }) {
  const logsEndRef = useRef(null)

  useEffect(() => {
    logsEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [logs])

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="p-3 border-b border-white/5 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Terminal className="w-4 h-4 text-violet-400" />
          <span className="text-sm font-medium text-white">Pipeline Activity</span>
        </div>
        {isRunning && (
          <div className="flex items-center gap-1.5">
            <span className="w-2 h-2 bg-emerald-400 rounded-full status-pulse" />
            <span className="text-xs text-emerald-400">Live</span>
          </div>
        )}
      </div>

      {/* Progress indicator */}
      {isRunning && currentPhase && (
        <div className="px-3 py-2 border-b border-white/5 bg-white/5">
          <PipelineProgress phase={currentPhase} />
        </div>
      )}

      {/* Logs list */}
      <div className="flex-1 overflow-y-auto p-3 space-y-2">
        {logs.length === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-white/40">
            <Terminal className="w-8 h-8 mb-2 opacity-50" />
            <p className="text-sm">Waiting for activity...</p>
            <p className="text-xs opacity-70">Logs will appear here when you start a research run</p>
          </div>
        ) : (
          <>
            {logs.map((log) => (
              <LogEntry key={log.id} log={log} />
            ))}
            <div ref={logsEndRef} />
          </>
        )}
      </div>

      {/* Footer with stats */}
      {logs.length > 0 && (
        <div className="p-2 border-t border-white/5 bg-white/5 text-xs text-white/40">
          <div className="flex items-center justify-between">
            <span>{logs.length} events</span>
            <span>
              {logs.filter(l => l.level === 'error').length} errors
            </span>
          </div>
        </div>
      )}
    </div>
  )
}

function LogEntry({ log }) {
  const config = levelConfig[log.level] || levelConfig.info
  const Icon = config.icon

  return (
    <div className={`log-entry rounded-lg p-2 ${config.bg}`}>
      <div className="flex items-start gap-2">
        <Icon className={`w-4 h-4 mt-0.5 flex-shrink-0 ${config.color}`} />
        <div className="flex-1 min-w-0">
          <p className={`text-sm ${config.color}`}>
            {log.message}
          </p>
          {log.details && (
            <p className="text-xs text-white/40 mt-1 font-mono">
              {typeof log.details === 'string' 
                ? log.details 
                : JSON.stringify(log.details, null, 2)}
            </p>
          )}
          <p className="text-xs text-white/30 mt-1">
            {log.timestamp.toLocaleTimeString()}
          </p>
        </div>
      </div>
    </div>
  )
}

function PipelineProgress({ phase }) {
  const phases = [
    { key: 'literature_ingestion', label: 'Literature', icon: BookOpen },
    { key: 'hypothesis_generation', label: 'Hypotheses', icon: Lightbulb },
    { key: 'tournament', label: 'Tournament', icon: Trophy },
    { key: 'experiment_execution', label: 'Experiments', icon: FlaskConical },
    { key: 'paper_writing', label: 'Paper', icon: FileText },
  ]

  const currentIndex = phases.findIndex(p => p.key === phase)

  return (
    <div className="flex items-center gap-1">
      {phases.map((p, idx) => {
        const Icon = p.icon
        const isActive = p.key === phase
        const isComplete = idx < currentIndex
        const isPending = idx > currentIndex

        return (
          <React.Fragment key={p.key}>
            <div 
              className={`flex items-center gap-1 px-2 py-1 rounded-md text-xs transition-all
                         ${isActive ? 'bg-violet-500/20 text-violet-400' : ''}
                         ${isComplete ? 'text-emerald-400' : ''}
                         ${isPending ? 'text-white/30' : ''}`}
              title={p.label}
            >
              <Icon className={`w-3 h-3 ${isActive ? 'animate-pulse' : ''}`} />
              <span className="hidden lg:inline">{p.label}</span>
            </div>
            {idx < phases.length - 1 && (
              <div className={`w-4 h-0.5 rounded ${isComplete ? 'bg-emerald-400' : 'bg-white/10'}`} />
            )}
          </React.Fragment>
        )
      })}
    </div>
  )
}

export default LogViewer

import React, { useRef, useEffect } from 'react'
import { Info, CheckCircle, AlertTriangle, AlertCircle, Cpu, Loader, Zap } from 'lucide-react'

const LEVEL_CONFIG = {
  system: { icon: Cpu, color: 'text-white/30', dot: 'bg-white/20' },
  info: { icon: Info, color: 'text-blue-400/70', dot: 'bg-blue-400' },
  success: { icon: CheckCircle, color: 'text-emerald-400/80', dot: 'bg-emerald-400' },
  warning: { icon: AlertTriangle, color: 'text-amber-400/80', dot: 'bg-amber-400' },
  error: { icon: AlertCircle, color: 'text-red-400/80', dot: 'bg-red-400' },
  phase: { icon: Zap, color: 'text-purple-400/80', dot: 'bg-purple-400' },
}

function LogEntry({ log }) {
  const config = LEVEL_CONFIG[log.level] || LEVEL_CONFIG.info
  const time = log.ts.toLocaleTimeString('en-US', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' })

  // Clean message
  let msg = log.message || ''
  if (msg.includes('HTTP Request: POST')) return null // skip noisy HTTP logs
  if (msg.length > 200) msg = msg.slice(0, 200) + '...'

  return (
    <div className="log-entry flex items-start gap-2 py-1.5 px-3 hover:bg-white/[0.02] transition group">
      <div className={`w-1 h-1 rounded-full mt-1.5 shrink-0 ${config.dot}`} />
      <div className="min-w-0 flex-1">
        <p className={`text-[11px] leading-relaxed ${config.color} break-words`}>{msg}</p>
      </div>
      <span className="text-[9px] text-white/10 font-mono shrink-0 opacity-0 group-hover:opacity-100 transition">{time}</span>
    </div>
  )
}

export default function ActivityFeed({ logs, currentPhase, isRunning }) {
  const containerRef = useRef(null)

  useEffect(() => {
    if (containerRef.current) {
      containerRef.current.scrollTop = containerRef.current.scrollHeight
    }
  }, [logs])

  const errorCount = logs.filter(l => l.level === 'error').length
  const warnCount = logs.filter(l => l.level === 'warning').length

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="px-4 py-3 border-b border-white/[0.04] shrink-0">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            {isRunning && <div className="w-1.5 h-1.5 rounded-full bg-cyan-400 status-live" />}
            <span className="text-[11px] font-semibold text-white/50 uppercase tracking-wider">Activity</span>
          </div>
          <div className="flex items-center gap-2">
            {errorCount > 0 && (
              <span className="text-[9px] font-mono text-red-400/60 bg-red-400/10 px-1.5 py-0.5 rounded">
                {errorCount} err
              </span>
            )}
            {warnCount > 0 && (
              <span className="text-[9px] font-mono text-amber-400/60 bg-amber-400/10 px-1.5 py-0.5 rounded">
                {warnCount} warn
              </span>
            )}
            <span className="text-[9px] font-mono text-white/15">{logs.length}</span>
          </div>
        </div>
      </div>

      {/* Log stream */}
      <div ref={containerRef} className="flex-1 overflow-y-auto py-1">
        {logs.length === 0 ? (
          <div className="flex items-center justify-center h-full">
            <p className="text-[11px] text-white/10">No activity yet</p>
          </div>
        ) : (
          logs.map(log => <LogEntry key={log.id} log={log} />)
        )}
      </div>
    </div>
  )
}

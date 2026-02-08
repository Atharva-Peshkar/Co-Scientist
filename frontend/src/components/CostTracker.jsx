import React from 'react'
import { Clock, Zap, DollarSign, BookOpen, Lightbulb, Swords, Activity } from 'lucide-react'

function formatTime(sec) {
  const h = Math.floor(sec / 3600)
  const m = Math.floor((sec % 3600) / 60)
  const s = sec % 60
  if (h > 0) return `${h}h ${m}m ${s}s`
  if (m > 0) return `${m}m ${s}s`
  return `${s}s`
}

function costColor(cost) {
  if (cost > 20) return 'text-red-400/80'
  if (cost > 5) return 'text-amber-400/70'
  return 'text-emerald-400/70'
}

function Metric({ icon: Icon, label, value, color = 'text-white/50' }) {
  return (
    <div className="flex items-center gap-1.5">
      <Icon size={11} className="text-white/20" />
      <span className="text-[10px] text-white/25">{label}</span>
      <span className={`text-[11px] font-mono font-medium ${color}`}>{value}</span>
    </div>
  )
}

export default function CostTracker({
  elapsedSec,
  llmCalls,
  tokenCost,
  progress,
  isRunning,
  hypothesisCount,
  matchCount,
  paperCount,
}) {
  return (
    <div className="h-7 flex items-center justify-between px-5 border-t border-white/[0.04] bg-[#08080c]/60 shrink-0">
      <div className="flex items-center gap-5">
        <Metric
          icon={Clock}
          label="Elapsed"
          value={formatTime(elapsedSec)}
          color={isRunning ? 'text-cyan-400/70' : 'text-white/50'}
        />
        <Metric icon={Zap} label="LLM Calls" value={llmCalls} color="text-purple-400/70" />
        <Metric
          icon={DollarSign}
          label="Est. Cost"
          value={`$${tokenCost.toFixed(2)}`}
          color={costColor(tokenCost)}
        />
        <Metric
          icon={BookOpen}
          label="Papers"
          value={paperCount || 0}
          color="text-blue-400/70"
        />
      </div>
      <div className="flex items-center gap-5">
        <Metric icon={Lightbulb} label="Hypotheses" value={hypothesisCount} color="text-amber-400/70" />
        <Metric icon={Swords} label="Matches" value={matchCount} color="text-purple-400/70" />
        {isRunning && (
          <div className="flex items-center gap-1.5">
            <Activity size={11} className="text-cyan-400/50" />
            <span className="text-[10px] text-white/25">Progress</span>
            <span className="text-[11px] font-mono text-cyan-400/60">
              {Math.round(progress * 100)}%
            </span>
          </div>
        )}
      </div>
    </div>
  )
}

import React from 'react'
import { Trophy, Swords, Download, FileText, Lightbulb, TrendingUp, Award, Brain } from 'lucide-react'

function ScoreBadge({ label, value, color = 'white' }) {
  const colors = {
    cyan: 'text-cyan-400 border-cyan-400/20',
    green: 'text-emerald-400 border-emerald-400/20',
    purple: 'text-purple-400 border-purple-400/20',
    amber: 'text-amber-400 border-amber-400/20',
    white: 'text-white/60 border-white/10',
  }
  return (
    <span className={`score-badge ${colors[color]}`}>
      {label}: {typeof value === 'number' ? value.toFixed(1) : value}
    </span>
  )
}

function HypothesisCard({ hyp, rank, isTop }) {
  return (
    <div className={`hyp-card p-4 ${isTop ? 'winner' : ''}`}>
      <div className="flex items-start justify-between gap-3 mb-2">
        <div className="flex items-center gap-2">
          <div className={`w-6 h-6 rounded-md flex items-center justify-center text-xs font-bold ${
            isTop ? 'bg-emerald-500/20 text-emerald-400' : 'bg-white/[0.06] text-white/30'
          }`}>
            {rank}
          </div>
          <h4 className="text-xs font-medium text-white/80 leading-snug line-clamp-2">{hyp.title}</h4>
        </div>
        {isTop && <Award size={14} className="text-emerald-400 shrink-0" />}
      </div>
      <div className="flex items-center gap-2 flex-wrap">
        <ScoreBadge label="mu" value={hyp.mu} color={hyp.mu > 28 ? 'green' : hyp.mu < 20 ? 'amber' : 'cyan'} />
        <ScoreBadge label="sigma" value={hyp.sigma} color="white" />
        <ScoreBadge label="Elo" value={hyp.elo} color="purple" />
      </div>
    </div>
  )
}

export default function HypothesisArena({ hypotheses, matches, isComplete, paperReady, runId, goal }) {
  const sorted = [...hypotheses].sort((a, b) => (b.mu - 3 * b.sigma) - (a.mu - 3 * a.sigma))

  if (hypotheses.length === 0 && !isComplete) {
    return (
      <div className="flex-1 flex items-center justify-center">
        <div className="text-center">
          <div className="w-12 h-12 rounded-2xl bg-white/[0.03] border border-white/[0.06] flex items-center justify-center mx-auto mb-3">
            <Brain size={20} className="text-white/15" />
          </div>
          <p className="text-xs text-white/20">Waiting for hypotheses...</p>
          <div className="mt-3 w-48 h-1 bg-white/[0.04] rounded-full overflow-hidden mx-auto">
            <div className="h-full w-1/3 shimmer rounded-full" />
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2">
            <Lightbulb size={13} className="text-amber-400/60" />
            <span className="text-xs font-medium text-white/40">
              {hypotheses.length} Hypotheses
            </span>
          </div>
          {matches.length > 0 && (
            <div className="flex items-center gap-2">
              <Swords size={13} className="text-purple-400/60" />
              <span className="text-xs font-medium text-white/40">
                {matches.length} Matches
              </span>
            </div>
          )}
        </div>

        {isComplete && paperReady && runId && (
          <a
            href={`/api/paper/${runId}`}
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center gap-2 px-4 py-2 rounded-xl bg-gradient-to-r from-emerald-500/20 to-cyan-500/20 border border-emerald-500/20 text-emerald-400 text-xs font-medium hover:border-emerald-500/30 transition"
          >
            <FileText size={13} />
            Download Paper
          </a>
        )}
      </div>

      {/* Results summary when complete */}
      {isComplete && goal && (
        <div className="rounded-xl bg-gradient-to-r from-cyan-500/[0.04] to-purple-500/[0.04] border border-white/[0.06] p-4">
          <div className="flex items-start gap-3">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-500/20 to-purple-500/20 flex items-center justify-center shrink-0">
              <Trophy size={14} className="text-cyan-400" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-white/90 mb-1">Research Complete</h3>
              <p className="text-xs text-white/40 leading-relaxed line-clamp-2">{goal}</p>
              <div className="flex items-center gap-3 mt-2">
                <span className="text-[10px] text-emerald-400/60">{hypotheses.length} hypotheses explored</span>
                <span className="text-[10px] text-purple-400/60">{matches.length} tournament matches</span>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Hypothesis cards grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
        {sorted.map((hyp, i) => (
          <HypothesisCard key={hyp.id} hyp={hyp} rank={i + 1} isTop={i === 0 && isComplete} />
        ))}
      </div>
    </div>
  )
}

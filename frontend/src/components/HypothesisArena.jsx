import React, { useState, useMemo } from 'react'
import {
  Trophy, Swords, Download, FileText, Lightbulb,
  Award, Brain, ChevronDown, ChevronUp, ArrowUpDown
} from 'lucide-react'

const SORT_KEYS = {
  conservative: { label: 'Conservative', fn: (h) => h.mu - 3 * h.sigma },
  mu:           { label: 'mu',           fn: (h) => h.mu },
  sigma:        { label: 'sigma',        fn: (h) => -h.sigma },
  elo:          { label: 'Elo',          fn: (h) => h.elo },
  matches:      { label: 'Matches',      fn: (h) => h.matches || 0 },
}

function SummaryBar({ hypotheses, matches, reviewed }) {
  const topScorer = hypotheses.length > 0
    ? hypotheses.reduce(function (best, h) {
        return (h.mu - 3 * h.sigma) > (best.mu - 3 * best.sigma) ? h : best
      })
    : null

  return (
    <div className="flex items-center gap-4 flex-wrap px-4 py-2.5 rounded-xl bg-white/[0.02] border border-white/[0.06]">
      <div className="flex items-center gap-1.5">
        <Lightbulb size={12} className="text-amber-400/60" />
        <span className="text-[11px] text-white/50 font-mono">{hypotheses.length} total</span>
      </div>
      <div className="flex items-center gap-1.5">
        <FileText size={12} className="text-blue-400/60" />
        <span className="text-[11px] text-white/50 font-mono">{reviewed} reviewed</span>
      </div>
      <div className="flex items-center gap-1.5">
        <Swords size={12} className="text-purple-400/60" />
        <span className="text-[11px] text-white/50 font-mono">{matches.length} matches</span>
      </div>
      {topScorer && (
        <div className="flex items-center gap-1.5 ml-auto">
          <Trophy size={12} className="text-cyan-400/60" />
          <span className="text-[11px] text-cyan-400/60 font-mono truncate max-w-[200px]">
            {topScorer.title}
          </span>
        </div>
      )}
    </div>
  )
}

function ExpandedDetails({ hyp }) {
  const sections = [
    { label: 'Description', value: hyp.description },
    { label: 'Rationale',   value: hyp.rationale },
    { label: 'Proposal',    value: hyp.proposal },
    { label: 'Critique',    value: hyp.critique },
    { label: 'Evidence',    value: hyp.evidence },
  ]

  const validSections = sections.filter(function (s) { return s.value })

  if (validSections.length === 0) {
    return (
      <div className="px-4 py-3 text-[11px] text-white/20 italic">
        No additional details available for this hypothesis.
      </div>
    )
  }

  return (
    <div className="px-4 py-3 space-y-2 bg-white/[0.01] border-t border-white/[0.04]">
      {validSections.map(function (section) {
        return (
          <div key={section.label}>
            <span className="text-[10px] font-semibold text-white/30 uppercase tracking-wider">
              {section.label}
            </span>
            <p className="text-[11px] text-white/50 leading-relaxed mt-0.5">
              {section.value}
            </p>
          </div>
        )
      })}
    </div>
  )
}

function RecentMatches({ matches }) {
  const recent = matches.slice(-5).reverse()

  if (recent.length === 0) return null

  return (
    <div className="mt-4">
      <div className="flex items-center gap-2 mb-2">
        <Swords size={12} className="text-purple-400/50" />
        <span className="text-[10px] font-medium text-white/25 uppercase tracking-widest">
          Recent Matches
        </span>
      </div>
      <div className="space-y-1">
        {recent.map(function (match, i) {
          return (
            <div
              key={i}
              className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-white/[0.02] border border-white/[0.04] text-[11px] font-mono"
            >
              <span className="text-white/40 truncate max-w-[180px]">{match.a}</span>
              <span className="text-white/15">vs</span>
              <span className="text-white/40 truncate max-w-[180px]">{match.b}</span>
              {match.winner && (
                <>
                  <span className="text-white/15 ml-auto">-&gt;</span>
                  <span className="text-emerald-400/60 truncate max-w-[120px]">{match.winner}</span>
                </>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}

function WaitingPlaceholder() {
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

export default function HypothesisArena({ hypotheses, matches, isComplete, paperReady, runId, goal }) {
  const [sortKey, setSortKey] = useState('conservative')
  const [sortAsc, setSortAsc] = useState(false)
  const [expandedId, setExpandedId] = useState(null)

  const sorted = useMemo(function () {
    const scoreFn = SORT_KEYS[sortKey].fn
    const copy = [...hypotheses]
    copy.sort(function (a, b) {
      const diff = scoreFn(b) - scoreFn(a)
      return sortAsc ? -diff : diff
    })
    return copy
  }, [hypotheses, sortKey, sortAsc])

  const reviewed = hypotheses.filter(function (h) {
    return h.status === 'reviewed' || h.status === 'ranked'
  }).length

  if (hypotheses.length === 0 && !isComplete) {
    return <WaitingPlaceholder />
  }

  function handleSort(key) {
    if (sortKey === key) {
      setSortAsc(!sortAsc)
    } else {
      setSortKey(key)
      setSortAsc(false)
    }
  }

  function toggleExpand(id) {
    setExpandedId(expandedId === id ? null : id)
  }

  function renderSortIcon(key) {
    if (sortKey !== key) {
      return <ArrowUpDown size={10} className="text-white/15" />
    }
    return sortAsc
      ? <ChevronUp size={10} className="text-cyan-400" />
      : <ChevronDown size={10} className="text-cyan-400" />
  }

  return (
    <div className="space-y-4">
      {/* Header with paper download */}
      <div className="flex items-center justify-between">
        <SummaryBar hypotheses={hypotheses} matches={matches} reviewed={reviewed} />

        {isComplete && paperReady && runId && (
          <a
            href={`/api/paper/${runId}`}
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center gap-2 px-4 py-2 ml-3 rounded-xl bg-gradient-to-r from-emerald-500/20 to-cyan-500/20 border border-emerald-500/20 text-emerald-400 text-xs font-medium hover:border-emerald-500/30 transition shrink-0"
          >
            <Download size={13} />
            Download Paper
          </a>
        )}
      </div>

      {/* Research complete banner */}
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

      {/* Hypothesis table */}
      <div className="rounded-xl border border-white/[0.06] overflow-hidden">
        <table className="w-full text-left">
          <thead>
            <tr className="bg-white/[0.02] border-b border-white/[0.06]">
              <th className="px-3 py-2.5 text-[10px] font-semibold text-white/25 uppercase tracking-wider w-12">
                #
              </th>
              <th className="px-3 py-2.5 text-[10px] font-semibold text-white/25 uppercase tracking-wider">
                Title
              </th>
              {Object.entries(SORT_KEYS).map(function ([key, config]) {
                return (
                  <th
                    key={key}
                    onClick={function () { handleSort(key) }}
                    className="px-3 py-2.5 text-[10px] font-semibold text-white/25 uppercase tracking-wider cursor-pointer hover:text-white/40 transition select-none whitespace-nowrap"
                  >
                    <div className="flex items-center gap-1">
                      {config.label}
                      {renderSortIcon(key)}
                    </div>
                  </th>
                )
              })}
              <th className="px-3 py-2.5 text-[10px] font-semibold text-white/25 uppercase tracking-wider w-20">
                Status
              </th>
            </tr>
          </thead>
          <tbody>
            {sorted.map(function (hyp, i) {
              const isWinner = i === 0 && isComplete
              const isExpanded = expandedId === hyp.id
              const conservative = hyp.mu - 3 * hyp.sigma

              const rowBg = isWinner
                ? 'bg-emerald-500/[0.04] border-l-2 border-l-emerald-500/40'
                : 'border-l-2 border-l-transparent'

              return (
                <React.Fragment key={hyp.id}>
                  <tr
                    onClick={function () { toggleExpand(hyp.id) }}
                    className={`border-b border-white/[0.03] cursor-pointer hover:bg-white/[0.02] transition ${rowBg}`}
                  >
                    <td className="px-3 py-2.5">
                      <div className={`w-5 h-5 rounded flex items-center justify-center text-[10px] font-bold ${
                        isWinner
                          ? 'bg-emerald-500/20 text-emerald-400'
                          : 'bg-white/[0.04] text-white/25'
                      }`}>
                        {i + 1}
                      </div>
                    </td>
                    <td className="px-3 py-2.5">
                      <div className="flex items-center gap-2">
                        <span className="text-[11px] text-white/70 truncate max-w-[260px]">
                          {hyp.title}
                        </span>
                        {isWinner && <Award size={12} className="text-emerald-400 shrink-0" />}
                        {isExpanded
                          ? <ChevronUp size={11} className="text-white/20 shrink-0" />
                          : <ChevronDown size={11} className="text-white/20 shrink-0" />
                        }
                      </div>
                    </td>
                    <td className="px-3 py-2.5 text-[11px] font-mono text-cyan-400/60">
                      {conservative.toFixed(1)}
                    </td>
                    <td className="px-3 py-2.5 text-[11px] font-mono text-white/50">
                      {hyp.mu.toFixed(1)}
                    </td>
                    <td className="px-3 py-2.5 text-[11px] font-mono text-white/30">
                      {hyp.sigma.toFixed(2)}
                    </td>
                    <td className="px-3 py-2.5 text-[11px] font-mono text-purple-400/60">
                      {hyp.elo.toFixed(0)}
                    </td>
                    <td className="px-3 py-2.5 text-[11px] font-mono text-white/30">
                      {hyp.matches || 0}
                    </td>
                    <td className="px-3 py-2.5">
                      <span className={`text-[10px] font-medium px-2 py-0.5 rounded-full ${
                        hyp.status === 'ranked'
                          ? 'bg-emerald-500/10 text-emerald-400/70'
                          : hyp.status === 'reviewed'
                            ? 'bg-blue-500/10 text-blue-400/70'
                            : 'bg-white/[0.04] text-white/25'
                      }`}>
                        {hyp.status || 'pending'}
                      </span>
                    </td>
                  </tr>
                  {isExpanded && (
                    <tr className={rowBg}>
                      <td colSpan={8} className="p-0">
                        <ExpandedDetails hyp={hyp} />
                      </td>
                    </tr>
                  )}
                </React.Fragment>
              )
            })}
          </tbody>
        </table>
      </div>

      {/* Recent matches */}
      <RecentMatches matches={matches} />
    </div>
  )
}

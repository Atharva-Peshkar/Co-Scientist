import React, { useRef, useEffect, useState, useCallback, useMemo } from 'react'
import { ArrowDown, Search, AlertTriangle, AlertCircle, Info, Zap } from 'lucide-react'

const LEVEL_CONFIG = {
  system:  { color: 'text-white/30',        dot: 'bg-white/20' },
  info:    { color: 'text-blue-400/70',      dot: 'bg-blue-400' },
  success: { color: 'text-emerald-400/80',   dot: 'bg-emerald-400' },
  warning: { color: 'text-amber-400/80',     dot: 'bg-amber-400' },
  error:   { color: 'text-red-400/80',       dot: 'bg-red-400' },
  phase:   { color: 'text-purple-400/80',    dot: 'bg-purple-400' },
}

const FILTER_BUTTONS = [
  { key: 'all',     label: 'All',     icon: null },
  { key: 'info',    label: 'Info',    icon: Info },
  { key: 'warning', label: 'Warning', icon: AlertTriangle },
  { key: 'error',   label: 'Error',   icon: AlertCircle },
  { key: 'phase',   label: 'Phase',   icon: Zap },
]

function formatTimestamp(date) {
  const h = String(date.getHours()).padStart(2, '0')
  const m = String(date.getMinutes()).padStart(2, '0')
  const s = String(date.getSeconds()).padStart(2, '0')
  const ms = String(date.getMilliseconds()).padStart(3, '0')
  return `${h}:${m}:${s}.${ms}`
}

function LogEntry({ log }) {
  const config = LEVEL_CONFIG[log.level] || LEVEL_CONFIG.info
  const timestamp = formatTimestamp(log.ts)

  return (
    <div className="log-entry flex items-start gap-2 py-1.5 px-3 hover:bg-white/[0.02] transition group">
      <span className="text-[9px] text-white/15 font-mono shrink-0 mt-0.5 min-w-[72px]">
        {timestamp}
      </span>
      <div className={`w-1.5 h-1.5 rounded-full mt-1.5 shrink-0 ${config.dot}`} />
      <div className="min-w-0 flex-1">
        <p className={`text-[11px] leading-relaxed font-mono break-words ${config.color}`}>
          {log.message}
        </p>
      </div>
    </div>
  )
}

function FilterButton({ filter, isActive, onClick }) {
  const Icon = filter.icon
  const activeClass = isActive
    ? 'bg-white/[0.08] text-white/60 border-white/[0.12]'
    : 'bg-transparent text-white/20 border-white/[0.06] hover:text-white/40 hover:border-white/[0.1]'

  return (
    <button
      onClick={onClick}
      className={`flex items-center gap-1 px-2 py-1 rounded-md border text-[10px] font-medium transition ${activeClass}`}
    >
      {Icon && <Icon size={10} />}
      {filter.label}
    </button>
  )
}

export default function ActivityFeed({ logs, currentPhase, isRunning }) {
  const containerRef = useRef(null)
  const [autoScroll, setAutoScroll] = useState(true)
  const [activeFilters, setActiveFilters] = useState(new Set(['all']))
  const [searchQuery, setSearchQuery] = useState('')

  const handleScroll = useCallback(function () {
    const el = containerRef.current
    if (!el) return

    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight
    const isAtBottom = distanceFromBottom < 40

    setAutoScroll(isAtBottom)
  }, [])

  useEffect(function () {
    if (autoScroll && containerRef.current) {
      containerRef.current.scrollTop = containerRef.current.scrollHeight
    }
  }, [logs, autoScroll])

  function jumpToLatest() {
    if (containerRef.current) {
      containerRef.current.scrollTop = containerRef.current.scrollHeight
      setAutoScroll(true)
    }
  }

  function toggleFilter(key) {
    setActiveFilters(function (prev) {
      const next = new Set(prev)

      if (key === 'all') {
        return new Set(['all'])
      }

      next.delete('all')

      if (next.has(key)) {
        next.delete(key)
      } else {
        next.add(key)
      }

      if (next.size === 0) {
        return new Set(['all'])
      }

      return next
    })
  }

  const filteredLogs = useMemo(function () {
    return logs.filter(function (log) {
      const passesLevel = activeFilters.has('all') || activeFilters.has(log.level)
      if (!passesLevel) return false

      if (searchQuery) {
        const query = searchQuery.toLowerCase()
        const message = (log.message || '').toLowerCase()
        return message.includes(query)
      }

      return true
    })
  }, [logs, activeFilters, searchQuery])

  const errorCount = logs.filter(function (l) { return l.level === 'error' }).length
  const warnCount = logs.filter(function (l) { return l.level === 'warning' }).length

  return (
    <div className="flex flex-col h-full">
      {/* Header with counts */}
      <div className="px-4 py-3 border-b border-white/[0.04] shrink-0">
        <div className="flex items-center justify-between mb-2">
          <div className="flex items-center gap-2">
            {isRunning && <div className="w-1.5 h-1.5 rounded-full bg-cyan-400 status-live" />}
            <span className="text-[11px] font-semibold text-white/50 uppercase tracking-wider">
              Activity
            </span>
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
            <span className="text-[9px] font-mono text-white/15">{logs.length} total</span>
          </div>
        </div>

        {/* Filter toggles */}
        <div className="flex items-center gap-1 mb-2">
          {FILTER_BUTTONS.map(function (filter) {
            return (
              <FilterButton
                key={filter.key}
                filter={filter}
                isActive={activeFilters.has(filter.key)}
                onClick={function () { toggleFilter(filter.key) }}
              />
            )
          })}
        </div>

        {/* Search input */}
        <div className="relative">
          <Search size={11} className="absolute left-2.5 top-1/2 -translate-y-1/2 text-white/15" />
          <input
            type="text"
            value={searchQuery}
            onChange={function (e) { setSearchQuery(e.target.value) }}
            placeholder="Filter logs..."
            className="w-full bg-white/[0.03] border border-white/[0.06] rounded-lg pl-7 pr-3 py-1.5 text-[11px] text-white/60 font-mono placeholder:text-white/15 focus:outline-none focus:border-cyan-500/30 transition"
          />
          {searchQuery && (
            <span className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[9px] text-white/20 font-mono">
              {filteredLogs.length} found
            </span>
          )}
        </div>
      </div>

      {/* Log stream */}
      <div
        ref={containerRef}
        onScroll={handleScroll}
        className="flex-1 overflow-y-auto py-1 relative"
      >
        {filteredLogs.length === 0 ? (
          <div className="flex items-center justify-center h-full">
            <p className="text-[11px] text-white/10">
              {logs.length === 0 ? 'No activity yet' : 'No matching logs'}
            </p>
          </div>
        ) : (
          filteredLogs.map(function (log) {
            return <LogEntry key={log.id} log={log} />
          })
        )}
      </div>

      {/* Jump to latest button */}
      {!autoScroll && logs.length > 0 && (
        <div className="absolute bottom-2 left-1/2 -translate-x-1/2 z-10">
          <button
            onClick={jumpToLatest}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-cyan-500/20 border border-cyan-500/30 text-cyan-400 text-[10px] font-medium hover:bg-cyan-500/30 transition shadow-lg shadow-black/30"
          >
            <ArrowDown size={11} />
            Jump to latest
          </button>
        </div>
      )}
    </div>
  )
}

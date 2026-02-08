import React, { useState, useEffect } from 'react'
import { X, Plus, Clock, CheckCircle, Loader, FileText, ChevronRight } from 'lucide-react'

function StatusIcon({ status }) {
  if (status === 'running') {
    return <Loader size={12} className="text-cyan-400 animate-spin shrink-0" />
  }
  if (status === 'completed') {
    return <CheckCircle size={12} className="text-emerald-400/60 shrink-0" />
  }
  return <FileText size={12} className="text-white/20 shrink-0" />
}

function RunItem({ run, isActive, onSelect, onClose }) {
  const goalPreview = run.goal ? run.goal.slice(0, 60) : run.run_id

  function handleClick() {
    onSelect(run.run_id)
    onClose()
  }

  return (
    <button
      onClick={handleClick}
      className={`w-full text-left px-3 py-2.5 rounded-lg transition group ${
        isActive
          ? 'bg-cyan-500/10 border border-cyan-500/20'
          : 'hover:bg-white/[0.03] border border-transparent'
      }`}
    >
      <div className="flex items-center gap-2">
        <StatusIcon status={run.status} />
        <span className="text-[11px] text-white/60 truncate flex-1">
          {goalPreview}
        </span>
        <ChevronRight size={10} className="text-white/10 group-hover:text-white/30 transition shrink-0" />
      </div>
      <div className="flex items-center gap-2 mt-1 ml-5">
        <Clock size={9} className="text-white/15" />
        <span className="text-[9px] text-white/15 font-mono">{run.run_id}</span>
      </div>
    </button>
  )
}

export default function RunsSidebar({ open, onClose, onSelectRun, activeRunId, onNewResearch }) {
  const [runs, setRuns] = useState([])

  useEffect(() => {
    if (!open) return
    fetch('/api/runs')
      .then(r => r.json())
      .then(data => setRuns(data.runs || []))
      .catch(() => {})
  }, [open])

  if (!open) return null

  function handleNewResearch() {
    onNewResearch()
    onClose()
  }

  return (
    <>
      {/* Backdrop */}
      <div
        className="fixed inset-0 bg-black/40 backdrop-blur-sm z-40"
        onClick={onClose}
      />

      {/* Panel */}
      <div className="fixed left-0 top-0 bottom-0 w-72 bg-[#0a0a0e]/95 backdrop-blur-2xl border-r border-white/[0.04] z-50 flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-3 border-b border-white/[0.04]">
          <span className="text-xs font-semibold text-white/50 uppercase tracking-wider">
            Research Runs
          </span>
          <button
            onClick={onClose}
            className="p-1 rounded hover:bg-white/[0.06] text-white/30 hover:text-white/60 transition"
          >
            <X size={14} />
          </button>
        </div>

        {/* New Research */}
        <div className="p-3">
          <button
            onClick={handleNewResearch}
            className="w-full flex items-center gap-2 px-3 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500/10 to-purple-500/10 border border-cyan-500/15 text-white/70 text-xs font-medium hover:border-cyan-500/30 transition"
          >
            <Plus size={13} className="text-cyan-400" />
            New Research
          </button>
        </div>

        {/* Run list */}
        <div className="flex-1 overflow-y-auto px-2 pb-3">
          {runs.length === 0 ? (
            <p className="text-[11px] text-white/15 text-center mt-8">No previous runs</p>
          ) : (
            <div className="space-y-1">
              {runs.map(run => (
                <RunItem
                  key={run.run_id}
                  run={run}
                  isActive={run.run_id === activeRunId}
                  onSelect={onSelectRun}
                  onClose={onClose}
                />
              ))}
            </div>
          )}
        </div>
      </div>
    </>
  )
}

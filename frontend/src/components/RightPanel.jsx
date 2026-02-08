import React, { useState } from 'react'
import {
  BookOpen,
  Search,
  Lightbulb,
  Swords,
  Beaker,
  Scale,
  MessageSquare,
  Target,
  Info,
  Send,
  Check,
  AlertCircle,
} from 'lucide-react'

/* ------------------------------------------------------------------ */
/*  Live Stats                                                         */
/* ------------------------------------------------------------------ */

const STAT_ITEMS = [
  { key: 'papers', label: 'Papers', icon: BookOpen, color: 'text-blue-400' },
  { key: 'gaps', label: 'Gaps', icon: Search, color: 'text-purple-400' },
  { key: 'hypotheses', label: 'Hypotheses', icon: Lightbulb, color: 'text-amber-400' },
  { key: 'matches', label: 'Tournament', icon: Swords, color: 'text-pink-400' },
  { key: 'experiments', label: 'Experiments', icon: Beaker, color: 'text-cyan-400' },
  { key: 'verdicts', label: 'Verdicts', icon: Scale, color: 'text-emerald-400' },
]

function StatCell({ item, value, subCounts }) {
  const Icon = item.icon
  return (
    <div className="flex items-center gap-2 px-2 py-1.5 rounded-lg bg-white/[0.02]">
      <Icon size={12} className={`${item.color}/60 shrink-0`} />
      <div className="min-w-0">
        <p className="text-[9px] text-white/25 leading-none mb-0.5">{item.label}</p>
        <p className={`text-[12px] font-mono font-semibold ${item.color}/80 leading-none`}>
          {value ?? 0}
        </p>
        {subCounts && (
          <p className="text-[8px] text-white/20 font-mono mt-0.5 leading-none">
            {subCounts}
          </p>
        )}
      </div>
    </div>
  )
}

function LiveStats({ stats }) {
  return (
    <div className="px-4 py-3 border-b border-white/[0.04]">
      <span className="text-[10px] font-semibold text-white/30 uppercase tracking-widest">
        Live Stats
      </span>
      <div className="grid grid-cols-3 gap-1.5 mt-2.5">
        {STAT_ITEMS.map(item => {
          const value = stats[item.key]
          const sub = item.key === 'hypotheses' && stats.hypothesesPending != null
            ? `${stats.hypothesesPending} pending / ${stats.hypothesesReviewed ?? 0} reviewed`
            : null

          return <StatCell key={item.key} item={item} value={value} subCounts={sub} />
        })}
      </div>
    </div>
  )
}

/* ------------------------------------------------------------------ */
/*  Intervention Forms                                                 */
/* ------------------------------------------------------------------ */

function useSubmitForm(url, bodyBuilder) {
  const [status, setStatus] = useState('idle') // idle | sending | success | error
  const [errorMsg, setErrorMsg] = useState('')

  async function submit(formData) {
    setStatus('sending')
    setErrorMsg('')
    try {
      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(bodyBuilder(formData)),
      })
      if (!res.ok) throw new Error(`Server responded ${res.status}`)
      setStatus('success')
      setTimeout(() => setStatus('idle'), 2500)
      return true
    } catch (err) {
      setErrorMsg(err.message)
      setStatus('error')
      setTimeout(() => setStatus('idle'), 3500)
      return false
    }
  }

  return { status, errorMsg, submit }
}

function StatusBadge({ status, errorMsg }) {
  if (status === 'success') {
    return (
      <span className="flex items-center gap-1 text-[10px] text-emerald-400/80">
        <Check size={10} /> Submitted
      </span>
    )
  }
  if (status === 'error') {
    return (
      <span className="flex items-center gap-1 text-[10px] text-red-400/80">
        <AlertCircle size={10} /> {errorMsg || 'Failed'}
      </span>
    )
  }
  return null
}

function FeedbackForm({ runId, disabled }) {
  const [expanded, setExpanded] = useState(false)
  const [text, setText] = useState('')
  const { status, errorMsg, submit } = useSubmitForm(
    `/api/run/${runId}/feedback`,
    (data) => ({ feedback: data }),
  )

  async function handleSubmit() {
    if (!text.trim()) return
    const ok = await submit(text.trim())
    if (ok) setText('')
  }

  return (
    <div>
      <button
        onClick={() => setExpanded(!expanded)}
        disabled={disabled}
        className="w-full flex items-center gap-2 px-3 py-2 rounded-lg text-left text-[11px] font-medium text-white/50 hover:bg-white/[0.03] disabled:opacity-30 disabled:cursor-not-allowed transition"
      >
        <MessageSquare size={12} className="text-blue-400/60 shrink-0" />
        Send Feedback
      </button>
      {expanded && !disabled && (
        <div className="px-3 pb-2 space-y-2">
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Share observations or steer the research direction..."
            rows={3}
            className="w-full bg-white/[0.03] border border-white/[0.06] rounded-lg px-3 py-2 text-[11px] text-white/70 placeholder:text-white/15 resize-none focus:outline-none focus:border-cyan-500/20"
          />
          <div className="flex items-center justify-between">
            <StatusBadge status={status} errorMsg={errorMsg} />
            <button
              onClick={handleSubmit}
              disabled={!text.trim() || status === 'sending'}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-blue-500/10 border border-blue-500/20 text-blue-400 text-[10px] font-medium hover:bg-blue-500/20 disabled:opacity-30 disabled:cursor-not-allowed transition"
            >
              <Send size={10} />
              {status === 'sending' ? 'Sending...' : 'Submit'}
            </button>
          </div>
        </div>
      )}
    </div>
  )
}

function InjectHypothesisForm({ runId, disabled }) {
  const [expanded, setExpanded] = useState(false)
  const [title, setTitle] = useState('')
  const [description, setDescription] = useState('')
  const { status, errorMsg, submit } = useSubmitForm(
    `/api/run/${runId}/hypothesis`,
    (data) => ({
      title: data.title,
      description: data.description,
      rationale: data.description,
      proposal: data.title,
    }),
  )

  async function handleSubmit() {
    if (!title.trim() || !description.trim()) return
    const ok = await submit({ title: title.trim(), description: description.trim() })
    if (ok) {
      setTitle('')
      setDescription('')
    }
  }

  return (
    <div>
      <button
        onClick={() => setExpanded(!expanded)}
        disabled={disabled}
        className="w-full flex items-center gap-2 px-3 py-2 rounded-lg text-left text-[11px] font-medium text-white/50 hover:bg-white/[0.03] disabled:opacity-30 disabled:cursor-not-allowed transition"
      >
        <Lightbulb size={12} className="text-amber-400/60 shrink-0" />
        Inject Hypothesis
      </button>
      {expanded && !disabled && (
        <div className="px-3 pb-2 space-y-2">
          <input
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="Hypothesis title..."
            className="w-full bg-white/[0.03] border border-white/[0.06] rounded-lg px-3 py-2 text-[11px] text-white/70 placeholder:text-white/15 focus:outline-none focus:border-cyan-500/20"
          />
          <textarea
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="Describe the hypothesis, rationale, and proposed experiment..."
            rows={3}
            className="w-full bg-white/[0.03] border border-white/[0.06] rounded-lg px-3 py-2 text-[11px] text-white/70 placeholder:text-white/15 resize-none focus:outline-none focus:border-cyan-500/20"
          />
          <div className="flex items-center justify-between">
            <StatusBadge status={status} errorMsg={errorMsg} />
            <button
              onClick={handleSubmit}
              disabled={!title.trim() || !description.trim() || status === 'sending'}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-amber-500/10 border border-amber-500/20 text-amber-400 text-[10px] font-medium hover:bg-amber-500/20 disabled:opacity-30 disabled:cursor-not-allowed transition"
            >
              <Send size={10} />
              {status === 'sending' ? 'Sending...' : 'Inject'}
            </button>
          </div>
        </div>
      )}
    </div>
  )
}

function RefineGoalForm({ runId, disabled }) {
  const [expanded, setExpanded] = useState(false)
  const [text, setText] = useState('')
  const { status, errorMsg, submit } = useSubmitForm(
    `/api/run/${runId}/refine-goal`,
    (data) => ({ goal: data }),
  )

  async function handleSubmit() {
    if (!text.trim()) return
    const ok = await submit(text.trim())
    if (ok) setText('')
  }

  return (
    <div>
      <button
        onClick={() => setExpanded(!expanded)}
        disabled={disabled}
        className="w-full flex items-center gap-2 px-3 py-2 rounded-lg text-left text-[11px] font-medium text-white/50 hover:bg-white/[0.03] disabled:opacity-30 disabled:cursor-not-allowed transition"
      >
        <Target size={12} className="text-emerald-400/60 shrink-0" />
        Refine Goal
      </button>
      {expanded && !disabled && (
        <div className="px-3 pb-2 space-y-2">
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Revised research goal or narrowed focus..."
            rows={3}
            className="w-full bg-white/[0.03] border border-white/[0.06] rounded-lg px-3 py-2 text-[11px] text-white/70 placeholder:text-white/15 resize-none focus:outline-none focus:border-cyan-500/20"
          />
          <div className="flex items-center justify-between">
            <StatusBadge status={status} errorMsg={errorMsg} />
            <button
              onClick={handleSubmit}
              disabled={!text.trim() || status === 'sending'}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 text-[10px] font-medium hover:bg-emerald-500/20 disabled:opacity-30 disabled:cursor-not-allowed transition"
            >
              <Send size={10} />
              {status === 'sending' ? 'Sending...' : 'Submit'}
            </button>
          </div>
        </div>
      )}
    </div>
  )
}

function InterventionSection({ runId, isRunning }) {
  const disabled = !isRunning

  return (
    <div className="px-4 py-3">
      <div className="flex items-center gap-2 mb-2.5">
        <span className="text-[10px] font-semibold text-white/30 uppercase tracking-widest">
          Expert-in-the-Loop
        </span>
        <div className="group relative">
          <Info size={10} className="text-white/15 cursor-help" />
          <div className="absolute bottom-full left-1/2 -translate-x-1/2 mb-1.5 w-52 px-3 py-2 rounded-lg bg-[#1a1a22] border border-white/[0.08] opacity-0 pointer-events-none group-hover:opacity-100 transition-opacity z-10">
            <p className="text-[10px] text-white/50 leading-relaxed">
              Your inputs are picked up at the next supervisor iteration. The pipeline will
              incorporate feedback into its ongoing reasoning cycle.
            </p>
          </div>
        </div>
      </div>

      <div className="space-y-0.5">
        <FeedbackForm runId={runId} disabled={disabled} />
        <InjectHypothesisForm runId={runId} disabled={disabled} />
        <RefineGoalForm runId={runId} disabled={disabled} />
      </div>
    </div>
  )
}

/* ------------------------------------------------------------------ */
/*  RightPanel (exported)                                              */
/* ------------------------------------------------------------------ */

export default function RightPanel({ runId, isRunning, stats }) {
  const safeStats = stats || {}

  return (
    <div className="flex flex-col h-full">
      <LiveStats stats={safeStats} />
      <div className="flex-1 overflow-y-auto">
        <InterventionSection runId={runId} isRunning={isRunning} />
      </div>
    </div>
  )
}

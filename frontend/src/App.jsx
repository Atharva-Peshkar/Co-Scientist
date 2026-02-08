import { useState, useEffect, useRef, useCallback, useMemo, lazy, Suspense } from 'react'
import {
  ArrowRight, Square, Download, Clock, Zap, DollarSign,
  MessageSquare, Lightbulb, Target, Send, X, Plus, Trophy,
  ChevronDown, AlertCircle, Beaker, Swords,
} from 'lucide-react'

const GeometricScene = lazy(() => import('./components/GeometricScene.jsx'))

/* ═══════════════════════════════════════════════════════
   Constants
   ═══════════════════════════════════════════════════════ */

const WS_URL = 'ws://localhost:8000/ws/logs/'
const LOG_MAX = 2000

const PHASE_MAP = {
  ingest: 'literature_ingestion',
  mine_gaps: 'gap_mining',
  supervisor_loop: 'hypothesis_generation',
  generate: 'hypothesis_generation',
  reflect: 'hypothesis_generation',
  rank: 'hypothesis_generation',
  evolve: 'hypothesis_generation',
  meta_review: 'hypothesis_generation',
  experiment_design: 'experiment_design',
  adaptive_execute: 'experiment_execution',
  statistical_analysis: 'statistical_analysis',
  verdict_tribunal: 'verdict_analysis',
  visualization: 'visualization',
  multi_pass_paper: 'paper_writing',
  reproducibility_package: 'reproducibility',
  compile_pdf_remote: 'compiling',
}

const PHASE_DESCRIPTIONS = {
  literature_ingestion: 'Searching academic databases for relevant papers...',
  gap_mining: 'Analyzing literature to identify research gaps...',
  hypothesis_generation: 'Generating and evolving candidate hypotheses...',
  experiment_design: 'Designing experiments to test hypotheses...',
  experiment_execution: 'Running GPU-accelerated experiments...',
  statistical_analysis: 'Performing statistical analysis on results...',
  verdict_analysis: 'Evaluating evidence and rendering verdicts...',
  visualization: 'Generating figures and visualizations...',
  paper_writing: 'Writing the research paper...',
  reproducibility: 'Packaging code and data for reproducibility...',
  compiling: 'Compiling the final PDF...',
}

const EXAMPLES = [
  'Investigate whether lightweight channel-attention mechanisms improve accuracy on CIFAR-10 under 200K parameters',
  'Design self-supervised pre-training objectives for protein structure prediction that outperform contrastive methods',
  'Analyze if mixture-of-experts can match dense transformer performance with 10x fewer inference FLOPs',
  'Develop a curriculum learning approach for sim-to-real transfer in robotic manipulation tasks',
]

const LINE_COLORS = {
  warning: 'text-amber-400/60',
  system: 'text-violet-400/60',
  score_update: 'text-blue-400/50 font-mono',
  log: 'text-zinc-500',
}

/* ═══════════════════════════════════════════════════════
   Event classification
   ═══════════════════════════════════════════════════════ */

function classifyEvent(level, message) {
  if (!message) return null

  if (message.includes('HTTP Request: POST') || message.includes('HTTP Request: GET')) {
    return null
  }

  if (message.includes('Semantic Scholar') && message.includes('warning')) {
    return { type: 'search_warning', message }
  }

  if (level === 'phase') {
    const name = message.replace('Phase: ', '')
    return {
      type: 'phase',
      phase: name,
      label: name.replace(/_/g, ' ').toUpperCase(),
      description: PHASE_DESCRIPTIONS[name] || '',
    }
  }

  const hypMatch = message.match(/(?:Generated|Parsed) (\d+) hypotheses?/)
  if (hypMatch) {
    return { type: 'hypothesis', count: parseInt(hypMatch[1], 10), message }
  }

  if (message.match(/^Hypothesis \d+:/i) || message.match(/^H\d+:/)) {
    return { type: 'hypothesis_detail', message }
  }

  const matchResult = message.match(/Match: (.{1,60}) vs (.{1,60})/)
  if (matchResult) {
    return { type: 'match', a: matchResult[1].trim(), b: matchResult[2].trim(), message }
  }

  const winnerMatch = message.match(/Winner: (.+)/i)
  if (winnerMatch) {
    return { type: 'match_winner', winner: winnerMatch[1].trim(), message }
  }

  const expMatch = message.match(/Phase (\d+).*?(PASSED|FAILED)/i)
  if (expMatch) {
    return {
      type: 'experiment',
      phaseNum: expMatch[1],
      passed: expMatch[2].toUpperCase() === 'PASSED',
      message,
    }
  }

  if (level === 'error') return { type: 'error', message }
  if (level === 'success' && message.includes('complete')) return { type: 'complete', message }
  if (level === 'system') return { type: 'system', message }
  if (message.match(/mu[=:]\s*[\d.]+/i) || message.match(/sigma[=:]\s*[\d.]+/i)) {
    return { type: 'score_update', message }
  }
  if (level === 'warning') return { type: 'warning', message }

  return { type: 'log', message }
}

/* ═══════════════════════════════════════════════════════
   Time formatting
   ═══════════════════════════════════════════════════════ */

function formatElapsed(totalSeconds) {
  const h = Math.floor(totalSeconds / 3600)
  const m = Math.floor((totalSeconds % 3600) / 60)
  const s = totalSeconds % 60
  return (
    String(h).padStart(2, '0') + ':' +
    String(m).padStart(2, '0') + ':' +
    String(s).padStart(2, '0')
  )
}

function formatTimeAgo(ts) {
  const diff = Math.floor((Date.now() - ts.getTime()) / 1000)
  if (diff < 5) return 'just now'
  if (diff < 60) return `${diff}s ago`
  if (diff < 3600) return `${Math.floor(diff / 60)} min ago`
  return `${Math.floor(diff / 3600)}h ago`
}

function formatTimestamp(ts) {
  return ts.toTimeString().slice(0, 8)
}

/* ═══════════════════════════════════════════════════════
   Event Card Components
   ═══════════════════════════════════════════════════════ */

function PhaseCard({ event, ts }) {
  return (
    <div className="event-card phase anim-enter py-4">
      <div className="flex items-center justify-between mb-1">
        <span className="text-sm font-semibold uppercase tracking-wider text-blue-400">
          {event.label}
        </span>
        <span className="text-xs text-zinc-600">{formatTimeAgo(ts)}</span>
      </div>
      {event.description && (
        <p className="text-sm text-zinc-500">{event.description}</p>
      )}
    </div>
  )
}

function HypothesisCard({ event, ts }) {
  return (
    <div className="event-card hypothesis anim-enter py-3">
      <div className="bg-zinc-900/50 border border-zinc-800 rounded-lg p-4">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-amber-400">
            Hypothesis Generated
          </span>
          <span className="text-xs text-zinc-600">{formatTimeAgo(ts)}</span>
        </div>
        <p className="text-sm font-medium text-zinc-200">{event.message}</p>
        {event.count > 1 && (
          <div className="mt-2">
            <span className="text-xs px-2 py-0.5 rounded bg-amber-500/10 text-amber-400 font-mono">
              {event.count} candidates
            </span>
          </div>
        )}
      </div>
    </div>
  )
}

function HypothesisDetailCard({ event }) {
  return (
    <div className="event-card hypothesis anim-enter py-2">
      <div className="bg-zinc-900/30 border border-zinc-800/50 rounded-lg px-4 py-3">
        <div className="flex items-center gap-2 mb-1">
          <Lightbulb size={12} className="text-amber-400/60" />
          <span className="text-xs text-amber-400/60 uppercase tracking-wider">Hypothesis</span>
        </div>
        <p className="text-sm text-zinc-300">{event.message}</p>
      </div>
    </div>
  )
}

function MatchCard({ event, ts }) {
  return (
    <div className="event-card match anim-enter py-3">
      <div className="bg-zinc-900/50 border border-zinc-800 rounded-lg p-4">
        <div className="flex items-center justify-between mb-2">
          <div className="flex items-center gap-2">
            <Swords size={12} className="text-violet-400" />
            <span className="text-xs font-semibold uppercase tracking-wider text-violet-400">
              Tournament Match
            </span>
          </div>
          <span className="text-xs text-zinc-600">{formatTimeAgo(ts)}</span>
        </div>
        <div className="flex items-center gap-3 text-sm">
          <span className="text-zinc-300 font-medium truncate max-w-[180px]">{event.a}</span>
          <span className="text-zinc-600 text-xs">vs</span>
          <span className="text-zinc-300 font-medium truncate max-w-[180px]">{event.b}</span>
        </div>
      </div>
    </div>
  )
}

function MatchWinnerCard({ event, ts }) {
  return (
    <div className="event-card match anim-enter py-2">
      <div className="flex items-center gap-2 px-1">
        <Trophy size={12} className="text-violet-400" />
        <span className="text-xs text-violet-400/70">Winner:</span>
        <span className="text-sm text-zinc-300 font-medium truncate">{event.winner}</span>
        <span className="text-xs text-zinc-700 ml-auto">{formatTimeAgo(ts)}</span>
      </div>
    </div>
  )
}

function ExperimentCard({ event, ts }) {
  const { passed } = event
  return (
    <div className="event-card experiment anim-enter py-3">
      <div className={`bg-zinc-900/50 border rounded-lg p-4 ${passed ? 'border-cyan-800/40' : 'border-red-800/40'}`}>
        <div className="flex items-center justify-between mb-1">
          <div className="flex items-center gap-2">
            <Beaker size={12} className={passed ? 'text-cyan-400' : 'text-red-400'} />
            <span className={`text-xs font-semibold uppercase tracking-wider ${passed ? 'text-cyan-400' : 'text-red-400'}`}>
              Experiment Phase {event.phaseNum}: {passed ? 'Passed' : 'Failed'}
            </span>
          </div>
          <span className="text-xs text-zinc-600">{formatTimeAgo(ts)}</span>
        </div>
        <p className="text-sm text-zinc-400">{event.message}</p>
      </div>
    </div>
  )
}

function ErrorCard({ event, ts }) {
  return (
    <div className="event-card error anim-enter py-2">
      <div className="flex items-start gap-2 bg-red-500/5 border border-red-900/30 rounded-lg px-4 py-3">
        <AlertCircle size={14} className="text-red-400 shrink-0 mt-0.5" />
        <div className="min-w-0">
          <span className="text-xs text-red-400/70 uppercase tracking-wider">Error</span>
          <p className="text-sm text-red-300/80 break-words">{event.message}</p>
        </div>
        <span className="text-xs text-zinc-700 shrink-0 ml-auto">{formatTimeAgo(ts)}</span>
      </div>
    </div>
  )
}

function SimpleLineCard({ event, ts, type }) {
  const colorClass = LINE_COLORS[type] || LINE_COLORS.log
  return (
    <div className={`event-card ${type === 'log' ? 'anim-fade' : 'anim-enter'} py-1`}>
      <div className="flex items-start gap-2 text-xs">
        <span className="text-zinc-700 shrink-0">{formatTimestamp(ts)}</span>
        <span className={`break-words ${colorClass}`}>{event.message}</span>
      </div>
    </div>
  )
}

function SearchWarningGroup({ count }) {
  return (
    <div className="event-card anim-fade py-1">
      <div className="flex items-center gap-2 text-xs">
        <span className="text-amber-500/40">{count} search warnings (suppressed)</span>
      </div>
    </div>
  )
}

function CompleteCard({ runId }) {
  return (
    <div className="event-card success anim-enter py-4">
      <div className="bg-emerald-500/5 border border-emerald-800/40 rounded-xl p-6 text-center">
        <div className="inline-flex items-center justify-center w-10 h-10 rounded-full bg-emerald-500/10 mb-3">
          <Trophy size={20} className="text-emerald-400" />
        </div>
        <h3 className="text-lg font-semibold text-emerald-400 mb-1">Research Complete</h3>
        <p className="text-sm text-zinc-500 mb-4">
          The pipeline has finished. Your paper is ready for download.
        </p>
        <a
          href={`/api/paper/${runId}`}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-medium transition-colors"
        >
          <Download size={14} />
          Download Paper
        </a>
      </div>
    </div>
  )
}

/* ═══════════════════════════════════════════════════════
   Event renderer
   ═══════════════════════════════════════════════════════ */

function EventRenderer({ entry }) {
  const { classified, ts } = entry
  if (!classified) return null

  switch (classified.type) {
    case 'phase':
      return <PhaseCard event={classified} ts={ts} />
    case 'hypothesis':
      return <HypothesisCard event={classified} ts={ts} />
    case 'hypothesis_detail':
      return <HypothesisDetailCard event={classified} ts={ts} />
    case 'match':
      return <MatchCard event={classified} ts={ts} />
    case 'match_winner':
      return <MatchWinnerCard event={classified} ts={ts} />
    case 'experiment':
      return <ExperimentCard event={classified} ts={ts} />
    case 'error':
      return <ErrorCard event={classified} ts={ts} />
    case 'search_warning_group':
      return <SearchWarningGroup count={classified.count} />
    case 'complete':
      return null
    case 'warning':
    case 'system':
    case 'score_update':
    case 'log':
      return <SimpleLineCard event={classified} ts={ts} type={classified.type} />
    default:
      return null
  }
}

/* ═══════════════════════════════════════════════════════
   Intervention Panel
   ═══════════════════════════════════════════════════════ */

function InterventionPanel({ runId, goal, addLog, setGoal }) {
  const [open, setOpen] = useState(null)

  function handleFeedback(value) {
    fetch(`/api/run/${runId}/feedback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ feedback: value }),
    })
      .then(() => { addLog('success', 'Feedback sent.'); setOpen(null) })
      .catch((e) => addLog('error', e.message))
  }

  function handleHypothesis(title, description) {
    fetch(`/api/run/${runId}/hypothesis`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title, description, rationale: description, proposal: title }),
    })
      .then(() => { addLog('success', `Injected hypothesis: ${title}`); setOpen(null) })
      .catch((e) => addLog('error', e.message))
  }

  function handleRefineGoal(value) {
    fetch(`/api/run/${runId}/refine-goal`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ goal: value }),
    })
      .then(() => { addLog('success', 'Goal refined.'); setGoal(value); setOpen(null) })
      .catch((e) => addLog('error', e.message))
  }

  function toggle(key) {
    setOpen(open === key ? null : key)
  }

  function close() {
    setOpen(null)
  }

  return (
    <div className="fixed right-6 top-20 w-56 z-30">
      <div className="bg-zinc-900/80 backdrop-blur-sm border border-zinc-800 rounded-xl p-4">
        <p className="text-[10px] font-semibold text-zinc-500 uppercase tracking-widest mb-3">
          Intervene
        </p>
        <div className="space-y-2">
          <InterventionButton icon={MessageSquare} label="Feedback" active={open === 'feedback'} onClick={() => toggle('feedback')} />
          {open === 'feedback' && (
            <MiniForm placeholder="Share feedback with the pipeline..." color="blue" onSubmit={handleFeedback} onCancel={close} />
          )}

          <InterventionButton icon={Lightbulb} label="Hypothesis" active={open === 'hypothesis'} onClick={() => toggle('hypothesis')} />
          {open === 'hypothesis' && (
            <MiniHypothesisForm onSubmit={handleHypothesis} onCancel={close} />
          )}

          <InterventionButton icon={Target} label="Refine Goal" active={open === 'goal'} onClick={() => toggle('goal')} />
          {open === 'goal' && (
            <MiniForm placeholder="Revised research goal..." color="amber" initial={goal} onSubmit={handleRefineGoal} onCancel={close} />
          )}
        </div>
      </div>
    </div>
  )
}

function InterventionButton({ icon: Icon, label, active, onClick }) {
  return (
    <button
      onClick={onClick}
      className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-xs text-left transition-all ${
        active ? 'bg-zinc-800 text-zinc-300' : 'text-zinc-500 hover:bg-zinc-800/50 hover:text-zinc-400'
      }`}
    >
      <Icon size={13} className="shrink-0" />
      {label}
    </button>
  )
}

function MiniForm({ placeholder, color = 'blue', initial = '', onSubmit, onCancel }) {
  const [value, setValue] = useState(initial)
  const bgClass = color === 'blue'
    ? 'bg-blue-600 hover:bg-blue-500'
    : 'bg-amber-600 hover:bg-amber-500'

  return (
    <div className="anim-fade space-y-2 pt-1">
      <textarea
        value={value}
        onChange={(e) => setValue(e.target.value)}
        placeholder={placeholder}
        rows={3}
        autoFocus
        className="w-full bg-zinc-900 border border-zinc-700 rounded-lg text-xs text-zinc-300 placeholder:text-zinc-600 px-3 py-2 resize-none focus:outline-none focus:border-zinc-600"
      />
      <div className="flex gap-2">
        <button
          onClick={() => onSubmit(value)}
          disabled={!value.trim()}
          className={`px-3 py-1.5 rounded-md text-white text-[11px] font-medium transition ${bgClass} disabled:opacity-30`}
        >
          <Send size={10} className="inline mr-1" />Send
        </button>
        <button onClick={onCancel} className="px-2 py-1.5 text-zinc-600 hover:text-zinc-400 transition">
          <X size={13} />
        </button>
      </div>
    </div>
  )
}

function MiniHypothesisForm({ onSubmit, onCancel }) {
  const [title, setTitle] = useState('')
  const [desc, setDesc] = useState('')

  return (
    <div className="anim-fade space-y-2 pt-1">
      <input
        value={title}
        onChange={(e) => setTitle(e.target.value)}
        placeholder="Hypothesis title"
        autoFocus
        className="w-full bg-zinc-900 border border-zinc-700 rounded-lg text-xs text-zinc-300 placeholder:text-zinc-600 px-3 py-2 focus:outline-none focus:border-zinc-600"
      />
      <textarea
        value={desc}
        onChange={(e) => setDesc(e.target.value)}
        placeholder="Description / rationale"
        rows={2}
        className="w-full bg-zinc-900 border border-zinc-700 rounded-lg text-xs text-zinc-300 placeholder:text-zinc-600 px-3 py-2 resize-none focus:outline-none focus:border-zinc-600"
      />
      <div className="flex gap-2">
        <button
          onClick={() => onSubmit(title, desc)}
          disabled={!title.trim()}
          className="px-3 py-1.5 rounded-md bg-violet-600 hover:bg-violet-500 text-white text-[11px] font-medium transition disabled:opacity-30"
        >
          <Send size={10} className="inline mr-1" />Inject
        </button>
        <button onClick={onCancel} className="px-2 py-1.5 text-zinc-600 hover:text-zinc-400 transition">
          <X size={13} />
        </button>
      </div>
    </div>
  )
}

/* ═══════════════════════════════════════════════════════
   App
   ═══════════════════════════════════════════════════════ */

export default function App() {
  const [view, setView] = useState('idle')
  const [runId, setRunId] = useState(null)
  const [goal, setGoal] = useState('')
  const [events, setEvents] = useState([])
  const [phase, setPhase] = useState(null)
  const [progress, setProgress] = useState(0)
  const [elapsed, setElapsed] = useState(0)
  const [cost, setCost] = useState(0)
  const [llmCalls, setLlmCalls] = useState(0)
  const [paper, setPaper] = useState(false)
  const [searchWarnings, setSearchWarnings] = useState(0)
  const [userScrolled, setUserScrolled] = useState(false)

  const wsRef = useRef(null)
  const timerRef = useRef(null)
  const warningFlushRef = useRef(null)
  const startTime = useRef(null)
  const prevPhase = useRef(null)
  const feedRef = useRef(null)
  const feedEndRef = useRef(null)
  const lastWarningFlush = useRef(0)

  const isComplete = view === 'complete'
  const isRunning = view === 'running'

  const phaseName = useMemo(() => {
    if (isComplete) return 'Complete'
    if (!phase) return 'Initializing'
    return phase.replace(/_/g, ' ')
  }, [phase, isComplete])

  /* --- Core functions --- */

  const addEvent = useCallback(function addEvent(level, message) {
    // Count LLM calls even though we skip these from the feed
    if (message && message.includes('HTTP Request: POST')) {
      setLlmCalls((prev) => prev + 1)
      setCost((prev) => prev + 0.003)
      return
    }

    const classified = classifyEvent(level, message)
    if (!classified) return

    // Accumulate search warnings separately
    if (classified.type === 'search_warning') {
      setSearchWarnings((prev) => prev + 1)
      return
    }

    setEvents((prev) => {
      const next = [...prev, { id: Date.now() + Math.random(), ts: new Date(), classified }]
      return next.length > LOG_MAX ? next.slice(-LOG_MAX) : next
    })
  }, [])

  function flushSearchWarnings() {
    setSearchWarnings((current) => {
      if (current > lastWarningFlush.current) {
        lastWarningFlush.current = current
        setEvents((prev) => [
          ...prev,
          {
            id: Date.now() + Math.random(),
            ts: new Date(),
            classified: { type: 'search_warning_group', count: current },
          },
        ])
      }
      return current
    })
  }

  const handleWsMessage = useCallback(function handleWsMessage(data) {
    const mapped = data.phase ? (PHASE_MAP[data.phase] || data.phase) : null

    if (data.type === 'phase' || data.type === 'log') {
      if (mapped) {
        prevPhase.current = mapped
        setPhase(mapped)
      }
      if (typeof data.progress === 'number') {
        setProgress(data.progress)
      }
      if (data.type === 'log') {
        addEvent(data.level || 'info', data.message)
      } else {
        addEvent('phase', `Phase: ${mapped}`)
      }
    } else if (data.type === 'complete') {
      setView('complete')
      setPhase('complete')
      setProgress(1)
      setPaper(true)
      clearInterval(timerRef.current)
      clearInterval(warningFlushRef.current)
      addEvent('success', 'Pipeline complete.')
    } else if (data.type === 'error') {
      addEvent('error', data.message)
    }
  }, [addEvent])

  const connectWebSocket = useCallback(function connectWebSocket(id) {
    if (wsRef.current) wsRef.current.close()
    const socket = new WebSocket(WS_URL + id)
    socket.onopen = () => addEvent('system', 'Connected to pipeline.')
    socket.onmessage = (e) => handleWsMessage(JSON.parse(e.data))
    socket.onerror = () => addEvent('error', 'WebSocket connection error.')
    socket.onclose = () => { wsRef.current = null }
    wsRef.current = socket
  }, [addEvent, handleWsMessage])

  async function launch() {
    if (!goal.trim()) return

    setEvents([])
    setLlmCalls(0)
    setCost(0)
    setPaper(false)
    setPhase(null)
    setProgress(0)
    setSearchWarnings(0)
    setUserScrolled(false)
    prevPhase.current = null
    lastWarningFlush.current = 0

    setView('running')
    startTime.current = Date.now()
    setElapsed(0)
    timerRef.current = setInterval(() => {
      setElapsed(Math.floor((Date.now() - startTime.current) / 1000))
    }, 1000)
    warningFlushRef.current = setInterval(flushSearchWarnings, 10000)

    addEvent('system', 'Launching research pipeline...')

    try {
      const response = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ goal: goal.trim() }),
      })
      const data = await response.json()
      if (!data.run_id) throw new Error(data.error || 'Launch failed')
      setRunId(data.run_id)
      connectWebSocket(data.run_id)
    } catch (err) {
      setView('idle')
      clearInterval(timerRef.current)
      clearInterval(warningFlushRef.current)
      addEvent('error', err.message)
    }
  }

  function stop() {
    if (runId) {
      fetch(`/api/run/${runId}`, { method: 'DELETE' }).catch(() => {})
    }
    if (wsRef.current) wsRef.current.close()
    clearInterval(timerRef.current)
    clearInterval(warningFlushRef.current)
    setView('idle')
    addEvent('warning', 'Pipeline stopped by user.')
  }

  function resetToIdle() {
    setView('idle')
    setGoal('')
    setRunId(null)
    setEvents([])
  }

  /* --- Auto-scroll --- */

  function handleFeedScroll() {
    const el = feedRef.current
    if (!el) return
    setUserScrolled(el.scrollHeight - el.scrollTop - el.clientHeight >= 80)
  }

  function jumpToLatest() {
    if (feedEndRef.current) {
      feedEndRef.current.scrollIntoView({ behavior: 'smooth' })
      setUserScrolled(false)
    }
  }

  useEffect(() => {
    if (!userScrolled && feedEndRef.current) {
      feedEndRef.current.scrollIntoView({ behavior: 'smooth' })
    }
  }, [events, userScrolled])

  useEffect(() => {
    return () => {
      if (wsRef.current) wsRef.current.close()
      clearInterval(timerRef.current)
      clearInterval(warningFlushRef.current)
    }
  }, [])

  /* ─────────────────────────────────────────────────────
     IDLE STATE
     ───────────────────────────────────────────────────── */

  if (view === 'idle') {
    return (
      <div className="h-screen relative bg-[#09090b] overflow-hidden">
        <Suspense fallback={<div className="ambient" />}><GeometricScene dimmed={false} /></Suspense>

        <div className="absolute top-5 left-6 z-10 flex items-center gap-2">
          <div className="w-1.5 h-1.5 rounded-full bg-blue-500" />
          <span className="text-[11px] font-medium text-zinc-600 uppercase tracking-[0.2em]">
            Co-Scientist
          </span>
        </div>

        <div className="absolute bottom-4 right-6 z-10">
          <span className="text-[10px] text-zinc-700">v2.0</span>
        </div>

        <div className="absolute inset-0 z-10 flex items-center justify-center">
          <div className="w-full max-w-2xl px-6">
            <div className="anim-enter mb-14 text-center">
              <h1 className="text-4xl font-semibold leading-tight tracking-tight text-white mb-4">
                What would you like to{' '}
                <span className="bg-gradient-to-r from-blue-400 to-violet-400 bg-clip-text text-transparent">
                  investigate?
                </span>
              </h1>
              <p className="text-sm text-zinc-500 max-w-md mx-auto">
                Describe a research question. The system will search literature,
                generate hypotheses, run experiments, and write a full paper.
              </p>
            </div>

            <div className="anim-enter d2 mb-5">
              <div className="bg-zinc-900 border border-zinc-800 rounded-xl overflow-hidden focus-within:border-zinc-700 focus-within:ring-1 focus-within:ring-blue-500/20 transition-all">
                <textarea
                  value={goal}
                  onChange={(e) => setGoal(e.target.value)}
                  placeholder="e.g. Investigate whether attention mechanisms improve robustness in ultra-lightweight CNNs..."
                  rows={3}
                  className="w-full bg-transparent text-[15px] text-zinc-200 placeholder:text-zinc-600 px-5 pt-4 pb-2 resize-none focus:outline-none"
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) launch()
                  }}
                />
                <div className="flex items-center justify-between px-4 pb-3">
                  <span className="text-[11px] text-zinc-600">Ctrl+Enter to launch</span>
                  <button
                    onClick={launch}
                    disabled={!goal.trim()}
                    className="flex items-center gap-2 px-5 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-medium transition-colors disabled:opacity-20 disabled:pointer-events-none"
                  >
                    Launch <ArrowRight size={14} />
                  </button>
                </div>
              </div>
            </div>

            <div className="anim-enter d4 space-y-2">
              {EXAMPLES.map((example, i) => (
                <button
                  key={i}
                  onClick={() => setGoal(example)}
                  className="w-full text-left px-4 py-3 rounded-lg border border-transparent hover:border-zinc-800 hover:bg-zinc-900/50 transition-all group"
                >
                  <div className="flex items-center gap-3">
                    <ArrowRight size={12} className="text-zinc-700 group-hover:text-blue-400 transition-colors shrink-0" />
                    <span className="text-[13px] text-zinc-500 group-hover:text-zinc-300 transition-colors">
                      {example}
                    </span>
                  </div>
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    )
  }

  /* ─────────────────────────────────────────────────────
     RUNNING / COMPLETE STATE
     ───────────────────────────────────────────────────── */

  const visibleEvents = events.filter(
    (entry) => entry.classified && entry.classified.type !== 'search_warning'
  )

  return (
    <div className="h-screen flex flex-col bg-[#09090b]">
      <Suspense fallback={<div className="ambient" />}><GeometricScene dimmed={true} /></Suspense>

      {/* Fixed top bar */}
      <header className="h-12 border-b border-zinc-800/50 flex items-center px-5 gap-4 shrink-0 relative z-20 bg-[#09090b]/90 backdrop-blur-sm">
        <div className="flex items-center gap-2.5">
          <div className={`w-2 h-2 rounded-full ${isComplete ? 'bg-emerald-500' : 'bg-blue-500 anim-pulse'}`} />
          <span className="text-[11px] font-medium text-zinc-500 uppercase tracking-[0.15em]">Co-Scientist</span>
          <div className="h-4 w-px bg-zinc-800" />
          <span className="text-xs text-zinc-400 capitalize">{phaseName}</span>
        </div>

        <div className="flex-1 flex justify-center">
          <div className="w-48 h-1 bg-zinc-800 rounded-full overflow-hidden">
            <div
              className={`h-full rounded-full transition-all duration-700 ${isComplete ? 'bg-emerald-500' : 'bg-blue-500'}`}
              style={{ width: `${progress * 100}%` }}
            />
          </div>
        </div>

        <div className="flex items-center gap-4 text-xs font-mono">
          <span className="text-zinc-500 flex items-center gap-1.5">
            <Clock size={12} className="text-zinc-600" />{formatElapsed(elapsed)}
          </span>
          <span className="text-zinc-500 flex items-center gap-1.5">
            <Zap size={12} className="text-zinc-600" />{llmCalls}
          </span>
          <span className={`flex items-center gap-1.5 ${cost > 5 ? 'text-amber-400' : 'text-zinc-500'}`}>
            <DollarSign size={12} />${cost.toFixed(2)}
          </span>
        </div>

        <div className="h-4 w-px bg-zinc-800" />

        {isComplete && paper && (
          <a
            href={`/api/paper/${runId}`}
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-emerald-500/10 text-emerald-400 text-[11px] font-medium hover:bg-emerald-500/20 transition"
          >
            <Download size={12} /> Paper
          </a>
        )}
        {isRunning && (
          <button onClick={stop} className="flex items-center gap-1.5 px-3 py-1.5 rounded-md text-zinc-400 text-[11px] hover:bg-zinc-800 transition">
            <Square size={10} /> Stop
          </button>
        )}
        {isComplete && (
          <button onClick={resetToIdle} className="flex items-center gap-1.5 px-3 py-1.5 rounded-md text-zinc-400 text-[11px] hover:bg-zinc-800 transition">
            <Plus size={12} /> New
          </button>
        )}
      </header>

      {/* Main content area */}
      <div className="flex-1 relative overflow-hidden">
        <main ref={feedRef} onScroll={handleFeedScroll} className="h-full overflow-y-auto">
          <div className="max-w-3xl mx-auto px-6 py-8">
            <div className="mb-8 anim-enter">
              <p className="text-[10px] font-semibold text-zinc-600 uppercase tracking-widest mb-2">Research Goal</p>
              <p className="text-lg text-zinc-300 leading-relaxed">{goal}</p>
            </div>

            <div className="space-y-1">
              {visibleEvents.map((entry) => (
                <EventRenderer key={entry.id} entry={entry} />
              ))}
              {searchWarnings > 0 && <SearchWarningGroup count={searchWarnings} />}
              {isComplete && <CompleteCard runId={runId} />}
              <div ref={feedEndRef} className="h-4" />
            </div>
          </div>
        </main>

        {userScrolled && (isRunning || isComplete) && (
          <button
            onClick={jumpToLatest}
            className="fixed bottom-6 left-1/2 -translate-x-1/2 z-30 flex items-center gap-2 px-4 py-2 rounded-full bg-zinc-800 border border-zinc-700 text-zinc-300 text-xs font-medium hover:bg-zinc-700 transition-all shadow-lg anim-fade"
          >
            <ChevronDown size={14} />
            Jump to latest
          </button>
        )}

        {isRunning && (
          <InterventionPanel runId={runId} goal={goal} addLog={addEvent} setGoal={setGoal} />
        )}
      </div>
    </div>
  )
}

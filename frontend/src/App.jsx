import React, {
  useState,
  useEffect,
  useRef,
  useCallback,
  useMemo,
  lazy,
  Suspense,
} from 'react'
import {
  Rocket,
  Square,
  Download,
  Clock,
  DollarSign,
  Brain,
  Activity,
  Atom,
  BookOpen,
  Search,
  Eye,
  Lightbulb,
  Swords,
  FlaskConical,
  BarChart3,
  Gavel,
  Image,
  FileText,
  PackageCheck,
  Printer,
  ChevronRight,
  MessageSquarePlus,
  PlusCircle,
  RefreshCw,
  Sparkles,
  Zap,
  Globe,
  Dna,
  Send,
  X,
} from 'lucide-react'

const NeuralBackground = lazy(() => import('./components/NeuralBackground.jsx'))

/* ═══════════════════════════════════════════════════════════════════
   CONSTANTS
   ═══════════════════════════════════════════════════════════════════ */

const LOG_BUFFER_SIZE = 2000
const RECONNECT_DELAY_MS = 3000
const COST_PER_LLM_CALL = 0.003

const PHASE_MAP = {
  ingest: 'literature_ingestion',
  mine_gaps: 'gap_mining',
  supervisor_loop: 'hypothesis_generation',
  generate: 'hypothesis_generation',
  reflect: 'reflection',
  rank: 'tournament',
  evolve: 'evolution',
  meta_review: 'meta_review',
  experiment_design: 'experiment_design',
  adaptive_execute: 'experiment_execution',
  statistical_analysis: 'statistical_analysis',
  verdict_tribunal: 'verdict_analysis',
  visualization: 'visualization',
  multi_pass_paper: 'paper_writing',
  reproducibility_package: 'reproducibility',
  compile_pdf_remote: 'compiling',
}

const PIPELINE_NODES = [
  { id: 'literature_ingestion', label: 'Ingest', icon: BookOpen },
  { id: 'gap_mining', label: 'Gaps', icon: Search },
  { id: 'hypothesis_generation', label: 'Supervisor', icon: Eye },
  { id: 'experiment_design', label: 'Design', icon: Lightbulb },
  { id: 'experiment_execution', label: 'Execute', icon: FlaskConical },
  { id: 'statistical_analysis', label: 'Statistics', icon: BarChart3 },
  { id: 'verdict_analysis', label: 'Verdict', icon: Gavel },
  { id: 'visualization', label: 'Figures', icon: Image },
  { id: 'paper_writing', label: 'Paper', icon: FileText },
  { id: 'reproducibility', label: 'Reproduce', icon: PackageCheck },
  { id: 'compiling', label: 'Compile', icon: Printer },
]

const EXAMPLE_PROMPTS = [
  {
    icon: Dna,
    text: 'Investigate novel CRISPR-Cas13 mechanisms for selective RNA degradation in neurodegenerative disease models',
  },
  {
    icon: Atom,
    text: 'Design a room-temperature superconductor screening pipeline using high-throughput DFT and machine learning potentials',
  },
  {
    icon: Globe,
    text: 'Analyze satellite-derived SAR interferometry for sub-centimeter crustal deformation monitoring across tectonic boundaries',
  },
  {
    icon: Brain,
    text: 'Develop a transformer architecture for multi-modal protein structure prediction from cryo-EM density maps',
  },
]

/* ═══════════════════════════════════════════════════════════════════
   HELPERS
   ═══════════════════════════════════════════════════════════════════ */

function createLogEntry(level, message) {
  return {
    id: Date.now() + Math.random(),
    ts: new Date(),
    level,
    message,
  }
}

function createHypothesis(index) {
  return {
    id: `h-${Date.now()}-${index}`,
    title: `Hypothesis ${index + 1}`,
    mu: 25.0,
    sigma: 8.333,
    status: 'pending',
  }
}

function formatElapsed(totalSeconds) {
  const h = Math.floor(totalSeconds / 3600)
  const m = Math.floor((totalSeconds % 3600) / 60)
  const s = totalSeconds % 60
  const pad = (n) => String(n).padStart(2, '0')
  return `${pad(h)}:${pad(m)}:${pad(s)}`
}

function formatTimestamp(date) {
  const pad = (n) => String(n).padStart(2, '0')
  return `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`
}

function getCostColor(cost) {
  if (cost < 1) return 'text-emerald-400 glow-green'
  if (cost < 5) return 'text-amber-400'
  return 'text-red-400'
}

function getLogDotColor(level) {
  if (level === 'error') return 'bg-red-400'
  if (level === 'warning') return 'bg-amber-400'
  if (level === 'success') return 'bg-emerald-400'
  if (level === 'phase') return 'bg-cyan-400'
  if (level === 'system') return 'bg-purple-400'
  return 'bg-white/30'
}

function getNodeStatus(nodeId, currentPhase, completedPhases) {
  if (completedPhases.has(nodeId)) return 'done'
  if (nodeId === currentPhase) return 'active'
  return 'idle'
}

/* ═══════════════════════════════════════════════════════════════════
   MAIN APP COMPONENT
   ═══════════════════════════════════════════════════════════════════ */

export default function App() {
  // -- State machine: idle | running | complete --
  const [view, setView] = useState('idle')

  // -- Run state --
  const [runId, setRunId] = useState(null)
  const [goal, setGoal] = useState('')
  const [constraints, setConstraints] = useState('')

  // -- Pipeline telemetry --
  const [logs, setLogs] = useState([])
  const [currentPhase, setCurrentPhase] = useState(null)
  const [progress, setProgress] = useState(0)
  const [hypotheses, setHypotheses] = useState([])
  const [matches, setMatches] = useState([])
  const [completedPhases, setCompletedPhases] = useState(new Set())

  // -- Cost / timing --
  const [elapsedSec, setElapsedSec] = useState(0)
  const [tokenCost, setTokenCost] = useState(0)
  const [llmCalls, setLlmCalls] = useState(0)
  const [paperReady, setPaperReady] = useState(false)

  // -- Intervention UI --
  const [interventionOpen, setInterventionOpen] = useState(null)
  const [interventionLoading, setInterventionLoading] = useState(false)

  // -- Refs --
  const wsRef = useRef(null)
  const timerRef = useRef(null)
  const startTimeRef = useRef(null)
  const reconnectTimerRef = useRef(null)
  const shouldReconnectRef = useRef(false)
  const logEndRef = useRef(null)
  const prevPhaseRef = useRef(null)

  /* ────────────────────────────────────────────
     Log management
     ──────────────────────────────────────────── */

  const addLog = useCallback(function addLog(level, message) {
    setLogs(function (prev) {
      const entry = createLogEntry(level, message)
      const next = [...prev, entry]
      if (next.length > LOG_BUFFER_SIZE) {
        return next.slice(next.length - LOG_BUFFER_SIZE)
      }
      return next
    })
  }, [])

  /* ────────────────────────────────────────────
     Hypothesis & match parsing from log text
     ──────────────────────────────────────────── */

  const parseLogMessage = useCallback(function parseLogMessage(msg) {
    if (!msg) return

    // "Generated N hypotheses"
    const generatedMatch = msg.match(/Generated (\d+) hypotheses/)
    if (generatedMatch) {
      const count = parseInt(generatedMatch[1], 10)
      setHypotheses(function (prev) {
        const newHyps = []
        for (let i = 0; i < count; i++) {
          newHyps.push(createHypothesis(prev.length + i))
        }
        return [...prev, ...newHyps]
      })
    }

    // "Parsed N hypotheses from LLM"
    const parsedMatch = msg.match(/Parsed (\d+) hypotheses/)
    if (parsedMatch) {
      const count = parseInt(parsedMatch[1], 10)
      setHypotheses(function (prev) {
        if (prev.length >= count) return prev
        const newHyps = []
        for (let i = 0; i < count - prev.length; i++) {
          newHyps.push(createHypothesis(prev.length + i))
        }
        return [...prev, ...newHyps]
      })
    }

    // "Match: X vs Y -> winner" with TrueSkill scores
    const matchPattern = /Match: (.{1,40}) vs (.{1,40}) .+ A: .+=(.+?) .+=(.+?) \| B: .+=(.+?) .+=(.+)/
    const tournamentMatch = msg.match(matchPattern)
    if (tournamentMatch) {
      setMatches(function (prev) {
        return [...prev, { a: tournamentMatch[1].trim(), b: tournamentMatch[2].trim() }]
      })

      const muAMatch = msg.match(/A: .*?(\d+\.\d+)/)
      const muBMatch = msg.match(/B: .*?(\d+\.\d+)/)
      const sigmaAMatch = msg.match(/A: .*?=\d+\.\d+ .+=(\d+\.\d+)/)
      const sigmaBMatch = msg.match(/B: .*?=\d+\.\d+ .+=(\d+\.\d+)/)
      const muA = parseFloat(muAMatch ? muAMatch[1] : '25')
      const muB = parseFloat(muBMatch ? muBMatch[1] : '25')
      const sigA = parseFloat(sigmaAMatch ? sigmaAMatch[1] : '8.333')
      const sigB = parseFloat(sigmaBMatch ? sigmaBMatch[1] : '8.333')

      setHypotheses(function (prev) {
        return prev.map(function (h) {
          if (h.title.includes(tournamentMatch[1].trim().slice(0, 15))) {
            return { ...h, mu: muA, sigma: sigA }
          }
          if (h.title.includes(tournamentMatch[2].trim().slice(0, 15))) {
            return { ...h, mu: muB, sigma: sigB }
          }
          return h
        })
      })
    }

    // Track LLM calls
    if (msg.includes('HTTP Request: POST')) {
      setLlmCalls(function (prev) { return prev + 1 })
      setTokenCost(function (prev) { return prev + COST_PER_LLM_CALL })
    }
  }, [])

  /* ────────────────────────────────────────────
     WebSocket message handler
     ──────────────────────────────────────────── */

  const handleWsMessage = useCallback(function handleWsMessage(data) {
    if (data.type === 'phase') {
      const mapped = PHASE_MAP[data.phase] || data.phase
      if (prevPhaseRef.current && prevPhaseRef.current !== mapped) {
        setCompletedPhases(function (prev) {
          const next = new Set(prev)
          next.add(prevPhaseRef.current)
          return next
        })
      }
      prevPhaseRef.current = mapped
      setCurrentPhase(mapped)
      if (typeof data.progress === 'number') setProgress(data.progress)
      addLog('phase', `Phase: ${mapped}`)
      return
    }

    if (data.type === 'log') {
      const phase = data.phase ? (PHASE_MAP[data.phase] || data.phase) : null
      if (phase) {
        if (prevPhaseRef.current && prevPhaseRef.current !== phase) {
          setCompletedPhases(function (prev) {
            const next = new Set(prev)
            next.add(prevPhaseRef.current)
            return next
          })
        }
        prevPhaseRef.current = phase
        setCurrentPhase(phase)
      }
      if (typeof data.progress === 'number') setProgress(data.progress)
      addLog(data.level || 'info', data.message)
      parseLogMessage(data.message || '')
      return
    }

    if (data.type === 'complete') {
      setView('complete')
      setCurrentPhase('complete')
      setProgress(1)
      setPaperReady(true)
      shouldReconnectRef.current = false
      clearInterval(timerRef.current)
      setCompletedPhases(function () {
        return new Set(PIPELINE_NODES.map(function (n) { return n.id }))
      })
      addLog('success', 'Research pipeline completed successfully.')
      return
    }

    if (data.type === 'error') {
      addLog('error', data.message)
    }
  }, [addLog, parseLogMessage])

  /* ────────────────────────────────────────────
     WebSocket connection with auto-reconnect
     ──────────────────────────────────────────── */

  const disconnectWs = useCallback(function disconnectWs() {
    shouldReconnectRef.current = false
    clearTimeout(reconnectTimerRef.current)
    if (wsRef.current) {
      wsRef.current.close()
      wsRef.current = null
    }
  }, [])

  const connectWs = useCallback(function connectWs(targetId) {
    disconnectWs()
    shouldReconnectRef.current = true

    function attempt() {
      if (!shouldReconnectRef.current) return
      const ws = new WebSocket(`ws://localhost:8000/ws/logs/${targetId}`)

      ws.onopen = function () {
        addLog('system', 'Telemetry link established.')
      }
      ws.onmessage = function (event) {
        const parsed = JSON.parse(event.data)
        handleWsMessage(parsed)
      }
      ws.onerror = function () {
        addLog('error', 'WebSocket connection error.')
      }
      ws.onclose = function () {
        wsRef.current = null
        if (shouldReconnectRef.current) {
          addLog('warning', `Link lost. Reconnecting in ${RECONNECT_DELAY_MS / 1000}s...`)
          reconnectTimerRef.current = setTimeout(attempt, RECONNECT_DELAY_MS)
        }
      }
      wsRef.current = ws
    }

    attempt()
  }, [disconnectWs, addLog, handleWsMessage])

  /* ────────────────────────────────────────────
     Timer
     ──────────────────────────────────────────── */

  function startTimer() {
    clearInterval(timerRef.current)
    startTimeRef.current = Date.now()
    setElapsedSec(0)
    timerRef.current = setInterval(function () {
      setElapsedSec(Math.floor((Date.now() - startTimeRef.current) / 1000))
    }, 1000)
  }

  function stopTimer() {
    clearInterval(timerRef.current)
  }

  /* ────────────────────────────────────────────
     State reset
     ──────────────────────────────────────────── */

  function resetRunState() {
    setLogs([])
    setHypotheses([])
    setMatches([])
    setLlmCalls(0)
    setTokenCost(0)
    setPaperReady(false)
    setCurrentPhase(null)
    setProgress(0)
    setCompletedPhases(new Set())
    setInterventionOpen(null)
    prevPhaseRef.current = null
  }

  /* ────────────────────────────────────────────
     Launch / Stop handlers
     ──────────────────────────────────────────── */

  async function handleLaunch() {
    if (!goal.trim()) return
    resetRunState()
    setView('running')
    setCurrentPhase('initializing')
    startTimer()
    addLog('system', 'Initiating Co-Scientist autonomous pipeline...')

    try {
      const res = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ goal: goal.trim(), constraints: constraints.trim() }),
      })
      const data = await res.json()

      if (!data.run_id) {
        throw new Error(data.error || 'Failed to start run')
      }

      setRunId(data.run_id)
      connectWs(data.run_id)
      addLog('info', `Run ${data.run_id} initialized.`)
    } catch (err) {
      setView('idle')
      stopTimer()
      addLog('error', `Launch failed: ${err.message}`)
    }
  }

  async function handleStop() {
    if (runId) {
      try {
        await fetch(`/api/run/${runId}`, { method: 'DELETE' })
      } catch {
        // Swallow errors on abort
      }
    }
    disconnectWs()
    stopTimer()
    setView('idle')
    setCurrentPhase(null)
    addLog('warning', 'Pipeline terminated by operator.')
  }

  function handleNewResearch() {
    disconnectWs()
    stopTimer()
    resetRunState()
    setView('idle')
    setRunId(null)
    setGoal('')
    setConstraints('')
  }

  /* ────────────────────────────────────────────
     Intervention handlers
     ──────────────────────────────────────────── */

  async function handleSubmitFeedback(feedback) {
    if (!runId || !feedback.trim()) return
    setInterventionLoading(true)
    try {
      await fetch(`/api/run/${runId}/feedback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ feedback }),
      })
      addLog('success', `Feedback injected: "${feedback.slice(0, 80)}..."`)
      setInterventionOpen(null)
    } catch (err) {
      addLog('error', `Feedback failed: ${err.message}`)
    }
    setInterventionLoading(false)
  }

  async function handleSubmitHypothesis(title, description, rationale, proposal) {
    if (!runId || !title.trim()) return
    setInterventionLoading(true)
    try {
      await fetch(`/api/run/${runId}/hypothesis`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title, description, rationale, proposal }),
      })
      addLog('success', `Hypothesis injected: "${title}"`)
      setInterventionOpen(null)
      setHypotheses(function (prev) {
        return [...prev, {
          id: `h-injected-${Date.now()}`,
          title,
          mu: 25.0,
          sigma: 8.333,
          status: 'injected',
        }]
      })
    } catch (err) {
      addLog('error', `Hypothesis injection failed: ${err.message}`)
    }
    setInterventionLoading(false)
  }

  async function handleRefineGoal(newGoal) {
    if (!runId || !newGoal.trim()) return
    setInterventionLoading(true)
    try {
      await fetch(`/api/run/${runId}/refine-goal`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ goal: newGoal }),
      })
      setGoal(newGoal)
      addLog('success', `Goal refined: "${newGoal.slice(0, 80)}..."`)
      setInterventionOpen(null)
    } catch (err) {
      addLog('error', `Goal refinement failed: ${err.message}`)
    }
    setInterventionLoading(false)
  }

  /* ────────────────────────────────────────────
     Auto-scroll logs
     ──────────────────────────────────────────── */

  useEffect(function () {
    if (logEndRef.current) {
      logEndRef.current.scrollIntoView({ behavior: 'smooth' })
    }
  }, [logs])

  /* ────────────────────────────────────────────
     Cleanup on unmount
     ──────────────────────────────────────────── */

  useEffect(function () {
    return function () {
      disconnectWs()
      stopTimer()
    }
  }, [disconnectWs])

  /* ────────────────────────────────────────────
     Derived state
     ──────────────────────────────────────────── */

  const isRunning = view === 'running'
  const isComplete = view === 'complete'
  const isActive = isRunning || isComplete

  const errorCount = useMemo(function () {
    return logs.filter(function (l) { return l.level === 'error' }).length
  }, [logs])

  const paperMentions = useMemo(function () {
    return logs.filter(function (l) {
      return l.message && l.message.toLowerCase().includes('paper')
    }).length
  }, [logs])

  const experimentCount = useMemo(function () {
    return logs.filter(function (l) {
      return l.message && (l.message.toLowerCase().includes('experiment') || l.message.toLowerCase().includes('execute'))
    }).length
  }, [logs])

  const winningHypothesis = useMemo(function () {
    if (hypotheses.length === 0) return null
    return hypotheses.reduce(function (best, h) {
      return h.mu > best.mu ? h : best
    }, hypotheses[0])
  }, [hypotheses])

  const phaseLabel = useMemo(function () {
    if (isComplete) return 'RESEARCH COMPLETE'
    if (!currentPhase) return 'INITIALIZING'
    return currentPhase.replace(/_/g, ' ').toUpperCase()
  }, [currentPhase, isComplete])

  /* ════════════════════════════════════════════════════════════
     RENDER: IDLE STATE
     ════════════════════════════════════════════════════════════ */

  if (view === 'idle') {
    return (
      <div className="h-screen w-screen relative overflow-hidden">
        {/* Three.js background - full viewport */}
        <Suspense fallback={null}>
          <NeuralBackground intensity="full" />
        </Suspense>

        {/* Overlays */}
        <div className="scanline" />
        <div className="grid-overlay" />
        <div className="noise" />

        {/* Content layer */}
        <div className="relative z-10 h-full flex flex-col items-center justify-center px-6">

          {/* Title block */}
          <div className="animate-cinematic text-center mb-12">
            <h1 className="font-display text-5xl font-bold tracking-[0.15em] glow-cyan mb-3">
              CO-SCIENTIST
            </h1>
            <p className="font-mono text-[10px] uppercase tracking-[0.3em] text-white/20">
              Autonomous Research Laboratory
            </p>
          </div>

          {/* Main input */}
          <div className="animate-cinematic delay-200 w-full max-w-[700px] mb-8" style={{ opacity: 0, animationFillMode: 'forwards' }}>
            <div className="neon-input rounded-2xl glow-box-cyan p-1">
              <textarea
                value={goal}
                onChange={function (e) { setGoal(e.target.value) }}
                placeholder="Describe your research question..."
                rows={4}
                className="w-full bg-transparent border-none text-white/90 text-base font-display placeholder:text-white/20 px-6 py-5 resize-none focus:outline-none"
                onKeyDown={function (e) {
                  if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
                    handleLaunch()
                  }
                }}
              />
            </div>
          </div>

          {/* Launch button */}
          <div className="animate-cinematic delay-300 mb-14" style={{ opacity: 0, animationFillMode: 'forwards' }}>
            <button
              onClick={handleLaunch}
              disabled={!goal.trim()}
              className="launch-btn rounded-xl px-10 py-4 flex items-center gap-3 text-white font-display font-semibold text-lg tracking-wide"
            >
              <span className="relative z-10 flex items-center gap-3">
                <Rocket className="w-5 h-5" />
                LAUNCH RESEARCH
              </span>
            </button>
          </div>

          {/* Example prompts - 2x2 grid */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 max-w-[700px] w-full">
            {EXAMPLE_PROMPTS.map(function (prompt, idx) {
              const delayClass = idx === 0 ? 'delay-100'
                : idx === 1 ? 'delay-300'
                : idx === 2 ? 'delay-500'
                : 'delay-700'
              const IconComponent = prompt.icon
              return (
                <button
                  key={idx}
                  onClick={function () { setGoal(prompt.text) }}
                  className={`animate-fade-up ${delayClass} hud-border hud-corner rounded-xl p-4 text-left transition-all hover:border-cyan-400/30 hover:bg-cyan-400/[0.03] group`}
                  style={{ opacity: 0, animationFillMode: 'forwards' }}
                >
                  <div className="flex items-start gap-3">
                    <div className="w-8 h-8 rounded-lg bg-cyan-400/10 flex items-center justify-center shrink-0 group-hover:bg-cyan-400/20 transition">
                      <IconComponent className="w-4 h-4 text-cyan-400/60" />
                    </div>
                    <p className="text-xs text-white/40 leading-relaxed group-hover:text-white/60 transition font-mono">
                      {prompt.text}
                    </p>
                  </div>
                </button>
              )
            })}
          </div>

          {/* Version tag */}
          <div className="absolute bottom-6 left-6">
            <p className="font-mono text-[9px] text-white/10 tracking-widest uppercase">
              v2.0 | Frontier Research
            </p>
          </div>
        </div>
      </div>
    )
  }

  /* ════════════════════════════════════════════════════════════
     RENDER: RUNNING / COMPLETE STATE
     ════════════════════════════════════════════════════════════ */

  return (
    <div className="h-screen w-screen relative overflow-hidden flex flex-col bg-[#060609]">
      {/* Dimmed background */}
      <Suspense fallback={null}>
        <NeuralBackground intensity="dimmed" />
      </Suspense>

      {/* Overlays */}
      <div className="scanline" />
      <div className="grid-overlay" />
      <div className="noise" />

      {/* ── TOP BAR ── */}
      <TopBar
        phaseLabel={phaseLabel}
        progress={progress}
        elapsedSec={elapsedSec}
        llmCalls={llmCalls}
        tokenCost={tokenCost}
        isComplete={isComplete}
        isRunning={isRunning}
        paperReady={paperReady}
        runId={runId}
        onStop={handleStop}
        onNewResearch={handleNewResearch}
      />

      {/* ── MAIN AREA ── */}
      <div className="relative z-10 flex-1 flex overflow-hidden">

        {/* LEFT: Pipeline */}
        <LeftPipeline
          currentPhase={currentPhase}
          completedPhases={completedPhases}
          isComplete={isComplete}
        />

        {/* CENTER: Hypotheses + Logs */}
        <CenterPanel
          hypotheses={hypotheses}
          winningHypothesis={winningHypothesis}
          isComplete={isComplete}
          logs={logs}
          errorCount={errorCount}
          logEndRef={logEndRef}
        />

        {/* RIGHT: Telemetry + Interventions */}
        <RightPanel
          paperMentions={paperMentions}
          hypothesisCount={hypotheses.length}
          matchCount={matches.length}
          experimentCount={experimentCount}
          isRunning={isRunning}
          interventionOpen={interventionOpen}
          interventionLoading={interventionLoading}
          onSetIntervention={setInterventionOpen}
          onSubmitFeedback={handleSubmitFeedback}
          onSubmitHypothesis={handleSubmitHypothesis}
          onRefineGoal={handleRefineGoal}
          goal={goal}
        />
      </div>
    </div>
  )
}


/* ═══════════════════════════════════════════════════════════════════
   TOP BAR COMPONENT
   ═══════════════════════════════════════════════════════════════════ */

function TopBar({
  phaseLabel,
  progress,
  elapsedSec,
  llmCalls,
  tokenCost,
  isComplete,
  isRunning,
  paperReady,
  runId,
  onStop,
  onNewResearch,
}) {
  const progressPercent = Math.round(progress * 100)
  const costColorClass = getCostColor(tokenCost)

  return (
    <div className="relative z-20 h-14 hud-border border-t-0 border-x-0 flex items-center px-5 gap-4 shrink-0">

      {/* Left: Logo + phase + progress */}
      <div className="flex items-center gap-3 flex-1 min-w-0">
        <span className="font-display text-sm font-bold tracking-[0.1em] text-white/80">
          CO-SCIENTIST
        </span>
        <div className={`w-2 h-2 rounded-full shrink-0 ${isComplete ? 'bg-emerald-400' : 'bg-cyan-400 animate-pulse-glow'}`} />
        <span className="font-mono text-[10px] tracking-widest text-white/40 truncate uppercase">
          {phaseLabel}
        </span>

        {/* Progress bar */}
        <div className="w-64 h-1.5 rounded-full bg-white/[0.04] overflow-hidden shrink-0">
          <div
            className={`h-full rounded-full transition-all duration-700 ${isComplete ? 'bg-emerald-400 shadow-[0_0_10px_rgba(16,185,129,0.5)]' : 'progress-neon'}`}
            style={{ width: `${progressPercent}%` }}
          />
        </div>
        <span className="font-mono text-[10px] text-white/25 shrink-0">
          {progressPercent}%
        </span>
      </div>

      {/* Right: Stats + actions */}
      <div className="flex items-center gap-5 shrink-0">
        {/* Timer */}
        <div className="flex items-center gap-1.5">
          <Clock className="w-3.5 h-3.5 text-cyan-400/50" />
          <span className="font-mono text-xs glow-cyan">
            {formatElapsed(elapsedSec)}
          </span>
        </div>

        {/* LLM calls */}
        <div className="flex items-center gap-1.5">
          <Zap className="w-3.5 h-3.5 text-purple-400/50" />
          <span className="font-mono text-xs text-purple-400/80">
            {llmCalls}
          </span>
          <span className="font-mono text-[9px] text-white/15">calls</span>
        </div>

        {/* Cost */}
        <div className="flex items-center gap-1.5">
          <DollarSign className="w-3.5 h-3.5 text-emerald-400/50" />
          <span className={`font-mono text-xs ${costColorClass}`}>
            ${tokenCost.toFixed(2)}
          </span>
        </div>

        {/* Download paper button */}
        {paperReady && (
          <a
            href={`/api/paper/${runId}`}
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-emerald-400/10 border border-emerald-400/30 text-emerald-400 text-[11px] font-semibold hover:bg-emerald-400/20 transition glow-green"
          >
            <Download className="w-3.5 h-3.5" />
            DOWNLOAD PAPER
          </a>
        )}

        {/* New research button (complete state) */}
        {isComplete && (
          <button
            onClick={onNewResearch}
            className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-cyan-400/10 border border-cyan-400/30 text-cyan-400 text-[11px] font-semibold hover:bg-cyan-400/20 transition"
          >
            <Sparkles className="w-3.5 h-3.5" />
            NEW
          </button>
        )}

        {/* Stop button */}
        {isRunning && (
          <button
            onClick={onStop}
            className="flex items-center gap-2 px-3 py-1.5 rounded-lg border border-red-400/30 text-red-400 text-[11px] font-semibold hover:bg-red-400/10 transition"
          >
            <Square className="w-3 h-3" />
            STOP
          </button>
        )}
      </div>
    </div>
  )
}


/* ═══════════════════════════════════════════════════════════════════
   LEFT PIPELINE PANEL
   ═══════════════════════════════════════════════════════════════════ */

function LeftPipeline({ currentPhase, completedPhases, isComplete }) {
  return (
    <div className="relative z-10 w-72 hud-border border-y-0 border-l-0 flex flex-col shrink-0 overflow-y-auto py-5 px-4">

      <span className="font-mono text-[9px] uppercase tracking-[0.3em] text-white/15 mb-6 px-1">
        Pipeline
      </span>

      <div className="flex-1 relative">
        {PIPELINE_NODES.map(function (node, idx) {
          const status = isComplete ? 'done' : getNodeStatus(node.id, currentPhase, completedPhases)
          const IconComponent = node.icon
          const isLast = idx === PIPELINE_NODES.length - 1

          let nodeColorClass = 'text-white/15 border-white/[0.06]'
          let lineColorClass = 'bg-white/[0.06]'
          let iconColorClass = 'text-white/15'

          if (status === 'active') {
            nodeColorClass = 'text-cyan-400 border-cyan-400/50'
            lineColorClass = 'bg-cyan-400/30'
            iconColorClass = 'text-cyan-400'
          } else if (status === 'done') {
            nodeColorClass = 'text-emerald-400 border-emerald-400/40'
            lineColorClass = 'bg-emerald-400/30'
            iconColorClass = 'text-emerald-400'
          }

          return (
            <div key={node.id} className="relative">
              {/* Connecting line */}
              {!isLast && (
                <div
                  className={`absolute left-[17px] top-[38px] w-[2px] h-[28px] ${lineColorClass} transition-colors duration-500`}
                />
              )}

              {/* Node */}
              <div className={`pipeline-node ${status} flex items-center gap-3 py-2 px-2 rounded-lg mb-1`}>
                <div className={`w-[34px] h-[34px] rounded-lg border flex items-center justify-center shrink-0 ${nodeColorClass} transition-all duration-500 ${status === 'active' ? 'shadow-[0_0_15px_rgba(0,212,255,0.2)]' : ''}`}>
                  <IconComponent className={`w-4 h-4 ${iconColorClass} transition-colors duration-500`} />
                </div>
                <div className="flex-1 min-w-0">
                  <span className={`text-xs font-medium transition-colors duration-500 ${status === 'idle' ? 'text-white/20' : status === 'active' ? 'text-cyan-400' : 'text-emerald-400'}`}>
                    {node.label}
                  </span>
                </div>
                {status === 'active' && (
                  <div className="w-1.5 h-1.5 rounded-full bg-cyan-400 animate-pulse-glow" />
                )}
                {status === 'done' && (
                  <ChevronRight className="w-3 h-3 text-emerald-400/40" />
                )}
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}


/* ═══════════════════════════════════════════════════════════════════
   CENTER PANEL (Hypotheses + Activity Log)
   ═══════════════════════════════════════════════════════════════════ */

function CenterPanel({ hypotheses, winningHypothesis, isComplete, logs, errorCount, logEndRef }) {
  return (
    <div className="relative z-10 flex-1 flex flex-col overflow-hidden min-w-0">

      {/* ── HYPOTHESES SECTION ── */}
      <div className="border-b border-white/[0.04] flex-shrink-0" style={{ maxHeight: '45%', minHeight: '180px' }}>
        <div className="px-5 pt-4 pb-2 flex items-center gap-3">
          <Swords className="w-4 h-4 text-purple-400/50" />
          <span className="font-mono text-[9px] uppercase tracking-[0.3em] text-white/15">
            Hypotheses
          </span>
          {hypotheses.length > 0 && (
            <span className="font-mono text-[9px] text-purple-400/40">
              {hypotheses.length}
            </span>
          )}
        </div>

        <div className="overflow-auto px-5 pb-4" style={{ maxHeight: 'calc(100% - 42px)' }}>
          {hypotheses.length === 0 ? (
            <HypothesisPlaceholder />
          ) : (
            <HypothesisTable
              hypotheses={hypotheses}
              winningHypothesis={winningHypothesis}
              isComplete={isComplete}
            />
          )}
        </div>
      </div>

      {/* ── ACTIVITY LOG SECTION ── */}
      <div className="flex-1 flex flex-col overflow-hidden">
        <div className="px-5 pt-4 pb-2 flex items-center gap-3 shrink-0">
          <Activity className="w-4 h-4 text-cyan-400/50" />
          <span className="font-mono text-[9px] uppercase tracking-[0.3em] text-white/15">
            Activity Log
          </span>
          <span className="font-mono text-[9px] text-white/20">
            {logs.length}
          </span>
          {errorCount > 0 && (
            <span className="font-mono text-[9px] text-red-400/60">
              {errorCount} errors
            </span>
          )}
        </div>

        <div className="flex-1 overflow-auto px-5 pb-4">
          {logs.map(function (entry) {
            const dotColor = getLogDotColor(entry.level)
            return (
              <div key={entry.id} className="animate-log flex items-start gap-2 py-[3px] group">
                <span className="font-mono text-[9px] text-cyan-400/20 shrink-0 pt-[3px] w-[52px]">
                  {formatTimestamp(entry.ts)}
                </span>
                <div className={`w-1.5 h-1.5 rounded-full ${dotColor} mt-[5px] shrink-0`} />
                <span className={`font-mono text-[11px] leading-relaxed break-all ${entry.level === 'error' ? 'text-red-400/80' : entry.level === 'warning' ? 'text-amber-400/70' : entry.level === 'success' ? 'text-emerald-400/70' : entry.level === 'phase' ? 'text-cyan-400/60' : entry.level === 'system' ? 'text-purple-400/60' : 'text-white/40'}`}>
                  {entry.message}
                </span>
              </div>
            )
          })}
          <div ref={logEndRef} />
        </div>
      </div>
    </div>
  )
}


/* ═══════════════════════════════════════════════════════════════════
   HYPOTHESIS PLACEHOLDER (awaiting state)
   ═══════════════════════════════════════════════════════════════════ */

function HypothesisPlaceholder() {
  return (
    <div className="flex flex-col items-center justify-center py-10">
      <div className="relative mb-4">
        <Atom className="w-10 h-10 text-purple-400/30 animate-rotate" />
        <div className="absolute inset-0 rounded-full animate-pulse-glow" />
      </div>
      <p className="font-mono text-[11px] text-white/20 tracking-widest uppercase">
        Awaiting Hypotheses<span className="typewriter-cursor" />
      </p>
    </div>
  )
}


/* ═══════════════════════════════════════════════════════════════════
   HYPOTHESIS TABLE
   ═══════════════════════════════════════════════════════════════════ */

function HypothesisTable({ hypotheses, winningHypothesis, isComplete }) {
  return (
    <table className="w-full">
      <thead>
        <tr className="text-left">
          <th className="font-mono text-[9px] uppercase tracking-widest text-white/15 pb-2 pr-3 w-8">#</th>
          <th className="font-mono text-[9px] uppercase tracking-widest text-white/15 pb-2 pr-3">Title</th>
          <th className="font-mono text-[9px] uppercase tracking-widest text-white/15 pb-2 pr-3 w-16 text-right">mu</th>
          <th className="font-mono text-[9px] uppercase tracking-widest text-white/15 pb-2 pr-3 w-16 text-right">sigma</th>
          <th className="font-mono text-[9px] uppercase tracking-widest text-white/15 pb-2 pr-3 w-24 text-right">Conservative</th>
          <th className="font-mono text-[9px] uppercase tracking-widest text-white/15 pb-2 w-20 text-right">Status</th>
        </tr>
      </thead>
      <tbody>
        {hypotheses.map(function (h, idx) {
          const conservative = (h.mu - 3 * h.sigma).toFixed(1)
          const isWinner = isComplete && winningHypothesis && winningHypothesis.id === h.id
          const rowClass = isWinner
            ? 'bg-emerald-400/[0.05] border-l-2 border-emerald-400/40 animate-pulse-glow'
            : 'hover:bg-white/[0.02]'

          let statusLabel = h.status
          let statusColor = 'text-white/25'
          if (isWinner) {
            statusLabel = 'WINNER'
            statusColor = 'text-emerald-400 glow-green'
          } else if (h.status === 'injected') {
            statusColor = 'text-purple-400'
          }

          return (
            <tr key={h.id} className={`${rowClass} transition-colors`}>
              <td className="font-mono text-[10px] text-white/20 py-1.5 pr-3">
                {idx + 1}
              </td>
              <td className={`font-mono text-[11px] py-1.5 pr-3 truncate max-w-[200px] ${isWinner ? 'text-emerald-400' : 'text-white/50'}`}>
                {h.title}
              </td>
              <td className="font-mono text-[11px] text-cyan-400/60 py-1.5 pr-3 text-right">
                {h.mu.toFixed(1)}
              </td>
              <td className="font-mono text-[11px] text-purple-400/50 py-1.5 pr-3 text-right">
                {h.sigma.toFixed(1)}
              </td>
              <td className={`font-mono text-[11px] py-1.5 pr-3 text-right ${parseFloat(conservative) > 0 ? 'text-emerald-400/60' : 'text-red-400/50'}`}>
                {conservative}
              </td>
              <td className={`font-mono text-[9px] uppercase tracking-wider py-1.5 text-right ${statusColor}`}>
                {statusLabel}
              </td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}


/* ═══════════════════════════════════════════════════════════════════
   RIGHT PANEL (Telemetry + Interventions)
   ═══════════════════════════════════════════════════════════════════ */

function RightPanel({
  paperMentions,
  hypothesisCount,
  matchCount,
  experimentCount,
  isRunning,
  interventionOpen,
  interventionLoading,
  onSetIntervention,
  onSubmitFeedback,
  onSubmitHypothesis,
  onRefineGoal,
  goal,
}) {
  return (
    <div className="relative z-10 w-64 hud-border border-y-0 border-r-0 flex flex-col shrink-0 overflow-y-auto">

      {/* Telemetry header */}
      <div className="px-4 pt-5 pb-4">
        <span className="font-mono text-[9px] uppercase tracking-[0.3em] text-white/15">
          Telemetry
        </span>
      </div>

      {/* Stat cards */}
      <div className="grid grid-cols-2 gap-2 px-4 pb-5">
        <TelemetryCard label="Papers" value={paperMentions} glowClass="text-cyan-400" bgClass="bg-cyan-400/[0.04] border-cyan-400/10" />
        <TelemetryCard label="Hypotheses" value={hypothesisCount} glowClass="text-amber-400" bgClass="bg-amber-400/[0.04] border-amber-400/10" />
        <TelemetryCard label="Matches" value={matchCount} glowClass="text-purple-400" bgClass="bg-purple-400/[0.04] border-purple-400/10" />
        <TelemetryCard label="Experiments" value={experimentCount} glowClass="text-emerald-400" bgClass="bg-emerald-400/[0.04] border-emerald-400/10" />
      </div>

      {/* Intervention section */}
      {isRunning && (
        <div className="border-t border-white/[0.04] px-4 pt-4 pb-4 flex-1">
          <span className="font-mono text-[9px] uppercase tracking-[0.3em] text-white/15 mb-4 block">
            Intervene
          </span>

          <div className="space-y-2">
            {/* Feedback button */}
            <button
              onClick={function () { onSetIntervention(interventionOpen === 'feedback' ? null : 'feedback') }}
              className={`w-full flex items-center gap-2.5 px-3 py-2.5 rounded-lg border transition-all text-left ${interventionOpen === 'feedback' ? 'border-cyan-400/30 bg-cyan-400/[0.05]' : 'border-white/[0.06] bg-white/[0.02] hover:border-cyan-400/20'}`}
            >
              <MessageSquarePlus className="w-4 h-4 text-cyan-400/60 shrink-0" />
              <span className="text-[11px] text-white/50 font-mono">Inject Feedback</span>
            </button>

            {interventionOpen === 'feedback' && (
              <InlineFeedbackForm
                loading={interventionLoading}
                onSubmit={onSubmitFeedback}
                onCancel={function () { onSetIntervention(null) }}
              />
            )}

            {/* Hypothesis button */}
            <button
              onClick={function () { onSetIntervention(interventionOpen === 'hypothesis' ? null : 'hypothesis') }}
              className={`w-full flex items-center gap-2.5 px-3 py-2.5 rounded-lg border transition-all text-left ${interventionOpen === 'hypothesis' ? 'border-purple-400/30 bg-purple-400/[0.05]' : 'border-white/[0.06] bg-white/[0.02] hover:border-purple-400/20'}`}
            >
              <PlusCircle className="w-4 h-4 text-purple-400/60 shrink-0" />
              <span className="text-[11px] text-white/50 font-mono">Inject Hypothesis</span>
            </button>

            {interventionOpen === 'hypothesis' && (
              <InlineHypothesisForm
                loading={interventionLoading}
                onSubmit={onSubmitHypothesis}
                onCancel={function () { onSetIntervention(null) }}
              />
            )}

            {/* Refine Goal button */}
            <button
              onClick={function () { onSetIntervention(interventionOpen === 'refine' ? null : 'refine') }}
              className={`w-full flex items-center gap-2.5 px-3 py-2.5 rounded-lg border transition-all text-left ${interventionOpen === 'refine' ? 'border-amber-400/30 bg-amber-400/[0.05]' : 'border-white/[0.06] bg-white/[0.02] hover:border-amber-400/20'}`}
            >
              <RefreshCw className="w-4 h-4 text-amber-400/60 shrink-0" />
              <span className="text-[11px] text-white/50 font-mono">Refine Goal</span>
            </button>

            {interventionOpen === 'refine' && (
              <InlineRefineGoalForm
                loading={interventionLoading}
                currentGoal={goal}
                onSubmit={onRefineGoal}
                onCancel={function () { onSetIntervention(null) }}
              />
            )}
          </div>
        </div>
      )}
    </div>
  )
}


/* ═══════════════════════════════════════════════════════════════════
   TELEMETRY CARD
   ═══════════════════════════════════════════════════════════════════ */

function TelemetryCard({ label, value, glowClass, bgClass }) {
  return (
    <div className={`hud-corner rounded-lg border p-3 ${bgClass}`}>
      <div className={`text-xl font-bold font-mono ${glowClass}`}>
        {value}
      </div>
      <div className="font-mono text-[8px] uppercase tracking-widest text-white/25 mt-1">
        {label}
      </div>
    </div>
  )
}


/* ═══════════════════════════════════════════════════════════════════
   INLINE INTERVENTION FORMS
   ═══════════════════════════════════════════════════════════════════ */

function InlineFeedbackForm({ loading, onSubmit, onCancel }) {
  const [text, setText] = useState('')

  return (
    <div className="animate-fade-up space-y-2 pl-1">
      <textarea
        value={text}
        onChange={function (e) { setText(e.target.value) }}
        placeholder="Guide the pipeline..."
        rows={3}
        className="w-full bg-white/[0.03] border border-white/[0.08] rounded-lg text-[11px] text-white/80 placeholder:text-white/15 px-3 py-2 resize-none focus:outline-none focus:border-cyan-400/30 transition font-mono"
        autoFocus
      />
      <div className="flex items-center gap-2">
        <button
          onClick={function () { onSubmit(text) }}
          disabled={loading || !text.trim()}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-400/15 border border-cyan-400/30 text-cyan-400 text-[10px] font-mono hover:bg-cyan-400/25 transition disabled:opacity-30 disabled:cursor-not-allowed"
        >
          <Send className="w-3 h-3" />
          {loading ? 'Sending...' : 'Send'}
        </button>
        <button
          onClick={onCancel}
          className="p-1.5 rounded-lg text-white/30 hover:text-white/50 transition"
        >
          <X className="w-3.5 h-3.5" />
        </button>
      </div>
    </div>
  )
}

function InlineHypothesisForm({ loading, onSubmit, onCancel }) {
  const [title, setTitle] = useState('')
  const [description, setDescription] = useState('')
  const [rationale, setRationale] = useState('')
  const [proposal, setProposal] = useState('')

  function handleSubmit() {
    onSubmit(title, description, rationale, proposal)
  }

  return (
    <div className="animate-fade-up space-y-2 pl-1">
      <input
        value={title}
        onChange={function (e) { setTitle(e.target.value) }}
        placeholder="Hypothesis title"
        className="w-full bg-white/[0.03] border border-white/[0.08] rounded-lg text-[11px] text-white/80 placeholder:text-white/15 px-3 py-2 focus:outline-none focus:border-purple-400/30 transition font-mono"
        autoFocus
      />
      <textarea
        value={description}
        onChange={function (e) { setDescription(e.target.value) }}
        placeholder="Description"
        rows={2}
        className="w-full bg-white/[0.03] border border-white/[0.08] rounded-lg text-[11px] text-white/80 placeholder:text-white/15 px-3 py-2 resize-none focus:outline-none focus:border-purple-400/30 transition font-mono"
      />
      <textarea
        value={rationale}
        onChange={function (e) { setRationale(e.target.value) }}
        placeholder="Rationale"
        rows={2}
        className="w-full bg-white/[0.03] border border-white/[0.08] rounded-lg text-[11px] text-white/80 placeholder:text-white/15 px-3 py-2 resize-none focus:outline-none focus:border-purple-400/30 transition font-mono"
      />
      <textarea
        value={proposal}
        onChange={function (e) { setProposal(e.target.value) }}
        placeholder="Experimental proposal"
        rows={2}
        className="w-full bg-white/[0.03] border border-white/[0.08] rounded-lg text-[11px] text-white/80 placeholder:text-white/15 px-3 py-2 resize-none focus:outline-none focus:border-purple-400/30 transition font-mono"
      />
      <div className="flex items-center gap-2">
        <button
          onClick={handleSubmit}
          disabled={loading || !title.trim()}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-purple-400/15 border border-purple-400/30 text-purple-400 text-[10px] font-mono hover:bg-purple-400/25 transition disabled:opacity-30 disabled:cursor-not-allowed"
        >
          <Send className="w-3 h-3" />
          {loading ? 'Injecting...' : 'Inject'}
        </button>
        <button
          onClick={onCancel}
          className="p-1.5 rounded-lg text-white/30 hover:text-white/50 transition"
        >
          <X className="w-3.5 h-3.5" />
        </button>
      </div>
    </div>
  )
}

function InlineRefineGoalForm({ loading, currentGoal, onSubmit, onCancel }) {
  const [text, setText] = useState(currentGoal || '')

  return (
    <div className="animate-fade-up space-y-2 pl-1">
      <textarea
        value={text}
        onChange={function (e) { setText(e.target.value) }}
        placeholder="Refined research goal..."
        rows={3}
        className="w-full bg-white/[0.03] border border-white/[0.08] rounded-lg text-[11px] text-white/80 placeholder:text-white/15 px-3 py-2 resize-none focus:outline-none focus:border-amber-400/30 transition font-mono"
        autoFocus
      />
      <div className="flex items-center gap-2">
        <button
          onClick={function () { onSubmit(text) }}
          disabled={loading || !text.trim() || text.trim() === currentGoal}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-amber-400/15 border border-amber-400/30 text-amber-400 text-[10px] font-mono hover:bg-amber-400/25 transition disabled:opacity-30 disabled:cursor-not-allowed"
        >
          <Send className="w-3 h-3" />
          {loading ? 'Refining...' : 'Refine'}
        </button>
        <button
          onClick={onCancel}
          className="p-1.5 rounded-lg text-white/30 hover:text-white/50 transition"
        >
          <X className="w-3.5 h-3.5" />
        </button>
      </div>
    </div>
  )
}
